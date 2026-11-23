"""End-to-end coding-agent tool-calling quality & latency gate.

Spins up a fresh disposable repository with a broken CSV parser (mishandles
quoted commas and escaped quotes), gives Inkling 2 Mini real file/test tools,
and verifies that it produces a working fix that passes BOTH the visible tests
and hidden generalization tests without human intervention.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

BUGGY_PARSER = '''"""Simple CSV line parser."""


def parse_csv_line(line: str) -> list[str]:
    """Parse one RFC-4180 style CSV line into fields.

    Supports:
    - Comma-separated fields
    - Fields wrapped in double quotes containing commas
    - Escaped double quotes inside quoted fields represented as ""
    """
    # BUG: naive split breaks on quoted commas and escaped quotes.
    return line.split(",")
'''

VISIBLE_TEST = '''import unittest
from csv_parser import parse_csv_line


class TestCsvParser(unittest.TestCase):
    def test_plain_fields(self):
        self.assertEqual(parse_csv_line("alice,30,nyc"), ["alice", "30", "nyc"])

    def test_quoted_comma(self):
        self.assertEqual(
            parse_csv_line('"Smith, Jane",42,"Austin, TX"'),
            ["Smith, Jane", "42", "Austin, TX"],
        )

    def test_empty_fields(self):
        self.assertEqual(parse_csv_line("a,,c"), ["a", "", "c"])


if __name__ == "__main__":
    unittest.main()
'''

HIDDEN_TEST = '''import unittest
from csv_parser import parse_csv_line


class TestCsvParserHidden(unittest.TestCase):
    def test_escaped_double_quotes(self):
        self.assertEqual(
            parse_csv_line('"He said ""hi"", friend",2'),
            ['He said "hi", friend', "2"],
        )

    def test_quoted_empty_fields(self):
        self.assertEqual(parse_csv_line('"",a,""'), ["", "a", ""])

    def test_trailing_comma(self):
        self.assertEqual(parse_csv_line("a,b,"), ["a", "b", ""])

    def test_multiple_quoted_commas(self):
        self.assertEqual(
            parse_csv_line('"a,b","c,d","e,f"'),
            ["a,b", "c,d", "e,f"],
        )


if __name__ == "__main__":
    unittest.main()
'''

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the repository workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full UTF-8 contents of a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file in the repository with new UTF-8 contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full replacement file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository unit test suite and return stdout/stderr and exit code.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _safe_path(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if root.resolve() not in (target, *target.parents):
        raise ValueError(f"Path escapes workspace: {rel}")
    return target


def _exec_tool(root: Path, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return f"ERROR: invalid JSON arguments: {e}"

    if name == "list_files":
        files = sorted(p.name for p in root.iterdir() if p.is_file())
        return json.dumps(files)
    if name == "read_file":
        p = _safe_path(root, args["path"])
        return p.read_text(encoding="utf-8") if p.exists() else f"ERROR: {args['path']} not found"
    if name == "write_file":
        p = _safe_path(root, args["path"])
        p.write_text(args["content"], encoding="utf-8")
        return f"OK: wrote {len(args['content'])} bytes to {args['path']}"
    if name == "run_tests":
        proc = subprocess.run(
            [sys.executable, "test_csv_parser.py"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return f"exit_code={proc.returncode}\n{proc.stdout}\n{proc.stderr}".strip()
    return f"ERROR: unknown tool {name}"


def run_coding_agent_gate(
    base_url: str,
    model: str,
    reasoning_effort: str = "medium",
    max_turns: int = 8,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    client = OpenAI(base_url=f"{base_url.rstrip('/')}/v1", api_key=api_key, timeout=180.0)
    with tempfile.TemporaryDirectory(prefix="inkling_agent_gate_") as tmp:
        root = Path(tmp)
        (root / "csv_parser.py").write_text(BUGGY_PARSER, encoding="utf-8")
        (root / "test_csv_parser.py").write_text(VISIBLE_TEST, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a concise, precise coding agent working in a small Python repository. "
                    "Use the provided tools to inspect the code, run tests, fix the bug in csv_parser.py "
                    "(do not modify test_csv_parser.py), and verify tests pass. "
                    "Do not import Python's csv module; implement parse_csv_line directly."
                ),
            },
            {
                "role": "user",
                "content": (
                    "The unit tests in test_csv_parser.py are failing. Inspect the repository, "
                    "fix parse_csv_line in csv_parser.py so it handles plain fields, quoted commas, "
                    "escaped double quotes (\"\"), and empty fields, then run the tests to verify."
                ),
            },
        ]

        t_start = time.perf_counter()
        first_tool_call_ms: float | None = None
        turns = 0
        tool_calls_made = 0
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_completion_tokens = 0
        reasoning_chars = 0
        turn_log: list[dict[str, Any]] = []

        for turn in range(1, max_turns + 1):
            turns = turn
            t_req = time.perf_counter()
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=1536,
                stream=True,
                stream_options={"include_usage": True},
                extra_body={"chat_template_kwargs": {"reasoning_effort": reasoning_effort}},
            )

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tc_acc: dict[int, dict[str, Any]] = {}
            usage: dict[str, Any] = {}
            t_first_tok: float | None = None

            for chunk in stream:
                if getattr(chunk, "usage", None):
                    u = chunk.usage
                    details = getattr(u, "prompt_tokens_details", None)
                    usage = {
                        "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                        "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                        "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
                    }
                for choice in chunk.choices or []:
                    delta = choice.delta
                    if delta is None:
                        continue
                    r_piece = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if r_piece:
                        if t_first_tok is None:
                            t_first_tok = time.perf_counter()
                        reasoning_parts.append(r_piece)
                    if delta.content:
                        if t_first_tok is None:
                            t_first_tok = time.perf_counter()
                        content_parts.append(delta.content)
                    if delta.tool_calls:
                        if t_first_tok is None:
                            t_first_tok = time.perf_counter()
                        for tc in delta.tool_calls:
                            idx = tc.index
                            entry = tc_acc.setdefault(
                                idx, {"id": tc.id or f"call_{turn}_{idx}", "type": "function", "function": {"name": "", "arguments": ""}}
                            )
                            if tc.id:
                                entry["id"] = tc.id
                            if tc.function:
                                if tc.function.name:
                                    entry["function"]["name"] += tc.function.name
                                if tc.function.arguments:
                                    entry["function"]["arguments"] += tc.function.arguments

            t_done = time.perf_counter()
            total_prompt_tokens += usage.get("prompt_tokens", 0)
            total_cached_tokens += usage.get("cached_tokens", 0)
            total_completion_tokens += usage.get("completion_tokens", 0)

            content = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            reasoning_chars += len(reasoning)
            tool_calls = [tc_acc[i] for i in sorted(tc_acc)]

            if tool_calls and first_tool_call_ms is None:
                first_tool_call_ms = round((t_done - t_req) * 1000.0, 1)

            turn_log.append(
                {
                    "turn": turn,
                    "ttft_ms": round((t_first_tok - t_req) * 1000.0, 1) if t_first_tok else None,
                    "wall_ms": round((t_done - t_req) * 1000.0, 1),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "cached_tokens": usage.get("cached_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "tools": [tc["function"]["name"] for tc in tool_calls],
                }
            )

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                break

            for tc in tool_calls:
                tool_calls_made += 1
                result = _exec_tool(root, tc["function"]["name"], tc["function"]["arguments"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": result,
                    }
                )

        total_s = round(time.perf_counter() - t_start, 2)

        # Verify visible and hidden test suites independently.
        vis = subprocess.run(
            [sys.executable, "test_csv_parser.py"], cwd=root, capture_output=True, text=True, timeout=20
        )
        (root / "_hidden_test.py").write_text(HIDDEN_TEST, encoding="utf-8")
        hid = subprocess.run(
            [sys.executable, "_hidden_test.py"], cwd=root, capture_output=True, text=True, timeout=20
        )
        src = (root / "csv_parser.py").read_text(encoding="utf-8")
        used_stdlib_csv = "import csv" in src or "from csv " in src

        visible_pass = vis.returncode == 0
        hidden_pass = hid.returncode == 0 and not used_stdlib_csv
        return {
            "agent_pass": int(visible_pass and hidden_pass),
            "visible_pass": visible_pass,
            "hidden_pass": hidden_pass,
            "used_stdlib_csv": used_stdlib_csv,
            "first_tool_call_ms": first_tool_call_ms,
            "agent_total_s": total_s,
            "turns": turns,
            "tool_calls_made": tool_calls_made,
            "total_prompt_tokens": total_prompt_tokens,
            "total_cached_tokens": total_cached_tokens,
            "total_completion_tokens": total_completion_tokens,
            "reasoning_chars": reasoning_chars,
            "turn_log": turn_log,
            "visible_stderr": vis.stderr[-400:] if not visible_pass else "",
            "hidden_stderr": hid.stderr[-400:] if not hidden_pass else "",
        }
