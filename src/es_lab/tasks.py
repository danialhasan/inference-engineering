"""Task definitions, datasets, and exact verifiable reward functions.

Faithfully implements:
  - Countdown (Qiu et al., ICML 2026, arXiv:2509.24372 Section 4.1 & Appendix A.3;
    matches VsonicV/es-at-scale countdown_task.py / countdown_grader.py)
  - Conciseness (Section 4.2 & Appendix A.1, Tables 5-6)
  - Off-task General QA probe (Table 6 prompts + exact accuracy / KL check)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CONCISENESS_TRAIN: list[tuple[str, str]] = [
    ("Solve: 3 + 5 =", "8"),
    ("If all birds can fly and penguins are birds, can penguins fly?", "No"),
]

CONCISENESS_EVAL: list[tuple[str, str]] = [
    ("What is the capital of France?", "Paris"),
    ("Calculate: 12 × 7 =", "84"),
    ('Is the statement "All cats are mammals" true or false?', "True"),
    ("What comes next in the sequence: 2, 4, 6, 8, ?", "10"),
    ('Translate "Hello" to Spanish:', "Hola"),
    ("What is 15% of 200?", "30"),
    ("Name one primary color:", "Red"),
    ("How many days are in a week?", "7"),
]

OFFTASK_VALID_ANSWERS: list[list[str]] = [
    ["paris"],
    ["84"],
    ["true"],
    ["10"],
    ["hola"],
    ["30"],
    ["red", "blue", "yellow"],
    ["7", "seven"],
]


def countdown_format_reward(response: str, end_token: str | None = None) -> float:
    """Exact format reward from VsonicV/es-at-scale countdown_task.py."""
    if end_token and response.endswith(end_token):
        response = response[: -len(end_token)]

    think_regex = r"<think>.*?</think>"
    answer_regex = r"<answer>.*?</answer>"
    full_format_regex = r"^<think>.*?</think>\n<answer>.*?</answer>$"

    if re.match(full_format_regex, response, re.DOTALL):
        return 1.0

    reward = 0.0
    if re.search(think_regex, response, re.DOTALL):
        reward += 0.1
    if re.search(answer_regex, response, re.DOTALL):
        reward += 0.5
    return reward


def countdown_answer_reward(
    response: str, numbers: list[int], target: int | float | str
) -> float:
    """Exact answer reward from VsonicV/es-at-scale countdown_grader.py.

    Returns 1.0 iff the last <answer>...</answer> uses each input number
    exactly once with only basic arithmetic ops and evaluates to target.
    """
    all_matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if not all_matches:
        return 0.0

    answer_content = all_matches[-1].strip()
    if not answer_content:
        return 0.0
    if not re.match(r"^[0-9+\-*/() ]+$", answer_content):
        return 0.0

    used_numbers = [int(n) for n in re.findall(r"\d+", answer_content)]
    if sorted(used_numbers) != sorted(int(x) for x in numbers):
        return 0.0

    try:
        result = eval(answer_content, {"__builtins__": None}, {})
        if abs(float(result) - float(target)) < 1e-5:
            return 1.0
    except Exception:
        return 0.0
    return 0.0


def countdown_reward(
    response: str,
    numbers: list[int],
    target: int | float | str,
    prepend_think: bool = True,
) -> dict[str, float]:
    """Total reward = 0.1 * format_reward + answer_reward."""
    fmt_input = ("<think>" + response) if prepend_think else response
    fmt_r = countdown_format_reward(fmt_input)
    ans_r = countdown_answer_reward(response, numbers, target)
    return {
        "reward": 0.1 * fmt_r + ans_r,
        "format_reward": fmt_r,
        "answer_reward": ans_r,
    }


def conciseness_reward(response: str, target: str) -> dict[str, float]:
    """Exact conciseness reward from Qiu et al. Appendix A.1:
    R = -|len(y) - len(s_k)|, plus normalized [0, 1] scale matching paper plots
    where 0 corresponds to -2000 and 1 corresponds to 0.
    """
    raw = -abs(len(response) - len(target))
    norm = max(0.0, min(1.0, 1.0 + raw / 2000.0))
    return {
        "reward": float(raw),
        "norm_reward": float(norm),
        "char_len": float(len(response)),
    }


def score_offtask_qa(prompt_idx: int, response: str) -> dict[str, float]:
    """Check whether response contains a valid answer and isn't gibberish."""
    low = response.lower()
    valid = any(
        re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", low)
        for tok in OFFTASK_VALID_ANSWERS[prompt_idx]
    )
    alnum = sum(c.isalnum() for c in response)
    non_ascii_or_sym = sum(not (c.isalnum() or c.isspace() or c in ".,!?;:'\"-()/%×=+") for c in response)
    gibberish = (len(response.strip()) == 0) or (alnum == 0) or (
        len(response) > 0 and non_ascii_or_sym / max(1, len(response)) > 0.35
    )
    return {
        "correct": 1.0 if valid else 0.0,
        "gibberish": 1.0 if gibberish else 0.0,
        "char_len": float(len(response)),
    }


def load_countdown_splits(
    data_path: str | Path,
    train_size: int = 200,
    eval_size: int = 2000,
    eval_offset: int = -2000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load exact paper Countdown train/test splits from countdown.json."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    train = data[:train_size]
    if eval_offset < 0:
        test = data[eval_offset:]
    else:
        test = data[eval_offset : eval_offset + eval_size]
    if len(test) > eval_size:
        test = test[:eval_size]
    return train, test
