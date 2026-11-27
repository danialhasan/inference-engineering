"""Single-GPU vLLM Evolution Strategies & RandOpt scientific runner (runs on Colab G4).

Implements:
  - Exact Algorithm 2 from Qiu et al. (ICML 2026, arXiv:2509.24372) + FP32 update
    accumulation from VsonicV/es-at-scale
  - Optional variants via config.json:
      * method: "es" | "es_mirrored" | "randopt"
      * param_filter: "all_fp" | "no_embed" | "attn_only" | "mlp_only" |
                      "routers_and_loop" | "routers_only" | "loop_only"
      * awd_lambda: float (Anchored Weight Decay, arXiv:2605.30148)
      * low_rank_r: int (EGGROLL-style rank-r perturbations, arXiv:2511.16652)
      * exact_restore: bool (bit-exact vs subtract-noise restore)
      * iid_noise: bool (per-model vs per-layer RNG reset)
  - Built-in scientific instrumentation (zero extra GPU models required):
      * Periodic & full held-out Pass@1 accuracy + format accuracy
      * Live ES Paradox tracker (arXiv:2611.04113): unperturbed parent reward vs
        population max/mean reward and fraction of offspring worse than parent
      * Pass@K reasoning coverage (arXiv:2608.27351): start & end Pass@8 at T=0.7
      * Per-component weight drift & sparsity (arXiv:2604.01499 / 2608.27351)
      * Exact token-level off-task Schulman KL divergence & QA retention (Table 6)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from vllm import LLM, SamplingParams

import orx_run as orx
from es_lab.tasks import (
    CONCISENESS_EVAL,
    CONCISENESS_TRAIN,
    conciseness_reward,
    countdown_reward,
    load_countdown_splits,
    score_offtask_qa,
)


def _rpc(llm: LLM, method: str, *args: Any) -> Any:
    res = llm.collective_rpc(method, args=args)
    return res[0] if isinstance(res, list) and len(res) == 1 else res


def _format_prompts(
    raw_prompts: list[str],
    tokenizer: Any,
    prompt_style: str = "raw",
    chat_template_kwargs: dict[str, Any] | None = None,
    append_think_prefix: bool = False,
) -> list[str]:
    if prompt_style == "raw":
        return raw_prompts
    if prompt_style == "chat":
        formatted = []
        kwargs = dict(chat_template_kwargs or {})
        for p in raw_prompts:
            # Strip trailing "\n<think>" if converting countdown raw prompt to chat message
            clean = p[:-8] if p.endswith("\n<think>") else p
            msgs = [{"role": "user", "content": clean}]
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kwargs
            )
            if append_think_prefix and not text.endswith("<think>"):
                text = text + "<think>"
            formatted.append(text)
        return formatted
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def _extract_prompt_response_logprobs(
    llm: LLM,
    tokenizer: Any,
    prompts: list[str],
    responses: list[str],
) -> list[list[float]]:
    """Compute per-token logprobs of `responses` conditioned on `prompts` via vLLM prompt_logprobs."""
    full_texts: list[str] = []
    prompt_lens: list[int] = []
    for p, r in zip(prompts, responses):
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        prompt_lens.append(len(p_ids))
        full_texts.append(p + r)

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    outputs = llm.generate(full_texts, sp, use_tqdm=False)

    per_seq_lps: list[list[float]] = []
    for out, p_len in zip(outputs, prompt_lens):
        plp = out.prompt_logprobs or []
        tids = out.prompt_token_ids or []
        seq_lps: list[float] = []
        for idx in range(p_len, len(tids)):
            entry = plp[idx] if idx < len(plp) else None
            if not entry:
                continue
            tid = tids[idx]
            lp_obj = entry.get(tid)
            if lp_obj is not None:
                seq_lps.append(float(lp_obj.logprob))
        per_seq_lps.append(seq_lps)
    return per_seq_lps


def _schulman_kl(
    ft_lps: list[list[float]], base_lps: list[list[float]]
) -> float:
    """Schulman (2020) non-negative k3 KL estimator: E[exp(log_base - log_ft) - (log_base - log_ft) - 1]."""
    vals: list[float] = []
    for seq_ft, seq_base in zip(ft_lps, base_lps):
        n = min(len(seq_ft), len(seq_base))
        if n == 0:
            continue
        seq_kl = 0.0
        for lp_ft, lp_base in zip(seq_ft[:n], seq_base[:n]):
            log_ratio = max(-20.0, min(20.0, lp_base - lp_ft))
            k3 = math.exp(log_ratio) - log_ratio - 1.0
            seq_kl += k3
        vals.append(seq_kl / n)
    return float(np.mean(vals)) if vals else 0.0


def evaluate_countdown(
    llm: LLM,
    prompts: list[str],
    items: list[dict[str, Any]],
    max_tokens: int,
    prepend_think: bool,
    temperature: float = 0.0,
    n_samples: int = 1,
    seed: int = 42,
    save_limit: int = 0,
) -> dict[str, Any]:
    sp = SamplingParams(
        temperature=temperature,
        top_p=0.95 if temperature > 0 else 1.0,
        max_tokens=max_tokens,
        n=n_samples,
        seed=seed,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0

    rewards: list[float] = []
    fmt_rewards: list[float] = []
    ans_rewards: list[float] = []
    pass_at_k: list[float] = []
    gen_lens: list[int] = []
    samples: list[dict[str, Any]] = []

    for idx, (out, item) in enumerate(zip(outputs, items)):
        item_ans = []
        for s_idx, o in enumerate(out.outputs):
            r = countdown_reward(
                o.text, item["numbers"], item["target"], prepend_think=prepend_think
            )
            if s_idx == 0:
                rewards.append(r["reward"])
                fmt_rewards.append(r["format_reward"])
                ans_rewards.append(r["answer_reward"])
            item_ans.append(r["answer_reward"])
            gen_lens.append(len(o.token_ids))
            if idx < save_limit and s_idx == 0:
                samples.append(
                    {
                        "id": item.get("id", idx),
                        "numbers": item["numbers"],
                        "target": item["target"],
                        "reward": r["reward"],
                        "format_reward": r["format_reward"],
                        "answer_reward": r["answer_reward"],
                        "tokens": len(o.token_ids),
                        "response": o.text[:1500],
                    }
                )
        pass_at_k.append(1.0 if any(a > 0.5 for a in item_ans) else 0.0)

    return {
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "format_acc": float(np.mean([1.0 if x >= 1.0 else 0.0 for x in fmt_rewards])) if fmt_rewards else 0.0,
        "format_reward": float(np.mean(fmt_rewards)) if fmt_rewards else 0.0,
        "acc": float(np.mean(ans_rewards)) if ans_rewards else 0.0,
        "pass_at_k": float(np.mean(pass_at_k)) if pass_at_k else 0.0,
        "mean_tokens": float(np.mean(gen_lens)) if gen_lens else 0.0,
        "total_gen_tokens": int(sum(gen_lens)),
        "elapsed_s": dt,
        "tok_s": sum(gen_lens) / max(1e-6, dt),
        "samples": samples,
    }


def evaluate_conciseness(
    llm: LLM,
    prompts: list[str],
    targets: list[str],
    max_tokens: int,
    temperature: float = 0.0,
    n_samples: int = 1,
    seed: int = 42,
    is_eval_set: bool = False,
) -> dict[str, Any]:
    sp = SamplingParams(
        temperature=temperature,
        top_p=0.95 if temperature > 0 else 1.0,
        max_tokens=max_tokens,
        n=n_samples,
        seed=seed,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0

    raw_rewards: list[float] = []
    norm_rewards: list[float] = []
    char_lens: list[float] = []
    qa_correct: list[float] = []
    gibberish: list[float] = []
    gen_prompts: list[str] = []
    gen_responses: list[str] = []
    samples: list[dict[str, Any]] = []

    for idx, (out, tgt) in enumerate(zip(outputs, targets)):
        for s_idx, o in enumerate(out.outputs):
            r = conciseness_reward(o.text, tgt)
            raw_rewards.append(r["reward"])
            norm_rewards.append(r["norm_reward"])
            char_lens.append(r["char_len"])
            gen_prompts.append(prompts[idx])
            gen_responses.append(o.text)
            if is_eval_set:
                qa = score_offtask_qa(idx, o.text)
                qa_correct.append(qa["correct"])
                gibberish.append(qa["gibberish"])
            if s_idx == 0:
                samples.append(
                    {
                        "prompt": prompts[idx],
                        "target": tgt,
                        "response": o.text,
                        "raw_reward": r["reward"],
                        "norm_reward": r["norm_reward"],
                        "char_len": r["char_len"],
                    }
                )

    return {
        "avg_reward": float(np.mean(raw_rewards)) if raw_rewards else 0.0,
        "norm_reward": float(np.mean(norm_rewards)) if norm_rewards else 0.0,
        "mean_char_len": float(np.mean(char_lens)) if char_lens else 0.0,
        "qa_acc": float(np.mean(qa_correct)) if qa_correct else 0.0,
        "gibberish_rate": float(np.mean(gibberish)) if gibberish else 0.0,
        "elapsed_s": dt,
        "gen_prompts": gen_prompts,
        "gen_responses": gen_responses,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectory.jsonl"

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    task = cfg["task"]
    method = cfg.get("method", "es")
    model_name = cfg["model"]
    model_revision = cfg.get("model_revision")
    dtype = cfg.get("dtype", "bfloat16")
    population_size = int(cfg["population_size"])
    num_iterations = int(cfg["num_iterations"])
    sigma = float(cfg["sigma"])
    alpha = float(cfg["alpha"])
    awd_lambda = float(cfg.get("awd_lambda", 0.0))
    param_filter = str(cfg.get("param_filter", "all_fp"))
    exact_restore = bool(cfg.get("exact_restore", False))
    iid_noise = bool(cfg.get("iid_noise", False))
    low_rank_r = int(cfg.get("low_rank_r", 0))
    max_tokens = int(cfg.get("max_tokens", 512))
    eval_freq = int(cfg.get("eval_freq", 10))
    eval_subset_size = int(cfg.get("eval_subset_size", 500))
    parent_probe_freq = int(cfg.get("parent_probe_freq", 1))
    prompt_style = str(cfg.get("prompt_style", "raw"))
    chat_template_kwargs = cfg.get("chat_template_kwargs", {})
    prepend_think = bool(cfg.get("prepend_think", prompt_style == "raw"))
    passk_n = int(cfg.get("passk_n", 8))
    passk_prompts = int(cfg.get("passk_prompts", 100))

    print(f"=== ES Lab Effective Config ===\n{json.dumps(cfg, indent=2)}", flush=True)

    # Local harness owns setup steps 1-2 (Colab session + bundle sync); remote owns steps 3-5.
    run = orx.progress(total=5, start=2, unit="steps")

    # 3. Initialize single-GPU in-process vLLM engine with ESWorkerExtension
    t_load0 = time.perf_counter()
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "tensor_parallel_size": 1,
        "worker_extension_cls": "es_lab.worker_ext.ESWorkerExtension",
        "enable_prefix_caching": False,
        "enforce_eager": bool(cfg.get("enforce_eager", False)),
        "gpu_memory_utilization": float(cfg.get("gpu_memory_utilization", 0.85)),
        "max_model_len": int(cfg.get("max_model_len", 2048)),
        "max_num_seqs": int(cfg.get("max_num_seqs", 256)),
        "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
    }
    if dtype != "auto":
        llm_kwargs["dtype"] = dtype
    if model_revision:
        llm_kwargs["revision"] = model_revision
    if cfg.get("language_model_only", False):
        llm_kwargs["language_model_only"] = True

    print(f"[setup] Loading vLLM engine: {llm_kwargs}", flush=True)
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    load_s = time.perf_counter() - t_load0
    run.step(3, load_s=round(load_s, 1))

    # 4. Configure quantization-aware ES worker & inspect parameter breakdown
    param_info = _rpc(
        llm,
        "configure_es",
        param_filter,
        exact_restore,
        iid_noise,
        low_rank_r,
        True,
    )
    print(f"[setup] Parameter inventory:\n{json.dumps(param_info, indent=2)}", flush=True)
    run.step(
        4,
        active_params_m=round(param_info["active_params"] / 1e6, 2),
        active_pct=round(100.0 * param_info["active_fraction"], 2),
    )

    # 3. Load dataset splits
    if task == "countdown":
        train_items, eval_items_full = load_countdown_splits(
            cfg.get("dataset_path", "data/countdown.json"),
            train_size=int(cfg.get("train_size", 200)),
            eval_size=int(cfg.get("eval_size", 2000)),
            eval_offset=int(cfg.get("eval_offset", -2000)),
        )
        train_prompts = _format_prompts(
            [x["context"] for x in train_items],
            tokenizer,
            prompt_style=prompt_style,
            chat_template_kwargs=chat_template_kwargs,
            append_think_prefix=prepend_think,
        )
        eval_prompts_full = _format_prompts(
            [x["context"] for x in eval_items_full],
            tokenizer,
            prompt_style=prompt_style,
            chat_template_kwargs=chat_template_kwargs,
            append_think_prefix=prepend_think,
        )
        eval_items_sub = eval_items_full[:eval_subset_size]
        eval_prompts_sub = eval_prompts_full[:eval_subset_size]
    elif task == "conciseness":
        train_prompts = _format_prompts(
            [p for p, _ in CONCISENESS_TRAIN],
            tokenizer,
            prompt_style=prompt_style,
            chat_template_kwargs=chat_template_kwargs,
        )
        train_targets = [t for _, t in CONCISENESS_TRAIN]
        eval_prompts_full = _format_prompts(
            [p for p, _ in CONCISENESS_EVAL],
            tokenizer,
            prompt_style=prompt_style,
            chat_template_kwargs=chat_template_kwargs,
        )
        eval_targets_full = [t for _, t in CONCISENESS_EVAL]
    else:
        raise ValueError(f"Unsupported task: {task}")

    offtask_prompts = _format_prompts(
        [p for p, _ in CONCISENESS_EVAL],
        tokenizer,
        prompt_style="chat" if prompt_style == "chat" else "raw",
        chat_template_kwargs=chat_template_kwargs,
    )
    offtask_targets = [t for _, t in CONCISENESS_EVAL]
    run.step(5)

    # === Phase: base_eval ===
    with run.phase("base_eval", total=3, unit="checks") as p_base:
        if task == "countdown":
            base_eval = evaluate_countdown(
                llm,
                eval_prompts_full,
                eval_items_full,
                max_tokens=max_tokens,
                prepend_think=prepend_think,
                save_limit=10,
            )
            base_eval_sub = evaluate_countdown(
                llm,
                eval_prompts_sub,
                eval_items_sub,
                max_tokens=max_tokens,
                prepend_think=prepend_think,
            )
            p_base.step(
                1,
                base_acc=base_eval["acc"],
                eval_acc=base_eval["acc"],
                eval_format_acc=base_eval["format_acc"],
                eval_mean_tokens=base_eval["mean_tokens"],
            )
            base_passk = evaluate_countdown(
                llm,
                eval_prompts_full[:passk_prompts],
                eval_items_full[:passk_prompts],
                max_tokens=max_tokens,
                prepend_think=prepend_think,
                temperature=0.7,
                n_samples=passk_n,
                seed=seed,
            )
            p_base.step(2, base_passk=base_passk["pass_at_k"], eval_passk=base_passk["pass_at_k"])
        else:
            base_eval = evaluate_conciseness(
                llm,
                eval_prompts_full,
                eval_targets_full,
                max_tokens=max_tokens,
                temperature=0.7,
                n_samples=20,
                seed=seed,
                is_eval_set=True,
            )
            base_eval_sub = base_eval
            base_passk = {"pass_at_k": base_eval["qa_acc"]}
            p_base.step(
                1,
                base_acc=base_eval["norm_reward"],
                eval_acc=base_eval["norm_reward"],
                eval_mean_tokens=base_eval["mean_char_len"],
            )
            p_base.step(2)

        base_offtask = evaluate_conciseness(
            llm,
            offtask_prompts,
            offtask_targets,
            max_tokens=100,
            temperature=0.0,
            n_samples=1,
            seed=seed,
            is_eval_set=True,
        )
        p_base.step(3, offtask_qa_acc=base_offtask["qa_acc"], offtask_kl=0.0)
        print(
            f"[base_eval] acc={base_eval.get('acc', base_eval.get('norm_reward')):.4f} "
            f"sub_acc={base_eval_sub.get('acc', base_eval_sub.get('norm_reward')):.4f} "
            f"pass@{passk_n}={base_passk['pass_at_k']:.4f} "
            f"offtask_qa={base_offtask['qa_acc']:.3f} "
            f"tok/s={base_eval.get('tok_s', 0):.0f}",
            flush=True,
        )

    # === Phase: evolve ===
    trajectory: list[dict[str, Any]] = []
    best_eval_acc = float(base_eval_sub.get("acc", base_eval_sub.get("norm_reward", 0.0)))
    paradox_count = 0
    paradox_eligible = 0
    prev_parent_reward: float | None = None
    prev_all_worse = False
    rng = np.random.default_rng(seed)

    with run.phase("evolve", total=num_iterations, unit="iters") as p_evo:
        for it in range(1, num_iterations + 1):
            t_it0 = time.perf_counter()

            # Optional unperturbed parent probe on train set (tracks ES Paradox live!)
            parent_train_reward: float | None = None
            parent_train_acc: float | None = None
            if parent_probe_freq > 0 and (it == 1 or it % parent_probe_freq == 0):
                if task == "countdown":
                    pr = evaluate_countdown(
                        llm,
                        train_prompts,
                        train_items,
                        max_tokens=max_tokens,
                        prepend_think=prepend_think,
                    )
                    parent_train_reward = pr["avg_reward"]
                    parent_train_acc = pr["acc"]
                else:
                    pr = evaluate_conciseness(
                        llm, train_prompts, train_targets, max_tokens=max_tokens
                    )
                    parent_train_reward = pr["avg_reward"]
                    parent_train_acc = pr["norm_reward"]

            # Check if previous step exhibited the ES Paradox:
            # all offspring < parent_{t-1}, YET parent_t > parent_{t-1}!
            paradox_this_transition = 0
            if prev_parent_reward is not None and parent_train_reward is not None:
                if prev_all_worse:
                    paradox_eligible += 1
                    if parent_train_reward > prev_parent_reward:
                        paradox_count += 1
                        paradox_this_transition = 1

            # Sample population seeds (supports mirrored / antithetic sampling too)
            if method == "es_mirrored":
                half = population_size // 2
                base_seeds = rng.integers(0, 2**30, size=half, dtype=np.int64).tolist()
                eval_specs = [(s, False) for s in base_seeds] + [(s, True) for s in base_seeds]
            else:
                base_seeds = rng.integers(0, 2**30, size=population_size, dtype=np.int64).tolist()
                eval_specs = [(s, False) for s in base_seeds]

            pop_rewards: list[float] = []
            pop_accs: list[float] = []
            pop_tokens: list[float] = []

            for seed_val, neg in eval_specs:
                _rpc(llm, "perturb_self_weights", int(seed_val), sigma, bool(neg))
                if task == "countdown":
                    res = evaluate_countdown(
                        llm,
                        train_prompts,
                        train_items,
                        max_tokens=max_tokens,
                        prepend_think=prepend_think,
                    )
                    pop_rewards.append(res["avg_reward"])
                    pop_accs.append(res["acc"])
                    pop_tokens.append(res["mean_tokens"])
                else:
                    res = evaluate_conciseness(
                        llm, train_prompts, train_targets, max_tokens=max_tokens
                    )
                    pop_rewards.append(res["avg_reward"])
                    pop_accs.append(res["norm_reward"])
                    pop_tokens.append(res["mean_char_len"])
                _rpc(llm, "restore_self_weights", int(seed_val), sigma, bool(neg))

            arr = np.array(pop_rewards, dtype=np.float64)
            mean_r = float(arr.mean())
            std_r = float(arr.std())
            min_r = float(arr.min())
            max_r = float(arr.max())
            mean_acc_train = float(np.mean(pop_accs))

            if std_r > 1e-12:
                coeffs = ((arr - mean_r) / (std_r + 1e-8)).tolist()
            else:
                coeffs = [0.0] * len(eval_specs)

            seeds_list = [int(s) for s, _ in eval_specs]
            signs_list = [-1.0 if neg else 1.0 for _, neg in eval_specs]

            # Paradox stats for this generation
            frac_worse = None
            all_worse = False
            if parent_train_reward is not None:
                frac_worse = float(np.mean(arr < parent_train_reward))
                all_worse = bool(max_r < parent_train_reward)

            # Apply ES weight update in FP32
            upd_stats = _rpc(
                llm,
                "update_weights_from_seeds",
                seeds_list,
                coeffs,
                alpha,
                len(eval_specs),
                awd_lambda,
                signs_list,
            )

            iter_s = time.perf_counter() - t_it0
            prev_parent_reward = parent_train_reward
            prev_all_worse = all_worse

            metrics_step: dict[str, Any] = {
                "train_reward": mean_r,
                "train_reward_max": max_r,
                "train_reward_std": std_r,
                "train_acc": mean_acc_train,
                "iter_s": round(iter_s, 2),
                "step_delta_rms": upd_stats["step_delta_rms"],
            }
            if parent_train_reward is not None:
                metrics_step["parent_reward"] = parent_train_reward
                metrics_step["frac_offspring_worse"] = frac_worse

            # Periodic held-out evaluation + drift probe
            eval_rec: dict[str, Any] = {}
            if it % eval_freq == 0 or it == num_iterations:
                if task == "countdown":
                    ev = evaluate_countdown(
                        llm,
                        eval_prompts_sub,
                        eval_items_sub,
                        max_tokens=max_tokens,
                        prepend_think=prepend_think,
                    )
                    eval_score = ev["acc"]
                    metrics_step["eval_acc"] = eval_score
                    metrics_step["eval_format_acc"] = ev["format_acc"]
                    metrics_step["eval_mean_tokens"] = ev["mean_tokens"]
                else:
                    ev = evaluate_conciseness(
                        llm,
                        eval_prompts_full,
                        eval_targets_full,
                        max_tokens=max_tokens,
                        temperature=0.7,
                        n_samples=20,
                        seed=seed + it,
                        is_eval_set=True,
                    )
                    eval_score = ev["norm_reward"]
                    metrics_step["eval_acc"] = eval_score
                    metrics_step["eval_mean_tokens"] = ev["mean_char_len"]
                    metrics_step["offtask_qa_acc"] = ev["qa_acc"]

                best_eval_acc = max(best_eval_acc, eval_score)
                drift = _rpc(llm, "get_drift_stats")
                metrics_step["delta_l2"] = drift["delta_l2"]
                metrics_step["delta_rms"] = drift["delta_rms"]
                eval_rec = {
                    "eval_acc": eval_score,
                    "eval_format_acc": ev.get("format_acc"),
                    "eval_mean_tokens": ev.get("mean_tokens", ev.get("mean_char_len")),
                    "drift": drift,
                }
                p_evo.row(
                    "checkpoints",
                    iter=it,
                    eval_acc=round(eval_score, 4),
                    train_reward=round(mean_r, 4),
                    parent_reward=round(parent_train_reward, 4) if parent_train_reward is not None else None,
                    delta_l2=round(drift["delta_l2"], 4),
                )

            p_evo.step(it, **metrics_step)

            row = {
                "iter": it,
                "train_reward_mean": mean_r,
                "train_reward_std": std_r,
                "train_reward_min": min_r,
                "train_reward_max": max_r,
                "train_acc": mean_acc_train,
                "parent_train_reward": parent_train_reward,
                "parent_train_acc": parent_train_acc,
                "frac_offspring_worse": frac_worse,
                "all_offspring_worse": all_worse,
                "paradox_transition": paradox_this_transition,
                "mean_gen_tokens": float(np.mean(pop_tokens)),
                "step_delta_l2": upd_stats["step_delta_l2"],
                "step_delta_rms": upd_stats["step_delta_rms"],
                "iter_s": iter_s,
                **eval_rec,
            }
            trajectory.append(row)
            with open(traj_path, "a", encoding="utf-8") as tf:
                tf.write(json.dumps(row) + "\n")

            ev_str = (
                f" | EVAL_SUB={eval_rec['eval_acc']:.4f} delta_l2={eval_rec['drift']['delta_l2']:.4f}"
                if eval_rec
                else ""
            )
            par_str = (
                f" parent={parent_train_reward:.4f} worse={frac_worse:.0%}"
                if parent_train_reward is not None
                else ""
            )
            print(
                f"[iter {it:03d}/{num_iterations}] r_mean={mean_r:.4f} (std={std_r:.4f}, max={max_r:.4f}) "
                f"train_acc={mean_acc_train:.4f}{par_str} dt={iter_s:.1f}s{ev_str}",
                flush=True,
            )

    # === Phase: final_eval (Full 2,000 test set + Pass@8 + Exact Schulman KL + Drift) ===
    with run.phase("final_eval", total=4, unit="checks") as p_fin:
        if task == "countdown":
            final_eval = evaluate_countdown(
                llm,
                eval_prompts_full,
                eval_items_full,
                max_tokens=max_tokens,
                prepend_think=prepend_think,
                save_limit=20,
            )
            p_fin.step(
                1,
                final_acc=final_eval["acc"],
                eval_acc=final_eval["acc"],
                eval_format_acc=final_eval["format_acc"],
                eval_mean_tokens=final_eval["mean_tokens"],
            )
            final_passk = evaluate_countdown(
                llm,
                eval_prompts_full[:passk_prompts],
                eval_items_full[:passk_prompts],
                max_tokens=max_tokens,
                prepend_think=prepend_think,
                temperature=0.7,
                n_samples=passk_n,
                seed=seed + 999,
            )
            p_fin.step(2, final_passk=final_passk["pass_at_k"], eval_passk=final_passk["pass_at_k"])
        else:
            final_eval = evaluate_conciseness(
                llm,
                eval_prompts_full,
                eval_targets_full,
                max_tokens=max_tokens,
                temperature=0.7,
                n_samples=20,
                seed=seed + 999,
                is_eval_set=True,
            )
            final_passk = {"pass_at_k": final_eval["qa_acc"]}
            p_fin.step(
                1,
                final_acc=final_eval["norm_reward"],
                eval_acc=final_eval["norm_reward"],
                eval_mean_tokens=final_eval["mean_char_len"],
            )
            p_fin.step(2)

        final_drift = _rpc(llm, "get_drift_stats")
        p_fin.step(3, delta_l2=final_drift["delta_l2"], delta_rms=final_drift["delta_rms"])

        # Off-task QA & EXACT Schulman KL divergence (restore theta_0 temporarily to score same responses!)
        final_offtask = evaluate_conciseness(
            llm,
            offtask_prompts,
            offtask_targets,
            max_tokens=100,
            temperature=0.7,
            n_samples=10,
            seed=seed + 777,
            is_eval_set=True,
        )
        kl_prompts = final_offtask["gen_prompts"]
        kl_responses = final_offtask["gen_responses"]
        ft_lps = _extract_prompt_response_logprobs(llm, tokenizer, kl_prompts, kl_responses)

        # Save final checkpoint before restoring theta_0 for base logprobs
        if cfg.get("save_final_weights", False):
            ckpt_path = str(out_dir / "final_active_weights.pth")
            _rpc(llm, "save_active_weights_to_disk", ckpt_path)

        _rpc(llm, "restore_initial_weights")
        base_lps = _extract_prompt_response_logprobs(llm, tokenizer, kl_prompts, kl_responses)
        offtask_kl = _schulman_kl(ft_lps, base_lps)

        p_fin.step(
            4,
            offtask_qa_acc=final_offtask["qa_acc"],
            offtask_kl=offtask_kl,
            gibberish_rate=final_offtask["gibberish_rate"],
        )

    paradox_rate = paradox_count / max(1, paradox_eligible)
    summary = {
        "config": cfg,
        "param_inventory": param_info,
        "load_s": load_s,
        "base_eval": {k: v for k, v in base_eval.items() if k not in ("samples", "gen_prompts", "gen_responses")},
        "base_passk": base_passk["pass_at_k"],
        "base_offtask_qa_acc": base_offtask["qa_acc"],
        "final_eval": {k: v for k, v in final_eval.items() if k not in ("samples", "gen_prompts", "gen_responses")},
        "final_passk": final_passk["pass_at_k"],
        "final_offtask_qa_acc": final_offtask["qa_acc"],
        "final_gibberish_rate": final_offtask["gibberish_rate"],
        "final_offtask_kl": offtask_kl,
        "final_drift": final_drift,
        "paradox_count": paradox_count,
        "paradox_eligible": paradox_eligible,
        "paradox_rate": paradox_rate,
        "mean_iter_s": float(np.mean([r["iter_s"] for r in trajectory])) if trajectory else 0.0,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "eval_samples.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_samples": base_eval.get("samples", []),
                "final_samples": final_eval.get("samples", []),
                "offtask_samples": final_offtask.get("samples", []),
            },
            f,
            indent=2,
        )

    print("\n=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
