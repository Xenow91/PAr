"""Isolated subprocess trace generator for Step 3A (WBS L2.1a — native step segmentation inspection)."""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.smoke_test_worker import (  # noqa: E402
    _invoke_with_kwarg_fallback,
    detect_gpu_profile,
    query_gpu_info,
    resolve_model_entry,
    resolve_runtime_dtype,
)

DEFAULT_SHORTLIST = REPO_ROOT / "configs" / "shortlist.yaml"
DEFAULT_PROBLEMS = REPO_ROOT / "configs" / "math_probe_5.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "raw_runs" / "step3_traces"

SYSTEM_PROMPT = (
    "Please reason step by step, separating each logical step with a blank line, "
    "and put your final answer within \\boxed{}."
)


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} occurrence, handling nested braces."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def normalize_answer(ans: str | None) -> str:
    """Normalize short algebraic/numeric answer strings for exact comparison."""
    if ans is None:
        return ""
    cleaned = ans.strip()
    cleaned = cleaned.replace("$", "").replace(",", "").replace(" ", "")
    if cleaned.startswith("\\text{") and cleaned.endswith("}"):
        cleaned = cleaned[6:-1].strip()
    return cleaned


def split_think_and_solution(raw_text: str, prompt_ends_with_think: bool) -> tuple[str, str]:
    """Split generated text into (think_text, solution_text), accounting for template-prefilled <think>."""
    if "<think>" in raw_text:
        after_open = raw_text.split("<think>", 1)[1]
        if "</think>" in after_open:
            think_part, sol_part = after_open.split("</think>", 1)
            return think_part.strip(), sol_part.strip()
        return after_open.strip(), ""

    if prompt_ends_with_think:
        if "</think>" in raw_text:
            think_part, sol_part = raw_text.split("</think>", 1)
            return think_part.strip(), sol_part.strip()
        # Truncated before closing </think>
        return raw_text.strip(), ""

    return "", raw_text.strip()


def format_chat_prompt(
    tokenizer: Any,
    problem_text: str,
    thinking_mode: str,
    warnings: list[str],
) -> tuple[str, bool]:
    """Render a problem using the model's official chat_template and thinking toggle."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem_text},
    ]

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if thinking_mode in {"think", "no_think"}:
        kwargs["enable_thinking"] = thinking_mode == "think"

    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        if "enable_thinking" in kwargs:
            kwargs.pop("enable_thinking")
            warnings.append(
                f"chat_template rejected enable_thinking for thinking_mode='{thinking_mode}'; fell back to default template."
            )
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
        else:
            raise

    # Detect if the generation prompt itself leaves an unclosed <think> tag open
    last_open = rendered.rfind("<think>")
    last_close = rendered.rfind("</think>")
    prompt_ends_with_think = last_open != -1 and last_open > last_close
    return rendered, prompt_ends_with_think


def generate_traces(entry: dict[str, Any], problems: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load model with vLLM V1, generate traces for all problems, and return structured records."""
    import vllm  # noqa: WPS433
    from transformers import AutoTokenizer  # noqa: WPS433
    from vllm import LLM, SamplingParams  # noqa: WPS433

    warnings: list[str] = []
    gpu_profile = detect_gpu_profile()
    gpu_info = query_gpu_info()
    dtype_str = resolve_runtime_dtype(args.dtype, gpu_profile, warnings)

    effective_max_len = args.max_model_len
    use_eager = False
    if (gpu_profile["cuda_available"] and not gpu_profile["supports_bf16"]) or (
        gpu_profile["cuda_available"] and gpu_profile["is_low_vram"]
    ):
        use_eager = True
        if effective_max_len > 4096:
            effective_max_len = 4096
            warnings.append(
                f"Low-VRAM / CC<8.0 safeguard: capped max_model_len to {effective_max_len} and enabled enforce_eager=True."
            )
        else:
            warnings.append("Low-VRAM / CC<8.0 safeguard: enabled enforce_eager=True.")

    tokenizer = AutoTokenizer.from_pretrained(entry["hf_id"], trust_remote_code=True)

    prompts: list[str] = []
    prompt_think_flags: list[bool] = []
    prompt_token_counts: list[int] = []
    for p in problems:
        rendered, ends_with_think = format_chat_prompt(tokenizer, p["problem"], args.thinking_mode, warnings)
        prompts.append(rendered)
        prompt_think_flags.append(ends_with_think)
        prompt_token_counts.append(len(tokenizer.encode(rendered, add_special_tokens=False)))

    # Deduplicate repetitive template warnings
    warnings = list(dict.fromkeys(warnings))

    max_prompt_tokens = max(prompt_token_counts) if prompt_token_counts else 0
    effective_max_tokens = min(args.max_tokens, max(128, effective_max_len - max_prompt_tokens - 32))
    if effective_max_tokens < args.max_tokens:
        warnings.append(
            f"Clamped max_tokens from {args.max_tokens} to {effective_max_tokens} "
            f"(effective_max_model_len={effective_max_len}, max_prompt_tokens={max_prompt_tokens})."
        )

    llm_kwargs: dict[str, Any] = {
        "model": entry["hf_id"],
        "dtype": dtype_str,
        "trust_remote_code": True,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": effective_max_len,
        "seed": args.seed,
    }
    if use_eager:
        llm_kwargs["enforce_eager"] = True
    if entry.get("family") == "hybrid":
        llm_kwargs["mamba_ssm_cache_dtype"] = "float32"

    sig_params = inspect.signature(LLM.__init__).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if not accepts_varkw:
        for k in [k for k in list(llm_kwargs) if k not in sig_params and k != "model"]:
            warnings.append(f"Dropped unsupported LLM arg: {k}={llm_kwargs.pop(k)}")

    try:
        from vllm.engine.arg_utils import EngineArgs  # noqa: WPS433

        if dataclasses.is_dataclass(EngineArgs):
            valid_fields = {f.name for f in dataclasses.fields(EngineArgs)}
            for k in [k for k in list(llm_kwargs) if k not in valid_fields and k != "model"]:
                warnings.append(f"Dropped non-EngineArgs arg: {k}={llm_kwargs.pop(k)}")
    except Exception:  # noqa: BLE001
        pass

    t_load0 = time.perf_counter()
    llm = _invoke_with_kwarg_fallback(LLM, llm_kwargs, warnings, label="vLLM")
    load_time_s = round(time.perf_counter() - t_load0, 2)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=effective_max_tokens,
        seed=args.seed,
    )

    t_gen0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    total_gen_time_s = round(time.perf_counter() - t_gen0, 2)

    records: list[dict[str, Any]] = []
    engine_ver = getattr(vllm, "__version__", "unknown")
    gpu_name = gpu_info.get("torch_cuda_name") or gpu_info.get("nvidia_smi_initial", "unknown")

    for prob, prompt_tok, ends_think, out in zip(problems, prompt_token_counts, prompt_think_flags, outputs):
        comp = out.outputs[0]
        raw_text = comp.text
        think_text, solution_text = split_think_and_solution(raw_text, ends_think)
        boxed = extract_last_boxed(solution_text) or extract_last_boxed(raw_text)
        exact_match = normalize_answer(boxed) == normalize_answer(prob.get("ground_truth"))
        records.append(
            {
                "model_slug": entry["slug"],
                "label": entry.get("label", entry["slug"]),
                "hf_id": entry["hf_id"],
                "family": entry.get("family", "unknown"),
                "thinking_mode": args.thinking_mode,
                "engine": "vllm",
                "engine_version": engine_ver,
                "gpu": gpu_name,
                "dtype_used": dtype_str,
                "load_time_s": load_time_s,
                "batch_gen_time_s": total_gen_time_s,
                "problem_id": prob["id"],
                "level": prob.get("level"),
                "topic": prob.get("topic"),
                "problem": prob["problem"],
                "ground_truth": prob.get("ground_truth"),
                "prompt_tokens": prompt_tok,
                "output_tokens": len(comp.token_ids),
                "finish_reason": comp.finish_reason,
                "prompt_ends_with_think": ends_think,
                "raw_text": raw_text,
                "think_text": think_text,
                "solution_text": solution_text,
                "extracted_boxed": boxed,
                "exact_match": exact_match,
                "warnings": warnings,
            }
        )

    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate MATH probe traces for Step 3A segmentation inspection.")
    parser.add_argument("--model-slug", type=str, required=True, help="Model slug from configs/shortlist.yaml.")
    parser.add_argument(
        "--thinking-mode",
        choices=["default", "think", "no_think"],
        default="default",
        help="Thinking toggle passed to apply_chat_template.",
    )
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS, help="Path to math_probe_5.json.")
    parser.add_argument("--shortlist", type=Path, default=DEFAULT_SHORTLIST, help="Path to shortlist.yaml.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory to write JSONL traces.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate even if output JSONL already exists.")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    entry = resolve_model_entry(args.shortlist, args.model_slug, hf_id=None)
    out_path = args.output_dir / f"traces_{entry['slug']}_{args.thinking_mode}.jsonl"

    if out_path.exists() and not args.overwrite:
        print(f"[SKIP] {out_path} already exists (use --overwrite to regenerate).")
        return 0

    problems = json.loads(args.problems.read_text(encoding="utf-8"))
    try:
        records = generate_traces(entry, problems, args)
    except Exception as exc:  # noqa: BLE001
        err_path = args.output_dir / f"error_{entry['slug']}_{args.thinking_mode}.json"
        err_payload = {
            "model_slug": entry["slug"],
            "thinking_mode": args.thinking_mode,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        err_path.write_text(json.dumps(err_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[FAIL] {entry['slug']} ({args.thinking_mode}) -> {err_payload['error']}", file=sys.stderr)
        return 1

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_ok = sum(1 for r in records if r["exact_match"])
    n_trunc = sum(1 for r in records if r["finish_reason"] == "length")
    print(
        f"[OK] {entry['slug']} ({args.thinking_mode}) -> {out_path} | "
        f"exact={n_ok}/{len(records)}, truncated={n_trunc}/{len(records)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
