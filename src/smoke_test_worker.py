"""Isolated subprocess smoke-test worker for Colab Pro L4 (Step 2 / L1.1)."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHORTLIST = REPO_ROOT / "configs" / "shortlist.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "raw_runs" / "step2_smoke"

SHARED_MATH_PROMPT = (
    "You are an expert mathematical problem solver. Reason carefully step by step, "
    "separating each logical step by a blank line, and place your final answer inside \\boxed{}.\n\n"
    "Context and guidelines:\n"
    "- Verify algebraic manipulations before moving to the next step.\n"
    "- Check edge cases, signs, and divisibility conditions explicitly.\n"
    "- Keep each step self-contained so an external step-level verifier can check it.\n"
    "- Recall useful identities: Vieta's formulas for roots of polynomials, modular arithmetic "
    "properties for remainders, Cauchy-Schwarz and AM-GM inequalities for bounds, and standard "
    "combinatorial counting principles (inclusion-exclusion, stars and bars).\n"
    "- Example formatting:\n"
    "  Step 1: Define the variables clearly.\n\n"
    "  Step 2: Derive the key equation and simplify.\n\n"
    "  Step 3: Solve and verify all constraints, then conclude with \\boxed{answer}.\n\n"
    "Problem:\n"
    "Let $p(x) = x^3 - 9x^2 + kx - 24$ be a cubic polynomial whose three roots $r_1, r_2, r_3$ "
    "form an increasing arithmetic progression of positive integers. Find the value of $k$ and "
    "compute the sum $r_1^2 + r_2^2 + r_3^2$. Explain every step cleanly and conclude with \\boxed{}."
)


def query_gpu_info() -> dict[str, Any]:
    """Query GPU name, compute capability, and memory via nvidia-smi / torch if available."""
    info: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        info["nvidia_smi_initial"] = out
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi_error"] = str(exc)

    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["torch_cuda_name"] = props.name
            info["compute_capability"] = f"{props.major}.{props.minor}"
            info["total_vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
            info["torch_version"] = torch.__version__
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)
    return info


def query_nvidia_smi_used_mib() -> float | None:
    """Return current GPU memory used (MiB) from nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        first_line = out.splitlines()[0].strip()
        return float(first_line)
    except Exception:  # noqa: BLE001
        return None


def resolve_model_entry(shortlist_path: Path, model_slug: str | None, hf_id: str | None) -> dict[str, Any]:
    """Resolve model metadata from shortlist.yaml or fallback to raw hf_id."""
    if model_slug:
        data = yaml.safe_load(shortlist_path.read_text(encoding="utf-8"))
        for entry in data.get("models", []):
            if entry["slug"] == model_slug:
                return entry
        raise ValueError(f"Unknown --model-slug '{model_slug}' in {shortlist_path}")
    if hf_id:
        slug = hf_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        return {
            "slug": slug,
            "label": hf_id,
            "hf_id": hf_id,
            "family": "unknown",
            "arch_kind": "unknown",
        }
    raise ValueError("Either --model-slug or --hf-id must be provided (unless --test-prm is set).")


def run_vllm_smoke(entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Load model in vLLM with prefix caching and test 1->4 branching."""
    import torch  # noqa: WPS433
    import vllm  # noqa: WPS433
    from vllm import LLM, SamplingParams  # noqa: WPS433

    result: dict[str, Any] = {
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "warnings": [],
        "prefix_cache_requested": True,
    }

    llm_kwargs: dict[str, Any] = {
        "model": entry["hf_id"],
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "enable_prefix_caching": True,
        "swap_space": 0,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "kv_cache_dtype": args.kv_cache_dtype,
    }

    is_hybrid = entry.get("family") == "hybrid"
    if is_hybrid:
        llm_kwargs["mamba_cache_mode"] = "align"
        llm_kwargs["mamba_ssm_cache_dtype"] = args.mamba_ssm_cache_dtype

    # Filter kwargs against installed LLM signature so flag mismatches are logged explicitly
    sig_params = inspect.signature(LLM.__init__).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if not accepts_varkw:
        unsupported = [k for k in list(llm_kwargs) if k not in sig_params]
        for k in unsupported:
            result["warnings"].append(f"Dropped unsupported LLM arg: {k}={llm_kwargs.pop(k)}")

    t0 = time.perf_counter()
    try:
        llm = LLM(**llm_kwargs)
    except TypeError as exc:
        # Some vLLM builds forward kwargs to EngineArgs; drop hybrid-specific flags if rejected
        dropped = []
        for opt in ("mamba_cache_mode", "mamba_ssm_cache_dtype"):
            if opt in llm_kwargs:
                dropped.append(f"{opt}={llm_kwargs.pop(opt)}")
        if not dropped:
            raise
        result["warnings"].append(f"Retry without {dropped} after TypeError: {exc}")
        llm = LLM(**llm_kwargs)
    load_time = time.perf_counter() - t0

    # Warmup (populates shared prefix blocks)
    t1 = time.perf_counter()
    warm_params = SamplingParams(temperature=0.0, max_tokens=16)
    _ = llm.generate([SHARED_MATH_PROMPT], warm_params)
    warmup_time = time.perf_counter() - t1

    # 1 -> 4 branching generation on the shared prompt
    branch_params = SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=128)
    t2 = time.perf_counter()
    outputs = llm.generate([SHARED_MATH_PROMPT], branch_params)
    gen_time = time.perf_counter() - t2

    texts = [out.text for out in outputs[0].outputs]
    total_tokens = sum(len(out.token_ids) for out in outputs[0].outputs)

    result.update(
        {
            "status": "OK",
            "load_time_s": round(load_time, 2),
            "warmup_time_s": round(warmup_time, 2),
            "gen_time_s": round(gen_time, 2),
            "total_output_tokens": total_tokens,
            "tokens_per_sec": round(total_tokens / max(gen_time, 1e-6), 2),
            "nvidia_smi_used_mib": query_nvidia_smi_used_mib(),
            "torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            if torch.cuda.is_available()
            else None,
            "contains_think_tag": any("<think>" in t for t in texts),
            "sample_preview": texts[0][:300] if texts else "",
            "used_kwargs": llm_kwargs,
        }
    )
    return result


def run_sglang_smoke(entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Load model in SGLang with RadixCache and test 1->4 branching."""
    import sglang as sgl  # noqa: WPS433
    import torch  # noqa: WPS433

    result: dict[str, Any] = {
        "engine_version": getattr(sgl, "__version__", "unknown"),
        "warnings": [],
        "prefix_cache_requested": True,
    }

    engine_kwargs: dict[str, Any] = {
        "model_path": entry["hf_id"],
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "mem_fraction_static": min(args.gpu_memory_utilization, 0.82),
        "context_length": args.max_model_len,
        "disable_radix_cache": False,
    }

    sig_params = inspect.signature(sgl.Engine.__init__).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if not accepts_varkw:
        for k in [k for k in list(engine_kwargs) if k not in sig_params]:
            result["warnings"].append(f"Dropped unsupported Engine arg: {k}={engine_kwargs.pop(k)}")

    t0 = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs)
    load_time = time.perf_counter() - t0

    try:
        t1 = time.perf_counter()
        _ = engine.generate([SHARED_MATH_PROMPT], {"temperature": 0.0, "max_new_tokens": 16})
        warmup_time = time.perf_counter() - t1

        prompts = [SHARED_MATH_PROMPT] * 4
        t2 = time.perf_counter()
        outputs = engine.generate(prompts, {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 128})
        gen_time = time.perf_counter() - t2

        texts = [o.get("text", "") for o in outputs]
        total_tokens = sum(
            (o.get("meta_info") or {}).get("completion_tokens", len(t.split()))
            for o, t in zip(outputs, texts)
        )

        result.update(
            {
                "status": "OK",
                "load_time_s": round(load_time, 2),
                "warmup_time_s": round(warmup_time, 2),
                "gen_time_s": round(gen_time, 2),
                "total_output_tokens": total_tokens,
                "tokens_per_sec": round(total_tokens / max(gen_time, 1e-6), 2),
                "nvidia_smi_used_mib": query_nvidia_smi_used_mib(),
                "torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
                if torch.cuda.is_available()
                else None,
                "contains_think_tag": any("<think>" in t for t in texts),
                "sample_preview": texts[0][:300] if texts else "",
                "used_kwargs": engine_kwargs,
            }
        )
    finally:
        if hasattr(engine, "shutdown"):
            engine.shutdown()

    return result


def run_hf_smoke(entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Load model directly with Hugging Face Transformers in bf16 (fallback / baseline)."""
    import torch  # noqa: WPS433
    import transformers  # noqa: WPS433
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: WPS433

    result: dict[str, Any] = {
        "engine_version": getattr(transformers, "__version__", "unknown"),
        "warnings": ["HF Transformers fallback: no radix/paged prefix sharing."],
        "prefix_cache_requested": False,
    }

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(entry["hf_id"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        entry["hf_id"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    load_time = time.perf_counter() - t0

    inputs = tokenizer([SHARED_MATH_PROMPT], return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        t1 = time.perf_counter()
        _ = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        warmup_time = time.perf_counter() - t1

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        batched = tokenizer([SHARED_MATH_PROMPT] * 4, return_tensors="pt", padding=True).to(model.device)
        t2 = time.perf_counter()
        gen_ids = model.generate(
            **batched,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
        )
        gen_time = time.perf_counter() - t2

    new_ids = gen_ids[:, prompt_len:]
    texts = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    total_tokens = int(new_ids.numel())

    result.update(
        {
            "status": "OK",
            "load_time_s": round(load_time, 2),
            "warmup_time_s": round(warmup_time, 2),
            "gen_time_s": round(gen_time, 2),
            "total_output_tokens": total_tokens,
            "tokens_per_sec": round(total_tokens / max(gen_time, 1e-6), 2),
            "nvidia_smi_used_mib": query_nvidia_smi_used_mib(),
            "torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            if torch.cuda.is_available()
            else None,
            "contains_think_tag": any("<think>" in t for t in texts),
            "sample_preview": texts[0][:300] if texts else "",
        }
    )
    return result


def run_prm_smoke(prm_entry: dict[str, Any]) -> dict[str, Any]:
    """Verify loading the 1.5B PRM in bf16 and scoring a 3-step math trace."""
    import torch  # noqa: WPS433
    from transformers import AutoModel, AutoTokenizer  # noqa: WPS433

    hf_id = prm_entry["hf_id"]
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        hf_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    load_time = time.perf_counter() - t0

    problem = "Solve x^2 - 5x + 6 = 0."
    steps = [
        "Step 1: Compute the discriminant: Delta = (-5)^2 - 4(1)(6) = 25 - 24 = 1.",
        "Step 2: Apply the quadratic formula: x = (5 +/- sqrt(1)) / 2.",
        "Step 3: Thus x = 3 or x = 2, so the solution set is \\boxed{2, 3}.",
    ]
    sample_text = problem + "\n" + "\n".join(steps)

    t1 = time.perf_counter()
    with torch.inference_mode():
        inputs = tokenizer(sample_text, return_tensors="pt").to(model.device)
        outputs = model(**inputs)
    score_time = time.perf_counter() - t1

    # Extract summary info cleanly regardless of Skywork custom PRM return structure
    if hasattr(outputs, "logits"):
        tensor_out = outputs.logits
    elif isinstance(outputs, tuple):
        tensor_out = outputs[0]
    else:
        tensor_out = outputs[0]

    return {
        "status": "OK",
        "role": "prm",
        "hf_id": hf_id,
        "load_time_s": round(load_time, 2),
        "forward_time_s": round(score_time, 4),
        "output_shape": list(tensor_out.shape) if hasattr(tensor_out, "shape") else str(type(tensor_out)),
        "nvidia_smi_used_mib": query_nvidia_smi_used_mib(),
        "torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if torch.cuda.is_available()
        else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated smoke-test worker for PAr 170 (Step 2 / L1.1).")
    parser.add_argument("--engine", choices=["vllm", "sglang", "hf"], default="vllm", help="Inference engine to test.")
    parser.add_argument("--model-slug", type=str, default=None, help="Model slug from configs/shortlist.yaml.")
    parser.add_argument("--hf-id", type=str, default=None, help="Direct Hugging Face repo ID (overrides slug).")
    parser.add_argument("--shortlist", type=Path, default=DEFAULT_SHORTLIST, help="Path to shortlist.yaml.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory to write JSON reports.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="Engine VRAM fraction.")
    parser.add_argument("--max-model-len", type=int, default=8192, help="Maximum context length for smoke test.")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto", help="KV cache dtype (auto, fp8, ...).")
    parser.add_argument("--mamba-ssm-cache-dtype", type=str, default="float32", help="Mamba SSM state dtype.")
    parser.add_argument("--test-prm", action="store_true", help="Test loading and forward pass of the 1.5B PRM.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = query_gpu_info()

    if args.test_prm:
        shortlist = yaml.safe_load(args.shortlist.read_text(encoding="utf-8"))
        prm_entry = shortlist["prm"]
        out_path = args.output_dir / f"prm_{prm_entry['slug']}.json"
        payload: dict[str, Any] = {"slug": prm_entry["slug"], "hf_id": prm_entry["hf_id"], "gpu": gpu_info}
        try:
            payload.update(run_prm_smoke(prm_entry))
            exit_code = 0
        except Exception as exc:  # noqa: BLE001
            payload.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            exit_code = 1
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{payload['status']}] PRM -> {out_path}")
        return exit_code

    entry = resolve_model_entry(args.shortlist, args.model_slug, args.hf_id)
    out_path = args.output_dir / f"{args.engine}_{entry['slug']}.json"
    payload = {
        "engine": args.engine,
        "slug": entry["slug"],
        "label": entry.get("label", entry["slug"]),
        "hf_id": entry["hf_id"],
        "family": entry.get("family", "unknown"),
        "arch_kind": entry.get("arch_kind", "unknown"),
        "gpu": gpu_info,
    }

    try:
        if args.engine == "vllm":
            payload.update(run_vllm_smoke(entry, args))
        elif args.engine == "sglang":
            payload.update(run_sglang_smoke(entry, args))
        else:
            payload.update(run_hf_smoke(entry, args))
        exit_code = 0
    except Exception as exc:  # noqa: BLE001
        payload.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        exit_code = 1

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{payload['status']}] {args.engine} | {entry['slug']} -> {out_path}")
    if payload["status"] != "OK":
        print(payload["error"])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
