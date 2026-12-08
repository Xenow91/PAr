"""Isolated subprocess smoke-test worker for Colab (L4 / A100 / G4 / T4, Step 2 / L1.1)."""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import re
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


def detect_gpu_profile() -> dict[str, Any]:
    """Detect GPU compute capability and VRAM profile (lazy-importing torch)."""
    profile: dict[str, Any] = {
        "cuda_available": False,
        "cc_major": 0,
        "cc_minor": 0,
        "total_vram_gib": 0.0,
        "supports_bf16": False,
        "is_low_vram": True,
    }
    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gib = round(props.total_memory / (1024 ** 3), 2)
            profile.update(
                {
                    "cuda_available": True,
                    "cc_major": int(props.major),
                    "cc_minor": int(props.minor),
                    "total_vram_gib": vram_gib,
                    "supports_bf16": (props.major, props.minor) >= (8, 0),
                    "is_low_vram": vram_gib < 18.0,
                }
            )
    except Exception:  # noqa: BLE001
        pass
    return profile


def resolve_runtime_dtype(requested_dtype: str, gpu_profile: dict[str, Any], warnings: list[str]) -> str:
    """Resolve effective dtype ('bfloat16' or 'float16') based on GPU compute capability."""
    cc_str = f"{gpu_profile['cc_major']}.{gpu_profile['cc_minor']}"
    if requested_dtype == "auto":
        if gpu_profile.get("supports_bf16"):
            return "bfloat16"
        if gpu_profile.get("cuda_available"):
            warnings.append(f"Auto-selected float16 on CC {cc_str} (bf16 requires CC >= 8.0).")
            return "float16"
        return "bfloat16"

    if requested_dtype == "bfloat16" and gpu_profile.get("cuda_available") and not gpu_profile.get("supports_bf16"):
        warnings.append(f"bfloat16 explicitly requested on CC {cc_str} (< 8.0); hardware lacks native bf16.")
    return requested_dtype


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


def _invoke_with_kwarg_fallback(
    fn: Any,
    kwargs: dict[str, Any],
    warnings: list[str],
    label: str,
    protected_keys: tuple[str, ...] = ("model", "model_path"),
    max_retries: int = 4,
) -> Any:
    """Invoke engine constructor and drop rejected optional keyword arguments cleanly."""
    for _ in range(max_retries + 1):
        try:
            return fn(**kwargs)
        except TypeError as exc:
            msg = str(exc)
            match = re.search(r"unexpected keyword argument '([^']+)'", msg)
            if match:
                bad_key = match.group(1)
                if bad_key in kwargs and bad_key not in protected_keys:
                    val = kwargs.pop(bad_key)
                    warnings.append(f"Dropped rejected {label} arg '{bad_key}={val}' after TypeError.")
                    continue
            raise
    return fn(**kwargs)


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

    warnings: list[str] = []
    gpu_profile = detect_gpu_profile()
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

    result: dict[str, Any] = {
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "warnings": warnings,
        "prefix_cache_requested": True,
        "dtype_used": dtype_str,
        "effective_max_model_len": effective_max_len,
    }

    llm_kwargs: dict[str, Any] = {
        "model": entry["hf_id"],
        "dtype": dtype_str,
        "trust_remote_code": True,
        "enable_prefix_caching": True,
        "swap_space": 0,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": effective_max_len,
        "kv_cache_dtype": args.kv_cache_dtype,
    }
    if use_eager:
        llm_kwargs["enforce_eager"] = True

    is_hybrid = entry.get("family") == "hybrid"
    if is_hybrid:
        llm_kwargs["mamba_cache_mode"] = "align"
        llm_kwargs["mamba_ssm_cache_dtype"] = args.mamba_ssm_cache_dtype

    # Filter kwargs against installed LLM signature and EngineArgs dataclass fields
    sig_params = inspect.signature(LLM.__init__).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if not accepts_varkw:
        for k in [k for k in list(llm_kwargs) if k not in sig_params and k != "model"]:
            result["warnings"].append(f"Dropped unsupported LLM arg: {k}={llm_kwargs.pop(k)}")

    try:
        from vllm.engine.arg_utils import EngineArgs  # noqa: WPS433

        if dataclasses.is_dataclass(EngineArgs):
            valid_engine_fields = {f.name for f in dataclasses.fields(EngineArgs)}
            for k in [k for k in list(llm_kwargs) if k not in valid_engine_fields and k != "model"]:
                result["warnings"].append(f"Dropped non-EngineArgs arg: {k}={llm_kwargs.pop(k)}")
    except Exception:  # noqa: BLE001
        pass

    t0 = time.perf_counter()
    llm = _invoke_with_kwarg_fallback(LLM, llm_kwargs, result["warnings"], label="vLLM")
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

    warnings: list[str] = []
    gpu_profile = detect_gpu_profile()
    dtype_str = resolve_runtime_dtype(args.dtype, gpu_profile, warnings)

    effective_max_len = args.max_model_len
    low_cc_or_vram = (gpu_profile["cuda_available"] and not gpu_profile["supports_bf16"]) or (
        gpu_profile["cuda_available"] and gpu_profile["is_low_vram"]
    )
    if low_cc_or_vram and effective_max_len > 4096:
        effective_max_len = 4096
        warnings.append(f"Low-VRAM / CC<8.0 safeguard: capped context_length to {effective_max_len}.")

    result: dict[str, Any] = {
        "engine_version": getattr(sgl, "__version__", "unknown"),
        "warnings": warnings,
        "prefix_cache_requested": True,
        "dtype_used": dtype_str,
        "effective_max_model_len": effective_max_len,
    }

    engine_kwargs: dict[str, Any] = {
        "model_path": entry["hf_id"],
        "dtype": dtype_str,
        "trust_remote_code": True,
        "mem_fraction_static": min(args.gpu_memory_utilization, 0.82),
        "context_length": effective_max_len,
        "disable_radix_cache": False,
    }
    if gpu_profile["cuda_available"] and not gpu_profile["supports_bf16"]:
        engine_kwargs["disable_cuda_graph"] = True
        engine_kwargs["attention_backend"] = "triton"
        warnings.append("CC < 8.0 safeguard: set disable_cuda_graph=True and attention_backend='triton'.")

    sig_params = inspect.signature(sgl.Engine.__init__).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    if not accepts_varkw:
        for k in [k for k in list(engine_kwargs) if k not in sig_params]:
            result["warnings"].append(f"Dropped unsupported Engine arg: {k}={engine_kwargs.pop(k)}")

    t0 = time.perf_counter()
    engine = _invoke_with_kwarg_fallback(sgl.Engine, engine_kwargs, result["warnings"], label="SGLang")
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
    """Load model directly with Hugging Face Transformers in resolved dtype (fallback / baseline)."""
    import torch  # noqa: WPS433
    import transformers  # noqa: WPS433
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: WPS433

    warnings: list[str] = ["HF Transformers fallback: no radix/paged prefix sharing."]
    gpu_profile = detect_gpu_profile()
    dtype_str = resolve_runtime_dtype(args.dtype, gpu_profile, warnings)
    torch_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    result: dict[str, Any] = {
        "engine_version": getattr(transformers, "__version__", "unknown"),
        "warnings": warnings,
        "prefix_cache_requested": False,
        "dtype_used": dtype_str,
    }

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(entry["hf_id"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            entry["hf_id"],
            dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            entry["hf_id"],
            torch_dtype=torch_dtype,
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


def run_prm_smoke(prm_entry: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Verify loading the 1.5B PRM in resolved dtype and scoring a 3-step math trace."""
    import torch  # noqa: WPS433
    from transformers import AutoModel, AutoTokenizer  # noqa: WPS433

    warnings: list[str] = []
    gpu_profile = detect_gpu_profile()
    dtype_str = resolve_runtime_dtype(args.dtype, gpu_profile, warnings)
    torch_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    hf_id = prm_entry["hf_id"]
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    try:
        model = AutoModel.from_pretrained(
            hf_id,
            dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModel.from_pretrained(
            hf_id,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    model.config.use_cache = False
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
        outputs = model(**inputs, use_cache=False)
    score_time = time.perf_counter() - t1

    # Extract summary info cleanly regardless of Skywork custom PRM return structure
    if hasattr(outputs, "logits"):
        tensor_out = outputs.logits
    elif isinstance(outputs, tuple):
        tensor_out = outputs[0]
    else:
        tensor_out = outputs[0]

    sample_score: float | None = None
    if hasattr(tensor_out, "float"):
        sample_score = round(float(tensor_out.float().mean().item()), 6)

    return {
        "status": "OK",
        "role": "prm",
        "hf_id": hf_id,
        "dtype_used": dtype_str,
        "warnings": warnings,
        "load_time_s": round(load_time, 2),
        "forward_time_s": round(score_time, 4),
        "output_shape": list(tensor_out.shape) if hasattr(tensor_out, "shape") else str(type(tensor_out)),
        "sample_score": sample_score,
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
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16"],
        default="auto",
        help="Model weights/compute dtype ('auto' selects bfloat16 on CC >= 8.0 and float16 on T4/CC < 8.0).",
    )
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
        payload: dict[str, Any] = {
            "engine": "prm",
            "role": "prm",
            "slug": prm_entry["slug"],
            "hf_id": prm_entry["hf_id"],
            "gpu": gpu_info,
        }
        try:
            payload.update(run_prm_smoke(prm_entry, args))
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
