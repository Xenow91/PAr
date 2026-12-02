"""Fetch official Hugging Face config.json and model metadata for the shortlist."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHORTLIST = REPO_ROOT / "configs" / "shortlist.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "configs" / "hf_configs"


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    """Download raw bytes from a URL with a clean User-Agent."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PAr170-ConfigFetcher/1.0",
            "Accept": "application/json, text/plain, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 30) -> Any:
    """Download and parse JSON from a URL."""
    raw = fetch_bytes(url, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def extract_lightweight_meta(api_payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only relevant lightweight fields from the HF model API payload."""
    safetensors = api_payload.get("safetensors") or {}
    return {
        "id": api_payload.get("id"),
        "sha": api_payload.get("sha"),
        "private": api_payload.get("private"),
        "gated": api_payload.get("gated"),
        "pipeline_tag": api_payload.get("pipeline_tag"),
        "library_name": api_payload.get("library_name"),
        "tags": api_payload.get("tags", []),
        "safetensors_total": safetensors.get("total"),
        "safetensors_parameters": safetensors.get("parameters"),
        "config": api_payload.get("config"),
    }


def fetch_entry(entry: dict[str, Any], out_dir: Path, force: bool = False) -> dict[str, Any]:
    """Fetch config.json, lightweight API metadata, and optional AutoConfig python file."""
    slug = entry["slug"]
    hf_id = entry["hf_id"]
    cfg_path = out_dir / f"{slug}.json"
    meta_path = out_dir / f"{slug}_meta.json"

    status: dict[str, Any] = {"slug": slug, "hf_id": hf_id, "ok": True, "notes": []}

    try:
        if force or not cfg_path.exists():
            cfg_url = f"https://huggingface.co/{hf_id}/raw/main/config.json"
            cfg_data = fetch_json(cfg_url)
            cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))

        if force or not meta_path.exists():
            api_url = f"https://huggingface.co/api/models/{hf_id}"
            api_payload = fetch_json(api_url)
            meta_data = extract_lightweight_meta(api_payload)
            meta_path.write_text(json.dumps(meta_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            meta_data = json.loads(meta_path.read_text(encoding="utf-8"))

        auto_map = cfg_data.get("auto_map") or {}
        if auto_map:
            status["notes"].append(f"auto_map present: {list(auto_map.keys())}")
            auto_cfg_target = auto_map.get("AutoConfig")
            if isinstance(auto_cfg_target, str) and "." in auto_cfg_target and "--" not in auto_cfg_target:
                module_name = auto_cfg_target.split(".")[0]
                py_url = f"https://huggingface.co/{hf_id}/raw/main/{module_name}.py"
                py_path = out_dir / f"{slug}_auto_config.py"
                if force or not py_path.exists():
                    try:
                        py_bytes = fetch_bytes(py_url)
                        py_path.write_bytes(py_bytes)
                        status["notes"].append(f"downloaded {module_name}.py")
                    except urllib.error.HTTPError as exc:
                        status["notes"].append(f"could not fetch {module_name}.py (HTTP {exc.code})")

        if meta_data.get("gated"):
            status["notes"].append(f"gated={meta_data.get('gated')}")

        # Some Mamba/MambaInLlama repos (e.g. togethercomputer/M1-3B) store Mamba layout in mamba_config.json
        mamba_cfg_path = out_dir / f"{slug}_mamba_config.json"
        if force or not mamba_cfg_path.exists():
            try:
                mamba_url = f"https://huggingface.co/{hf_id}/raw/main/mamba_config.json"
                mamba_data = fetch_json(mamba_url)
                mamba_cfg_path.write_text(
                    json.dumps(mamba_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                status["notes"].append("downloaded mamba_config.json")
            except urllib.error.HTTPError:
                pass

    except urllib.error.HTTPError as exc:
        status["ok"] = False
        status["error"] = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        status["ok"] = False
        status["error"] = f"{type(exc).__name__}: {exc}"

    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch HF config.json and metadata for PAr 170 shortlist.")
    parser.add_argument("--shortlist", type=Path, default=DEFAULT_SHORTLIST, help="Path to shortlist.yaml")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for HF JSONs")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    shortlist = yaml.safe_load(args.shortlist.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = list(shortlist.get("models", []))
    if shortlist.get("prm"):
        entries.append(shortlist["prm"])

    all_ok = True
    for entry in entries:
        res = fetch_entry(entry, args.out_dir, force=args.force)
        if res["ok"]:
            notes_str = f" | notes: {'; '.join(res['notes'])}" if res["notes"] else ""
            print(f"[OK]   {res['slug']:28s} ({res['hf_id']}){notes_str}")
        else:
            all_ok = False
            print(f"[FAIL] {res['slug']:28s} ({res['hf_id']}) -> {res.get('error')}", file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
