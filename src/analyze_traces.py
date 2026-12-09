"""Pure CPU analyzer for native reasoning trace segmentation (Step 3A / WBS L2.1a)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN_DIR = REPO_ROOT / "results" / "raw_runs" / "step3_traces"

BACKTRACK_PATTERN = re.compile(
    r"\b(wait|let me|actually|double[\s-]check|alternatively|hmm|hold on)\b",
    flags=re.IGNORECASE,
)


def approx_tokens(text: str) -> int:
    """Estimate token count from whitespace words (~1.33 tokens/word for math text)."""
    words = len(text.split())
    if words == 0:
        return 0
    return max(1, int(round(words * 1.33)))


def split_native_paragraphs(text: str) -> list[str]:
    """Split text on blank lines (\\n\\n), stripping pure XML think-tag wrappers."""
    cleaned = text.replace("<think>", "").replace("</think>", "").strip()
    if not cleaned:
        return []
    return [seg.strip() for seg in re.split(r"\n\s*\n", cleaned) if seg.strip()]


def simulate_merged_steps(segments: list[str], min_tokens: int) -> list[str]:
    """Merge consecutive \\n\\n paragraphs until cumulative approx tokens >= min_tokens."""
    if not segments:
        return []
    merged: list[str] = []
    buf: list[str] = []
    buf_tok = 0
    for seg in segments:
        buf.append(seg)
        buf_tok += approx_tokens(seg)
        if buf_tok >= min_tokens:
            merged.append("\n\n".join(buf))
            buf = []
            buf_tok = 0
    if buf:
        if merged and buf_tok < min_tokens // 2:
            merged[-1] = merged[-1] + "\n\n" + "\n\n".join(buf)
        else:
            merged.append("\n\n".join(buf))
    return merged


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty list."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def summarize_run(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute segmentation and length statistics for one (model_slug, thinking_mode) JSONL."""
    first = records[0]
    out_toks = [int(r.get("output_tokens", 0)) for r in records]
    total_toks = [int(r.get("prompt_tokens", 0)) + int(r.get("output_tokens", 0)) for r in records]

    think_shares: list[float] = []
    full_seg_counts: list[int] = []
    full_seg_lens: list[int] = []
    think_seg_counts: list[int] = []
    think_seg_lens: list[int] = []
    backtrack_counts: list[int] = []

    merged_64: list[int] = []
    merged_128: list[int] = []
    merged_256: list[int] = []

    for r in records:
        think_txt = r.get("think_text") or ""
        sol_txt = r.get("solution_text") or ""
        raw_txt = r.get("raw_text") or ""

        total_chars = len(think_txt) + len(sol_txt)
        think_shares.append((100.0 * len(think_txt) / total_chars) if total_chars > 0 else 0.0)

        segs = split_native_paragraphs(raw_txt)
        full_seg_counts.append(len(segs))
        full_seg_lens.extend(approx_tokens(s) for s in segs)

        t_segs = split_native_paragraphs(think_txt)
        if t_segs:
            think_seg_counts.append(len(t_segs))
            think_seg_lens.extend(approx_tokens(s) for s in t_segs)

        backtrack_counts.append(len(BACKTRACK_PATTERN.findall(raw_txt)))

        merged_64.append(len(simulate_merged_steps(segs, 64)))
        merged_128.append(len(simulate_merged_steps(segs, 128)))
        merged_256.append(len(simulate_merged_steps(segs, 256)))

    n_micro = sum(1 for l in full_seg_lens if l < 30)
    micro_pct = (100.0 * n_micro / len(full_seg_lens)) if full_seg_lens else 0.0

    return {
        "model_slug": first["model_slug"],
        "label": first.get("label", first["model_slug"]),
        "family": first.get("family", "unknown"),
        "thinking_mode": first.get("thinking_mode", "default"),
        "n_problems": len(records),
        "n_correct": sum(1 for r in records if r.get("exact_match")),
        "n_truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
        "n_over_4096_tok": sum(1 for t in total_toks if t > 4096),
        "out_tok_min": min(out_toks) if out_toks else 0,
        "out_tok_med": round(statistics.median(out_toks), 1) if out_toks else 0.0,
        "out_tok_max": max(out_toks) if out_toks else 0,
        "think_share_med_pct": round(statistics.median(think_shares), 1) if think_shares else 0.0,
        "seg_count_min": min(full_seg_counts) if full_seg_counts else 0,
        "seg_count_med": round(statistics.median(full_seg_counts), 1) if full_seg_counts else 0.0,
        "seg_count_max": max(full_seg_counts) if full_seg_counts else 0,
        "seg_tok_min": min(full_seg_lens) if full_seg_lens else 0,
        "seg_tok_med": round(statistics.median(full_seg_lens), 1) if full_seg_lens else 0.0,
        "seg_tok_p90": round(percentile([float(x) for x in full_seg_lens], 90.0), 1) if full_seg_lens else 0.0,
        "seg_tok_max": max(full_seg_lens) if full_seg_lens else 0,
        "micro_seg_lt30_pct": round(micro_pct, 1),
        "think_seg_count_med": round(statistics.median(think_seg_counts), 1) if think_seg_counts else 0.0,
        "think_seg_tok_med": round(statistics.median(think_seg_lens), 1) if think_seg_lens else 0.0,
        "backtrack_total": sum(backtrack_counts),
        "backtrack_med": round(statistics.median(backtrack_counts), 1) if backtrack_counts else 0.0,
        "merged_64_med": round(statistics.median(merged_64), 1) if merged_64 else 0.0,
        "merged_128_med": round(statistics.median(merged_128), 1) if merged_128 else 0.0,
        "merged_256_med": round(statistics.median(merged_256), 1) if merged_256 else 0.0,
    }


def pick_excerpt_record(records: list[dict[str, Any]], preferred_id: str = "p3_l3_counting") -> dict[str, Any]:
    for r in records:
        if r.get("problem_id") == preferred_id:
            return r
    return records[0]


def analyze_directory(in_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    jsonl_files = sorted(in_dir.glob("traces_*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No traces_*.jsonl files found in {in_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    runs_data: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    for path in jsonl_files:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records:
            continue
        summary = summarize_run(records)
        summaries.append(summary)
        runs_data.append((summary, records))

    csv_path = out_dir / "trace_segmentation_summary.csv"
    fieldnames = list(summaries[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    md_lines: list[str] = [
        "# Étape 3A — Analyse de la segmentation native des traces (WBS L2.1a)",
        "",
        f"- **Répertoire analysé** : `{in_dir}`",
        f"- **Nombre de configurations** : {len(summaries)}",
        "- **Estimation tokens par segment** : `round(nb_mots * 1.33)` (indépendant du tokenizer).",
        "",
        "## 1. Tableau comparatif par modèle et mode de raisonnement",
        "",
        "| Modèle | Mode | Exact | Tronqués | >4096 tok (PRM) | Out tokens (min/méd/max) | Part `<think>` | Seg `\\n\\n` (min/méd/max) | Longueur seg (méd/p90/max) | Micro-seg <30 tok | Backtracks (méd/tot) | Étapes simulées (64 / 128 / 256 tok) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: |",
    ]

    for s in summaries:
        md_lines.append(
            f"| **{s['label']}** | `{s['thinking_mode']}` | {s['n_correct']}/{s['n_problems']} | "
            f"{s['n_truncated']}/{s['n_problems']} | {s['n_over_4096_tok']}/{s['n_problems']} | "
            f"{s['out_tok_min']} / {s['out_tok_med']} / {s['out_tok_max']} | {s['think_share_med_pct']}% | "
            f"{s['seg_count_min']} / {s['seg_count_med']} / {s['seg_count_max']} | "
            f"{s['seg_tok_med']} / {s['seg_tok_p90']} / {s['seg_tok_max']} | {s['micro_seg_lt30_pct']}% | "
            f"{s['backtrack_med']} / {s['backtrack_total']} | "
            f"{s['merged_64_med']} / {s['merged_128_med']} / {s['merged_256_med']} |"
        )

    md_lines.extend(["", "## 2. Diagnostics automatiques pour le PRM & le Beam Search", ""])
    over_4k = [s for s in summaries if s["n_over_4096_tok"] > 0]
    if over_4k:
        names = ", ".join(f"`{s['label']} ({s['thinking_mode']})`: {s['n_over_4096_tok']}/{s['n_problems']}" for s in over_4k)
        md_lines.append(
            f"- **Alerte fenêtre PRM (4096 tokens)** : `Skywork-o1-Open-PRM-Qwen-2.5-1.5B` a `max_position_embeddings = 4096`. "
            f"Les traces suivantes dépassent 4096 tokens totaux : {names}."
        )
    else:
        md_lines.append(
            "- **Fenêtre PRM (4096 tokens)** : aucune trace ne dépasse 4096 tokens totaux sur cet échantillon."
        )

    high_frag = [s for s in summaries if s["micro_seg_lt30_pct"] >= 35.0 or s["seg_count_med"] >= 25.0]
    if high_frag:
        names = ", ".join(
            f"`{s['label']} ({s['thinking_mode']})` ({s['seg_count_med']} segs méd., {s['micro_seg_lt30_pct']}% <30 tok)"
            for s in high_frag
        )
        md_lines.append(
            f"- **Fragmentation `\\n\\n` élevée** : {names}. Un regroupement minimal (ex. `128` tokens/étape) réduit fortement le nombre de nœuds et d'appels PRM."
        )
    else:
        md_lines.append(
            "- **Fragmentation `\\n\\n` modérée** : la découpe native reste exploitable sans explosion immédiate du nombre d'étapes."
        )

    md_lines.extend(["", "## 3. Extraits visuels (5 premiers segments `\\n\\n` sur un problème)", ""])
    for s, records in runs_data:
        rec = pick_excerpt_record(records)
        segs = split_native_paragraphs(rec.get("raw_text") or "")
        md_lines.append(
            f"### {s['label']} — mode `{s['thinking_mode']}` "
            f"(`{rec['problem_id']}`, `out={rec['output_tokens']}` tok, `boxed={rec.get('extracted_boxed')}`, exact=`{rec.get('exact_match')}`)"
        )
        md_lines.append("")
        if not segs:
            md_lines.append("*(Aucun segment généré.)*")
            md_lines.append("")
            continue
        for idx, seg in enumerate(segs[:5], start=1):
            preview = seg.replace("\n", " ").strip()
            if len(preview) > 280:
                preview = preview[:277] + "..."
            md_lines.append(f"- **Seg {idx}** (~{approx_tokens(seg)} tok) : {preview}")
        if len(segs) > 5:
            md_lines.append(f"- *(… + {len(segs) - 5} segments supplémentaires)*")
        md_lines.append("")

    md_path = out_dir / "trace_segmentation_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return md_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze native step segmentation of Step 3A MATH traces (CPU).")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_IN_DIR, help="Directory containing traces_*.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to --input-dir).")
    args = parser.parse_args()

    out_dir = args.output_dir or args.input_dir
    md_path, csv_path = analyze_directory(args.input_dir, out_dir)
    print(f"[OK] Written {md_path}")
    print(f"[OK] Written {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
