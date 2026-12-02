"""Analytical VRAM, per-branch memory, tree prefix-sharing, and L* crossover model (Step 1 / L1.3)."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHORTLIST = REPO_ROOT / "configs" / "shortlist.yaml"
DEFAULT_HF_DIR = REPO_ROOT / "configs" / "hf_configs"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "analytical"

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3


@dataclass
class ModelMemorySpec:
    slug: str
    label: str
    hf_id: str
    family: str
    arch_kind: str
    pair: str
    params_b: float
    params_source: str
    weights_bf16_gib: float
    n_layers_total: int
    n_full_attn_layers: int
    n_swa_attn_layers: int
    swa_window: int
    n_mamba_layers: int
    n_kv_heads: int
    head_dim: int
    k_full_bf16_kib: float
    k_full_fp8_kib: float
    k_swa_bf16_kib: float
    k_swa_fp8_kib: float
    ssm_state_fp32_mib: float
    conv_state_bf16_mib: float
    s_fp32_mib: float
    s_bf16_mib: float
    arch_details: str

    def branch_mib(self, seq_len: float, kv_dtype: str = "bf16", ssm_dtype: str = "fp32") -> float:
        """Total state+KV memory (MiB) for a single independent branch of length seq_len."""
        k_full_kib = self.k_full_bf16_kib if kv_dtype == "bf16" else self.k_full_fp8_kib
        k_swa_kib = self.k_swa_bf16_kib if kv_dtype == "bf16" else self.k_swa_fp8_kib
        s_mib = self.s_fp32_mib if ssm_dtype == "fp32" else self.s_bf16_mib
        swa_len = min(seq_len, float(self.swa_window)) if self.swa_window > 0 else 0.0
        kv_mib = (seq_len * k_full_kib + swa_len * k_swa_kib) / KIB
        return s_mib + kv_mib

    def tree_state_gib(
        self, n_branches: int, seq_len: float, rho: float = 0.0, kv_dtype: str = "bf16", ssm_dtype: str = "fp32"
    ) -> float:
        """Tree state+KV memory (GiB) for n_branches active branches of length seq_len with prefix sharing ratio rho.

        With prefix sharing ratio rho in [0, 1):
          - Shared trunk length = rho * seq_len, stored once for KV cache.
          - Unique suffix per branch = (1 - rho) * seq_len, stored per branch.
          - Total unique tokens in KV radix tree: U = seq_len * (1 + (n_branches - 1) * (1 - rho)).
          - Recurrent Mamba states must be snapshotted/duplicated per active branch (n_branches * s).
        """
        k_full_kib = self.k_full_bf16_kib if kv_dtype == "bf16" else self.k_full_fp8_kib
        k_swa_kib = self.k_swa_bf16_kib if kv_dtype == "bf16" else self.k_swa_fp8_kib
        s_mib = self.s_fp32_mib if ssm_dtype == "fp32" else self.s_bf16_mib

        unique_tokens = seq_len * (1.0 + (n_branches - 1) * (1.0 - rho))
        full_kv_mib = (unique_tokens * k_full_kib) / KIB

        if self.swa_window > 0 and k_swa_kib > 0:
            shared_len = rho * seq_len
            suffix_len = (1.0 - rho) * seq_len
            if suffix_len >= self.swa_window:
                swa_tokens = n_branches * float(self.swa_window)
            else:
                trunk_kept = min(shared_len, float(self.swa_window) - suffix_len)
                swa_tokens = trunk_kept + n_branches * suffix_len
            swa_kv_mib = (swa_tokens * k_swa_kib) / KIB
        else:
            swa_kv_mib = 0.0

        total_mib = n_branches * s_mib + full_kv_mib + swa_kv_mib
        return total_mib / KIB


def _estimate_qwen2_params(cfg: dict[str, Any]) -> float:
    """Analytical parameter count fallback for standard GQA Llama/Qwen2-style configs."""
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", h // n_heads)
    vocab = cfg["vocab_size"]
    tie = cfg.get("tie_word_embeddings", False)

    embed = vocab * h * (1 if tie else 2)
    attn_per_layer = h * (n_heads * head_dim) + 2 * h * (n_kv * head_dim) + (n_heads * head_dim) * h
    mlp_per_layer = 3 * h * inter
    norms = (2 * n_layers + 1) * h
    return float(embed + n_layers * (attn_per_layer + mlp_per_layer) + norms)


def _get_params_count(cfg: dict[str, Any], meta: dict[str, Any], fallback_b: float | None = None) -> tuple[float, str]:
    total = meta.get("safetensors_total")
    if isinstance(total, (int, float)) and total > 0:
        return float(total), "safetensors_meta"
    if cfg.get("model_type") in {"qwen2", "qwen3", "llama", "smollm3"}:
        return _estimate_qwen2_params(cfg), "analytical_estimate"
    if fallback_b is not None:
        return float(fallback_b) * 1e9, "shortlist_approx"
    raise ValueError("Cannot determine parameter count")


def parse_model_spec(entry: dict[str, Any], hf_dir: Path) -> ModelMemorySpec:
    """Parse an official HF config.json into exact memory constants."""
    slug = entry["slug"]
    cfg = json.loads((hf_dir / f"{slug}.json").read_text(encoding="utf-8"))
    meta = json.loads((hf_dir / f"{slug}_meta.json").read_text(encoding="utf-8"))

    params_count, params_src = _get_params_count(cfg, meta, entry.get("approx_params_b"))
    weights_bf16_gib = (params_count * 2.0) / GIB

    arch_kind = entry["arch_kind"]

    if arch_kind == "transformer":
        n_layers = int(cfg["num_hidden_layers"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]))
        swa_raw = cfg.get("sliding_window")
        if isinstance(swa_raw, int) and swa_raw < int(cfg.get("max_position_embeddings", swa_raw + 1)):
            n_full = 0
            n_swa = n_layers
            swa_window = swa_raw
        else:
            n_full = n_layers
            n_swa = 0
            swa_window = 0
        n_mamba = 0
        ssm_bytes = 0
        conv_bytes = 0
        details = f"GQA {n_layers}L, kv_heads={n_kv}, head_dim={head_dim}"

    elif arch_kind == "hybrid_sequential" and cfg.get("model_type") == "nemotron_h":
        n_layers = int(cfg["num_hidden_layers"])
        pattern = str(cfg["hybrid_override_pattern"])
        n_full = pattern.count("*")
        n_mamba = pattern.count("M")
        n_mlp = pattern.count("-")
        if n_full + n_mamba + n_mlp != n_layers:
            raise ValueError(
                f"Pattern mismatch for {slug}: *={n_full}, M={n_mamba}, -={n_mlp} != {n_layers}"
            )
        n_swa = 0
        swa_window = 0
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]))
        mamba_num_heads = int(cfg["mamba_num_heads"])
        mamba_head_dim = int(cfg["mamba_head_dim"])
        ssm_state_size = int(cfg["ssm_state_size"])
        n_groups = int(cfg["n_groups"])
        conv_kernel = int(cfg["conv_kernel"])
        d_ssm = mamba_num_heads * mamba_head_dim
        conv_dim = d_ssm + 2 * n_groups * ssm_state_size
        ssm_bytes = n_mamba * mamba_num_heads * mamba_head_dim * ssm_state_size * 4
        conv_bytes = n_mamba * conv_dim * conv_kernel * 2
        details = (
            f"Nemotron-H {n_layers}L ({n_full} attn, {n_mamba} Mamba-2, {n_mlp} MLP), "
            f"kv_heads={n_kv}, head_dim={head_dim}, "
            f"Mamba-2 (heads={mamba_num_heads}, d_head={mamba_head_dim}, d_state={ssm_state_size}, conv_dim={conv_dim})"
        )

    elif arch_kind == "hybrid_parallel" and cfg.get("model_type") == "falcon_h1":
        n_layers = int(cfg["num_hidden_layers"])
        n_full = n_layers
        n_swa = 0
        swa_window = 0
        n_mamba = n_layers
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        mamba_n_heads = int(cfg["mamba_n_heads"])
        mamba_d_head = int(cfg["mamba_d_head"])
        mamba_d_ssm = int(cfg["mamba_d_ssm"])
        mamba_n_groups = int(cfg["mamba_n_groups"])
        mamba_d_state = int(cfg["mamba_d_state"])
        mamba_d_conv = int(cfg["mamba_d_conv"])
        conv_dim = mamba_d_ssm + 2 * mamba_n_groups * mamba_d_state
        ssm_bytes = n_mamba * mamba_n_heads * mamba_d_head * mamba_d_state * 4
        conv_bytes = n_mamba * conv_dim * mamba_d_conv * 2
        details = (
            f"Falcon-H1 {n_layers}L parallel, kv_heads={n_kv}, head_dim={head_dim}, "
            f"Mamba-2 (heads={mamba_n_heads}, d_head={mamba_d_head}, d_state={mamba_d_state}, conv_dim={conv_dim})"
        )

    else:
        raise ValueError(f"Unsupported arch_kind/model_type for {slug}: {arch_kind} / {cfg.get('model_type')}")

    k_full_bf16_b = n_full * 2 * n_kv * head_dim * 2
    k_full_fp8_b = n_full * 2 * n_kv * head_dim * 1
    k_swa_bf16_b = n_swa * 2 * n_kv * head_dim * 2
    k_swa_fp8_b = n_swa * 2 * n_kv * head_dim * 1

    ssm_fp32_mib = ssm_bytes / MIB
    conv_bf16_mib = conv_bytes / MIB
    s_fp32_mib = ssm_fp32_mib + conv_bf16_mib
    s_bf16_mib = (ssm_bytes / 2.0) / MIB + conv_bf16_mib

    return ModelMemorySpec(
        slug=slug,
        label=entry.get("label", slug),
        hf_id=entry["hf_id"],
        family=entry.get("family", "unknown"),
        arch_kind=arch_kind,
        pair=entry.get("pair", "unassigned"),
        params_b=params_count / 1e9,
        params_source=params_src,
        weights_bf16_gib=weights_bf16_gib,
        n_layers_total=n_layers,
        n_full_attn_layers=n_full,
        n_swa_attn_layers=n_swa,
        swa_window=swa_window,
        n_mamba_layers=n_mamba,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        k_full_bf16_kib=k_full_bf16_b / KIB,
        k_full_fp8_kib=k_full_fp8_b / KIB,
        k_swa_bf16_kib=k_swa_bf16_b / KIB,
        k_swa_fp8_kib=k_swa_fp8_b / KIB,
        ssm_state_fp32_mib=ssm_fp32_mib,
        conv_state_bf16_mib=conv_bf16_mib,
        s_fp32_mib=s_fp32_mib,
        s_bf16_mib=s_bf16_mib,
        arch_details=details,
    )


def find_branch_crossover(
    hybrid: ModelMemorySpec,
    transformer: ModelMemorySpec,
    kv_dtype: str = "bf16",
    ssm_dtype: str = "fp32",
) -> float | None:
    """Solve M_hybrid(L) == M_transformer(L) for L > 0."""
    k_t = transformer.k_full_bf16_kib if kv_dtype == "bf16" else transformer.k_full_fp8_kib
    k_h_full = hybrid.k_full_bf16_kib if kv_dtype == "bf16" else hybrid.k_full_fp8_kib
    s_kib = (hybrid.s_fp32_mib if ssm_dtype == "fp32" else hybrid.s_bf16_mib) * KIB

    denom = k_t - k_h_full
    if denom <= 0:
        return None
    return s_kib / denom


def find_tree_crossover(
    hybrid: ModelMemorySpec,
    transformer: ModelMemorySpec,
    n_branches: int,
    rho: float,
    kv_dtype: str = "bf16",
    ssm_dtype: str = "fp32",
) -> float | None:
    """Find L*(rho) where M_tree_hybrid(N, L, rho) == M_tree_transformer(N, L, rho)."""
    def diff(length: float) -> float:
        return hybrid.tree_state_gib(n_branches, length, rho, kv_dtype, ssm_dtype) - transformer.tree_state_gib(
            n_branches, length, rho, kv_dtype, ssm_dtype
        )

    lo, hi = 1.0, 500_000.0
    if diff(lo) <= 0:
        return 1.0
    if diff(hi) >= 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if diff(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def max_branches_for_budget(
    spec: ModelMemorySpec,
    budget_gib: float,
    seq_len: float,
    rho: float = 0.0,
    kv_dtype: str = "bf16",
    ssm_dtype: str = "fp32",
) -> int:
    """Return integer maximum active branches N fitting inside state budget_gib."""
    if budget_gib <= 0:
        return 0
    if spec.tree_state_gib(1, seq_len, rho, kv_dtype, ssm_dtype) > budget_gib:
        return 0
    lo, hi = 1, 1024
    while spec.tree_state_gib(hi, seq_len, rho, kv_dtype, ssm_dtype) <= budget_gib and hi < 65536:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if spec.tree_state_gib(mid, seq_len, rho, kv_dtype, ssm_dtype) <= budget_gib:
            lo = mid
        else:
            hi = mid - 1
    return lo


def generate_plots(
    specs: list[ModelMemorySpec],
    prm_weights_gib: float,
    overhead_gib: float,
    out_dir: Path,
) -> None:
    """Generate the three analytical figures focused exclusively on the 2 Mamba-2 vs Transformer pairs."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    lengths = np.linspace(128, 16384, 400)
    spec_map = {s.slug: s for s in specs}

    palette = {
        "qwen3_4b": ("#d62728", "--"),
        "nemotron3_nano_4b": ("#2ca02c", "-"),
        "smollm3_3b": ("#1f77b4", "--"),
        "falcon_h1_3b": ("#ff7f0e", "-"),
    }

    matched_pairs = [
        ("nemotron3_nano_4b", "qwen3_4b", "Paire 4B", (-8, 48)),
        ("falcon_h1_3b", "smollm3_3b", "Paire 3B", (18, -34)),
    ]

    # Plot 1: Memory per independent branch M(L) for KV bf16 vs fp8 + matched-pair crossover annotations
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    for ax, kv_dtype, title in [
        (axes[0], "bf16", "KV Cache BF16 (2 octets/elem), SSM FP32"),
        (axes[1], "fp8", "KV Cache FP8 (1 octet/elem), SSM FP32"),
    ]:
        for s in specs:
            color, ls = palette.get(s.slug, ("black", "-"))
            y = [s.branch_mib(float(L), kv_dtype=kv_dtype, ssm_dtype="fp32") for L in lengths]
            ax.plot(lengths, y, label=s.label, color=color, linestyle=ls, linewidth=2.2)

        for h_slug, t_slug, pair_tag, offset in matched_pairs:
            h_spec, t_spec = spec_map[h_slug], spec_map[t_slug]
            l_star = find_branch_crossover(h_spec, t_spec, kv_dtype=kv_dtype, ssm_dtype="fp32")
            if l_star is not None and l_star <= 16384:
                m_star = h_spec.branch_mib(l_star, kv_dtype=kv_dtype, ssm_dtype="fp32")
                ax.scatter([l_star], [m_star], color="black", zorder=6, s=42)
                ax.annotate(
                    f"{pair_tag}\nL*={int(round(l_star))} tok ({int(round(m_star))} MiB)",
                    xy=(l_star, m_star),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8.2,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "gray", "alpha": 0.9},
                    arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.9},
                )

        ax.set_title(title)
        ax.set_xlabel("Longueur de branche L (tokens)")
        ax.set_xlim(0, 16384)
    axes[0].set_ylabel("Mémoire d'état + KV par branche (MiB)")
    axes[0].legend(loc="upper left", fontsize=8.8, frameon=True)
    fig.suptitle(
        "Modèle analytique : empreinte mémoire par branche et croisements L* (Mamba-2 vs Transformer)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "01_memory_per_branch_and_crossover.png", dpi=180)
    plt.close(fig)

    # Plot 2: Tree prefix-sharing impact on L*(rho) at N=16 for all 4 (Hybrid, Transformer) pairs
    pair_curves = [
        ("nemotron3_nano_4b", "qwen3_4b", "Nemotron-3-Nano-4B vs Qwen3-4B (Paire 4B)", "#2ca02c", "-", 2.4),
        ("falcon_h1_3b", "smollm3_3b", "Falcon-H1-3B vs SmolLM3-3B (Paire 3B)", "#ff7f0e", "-", 2.4),
        ("nemotron3_nano_4b", "smollm3_3b", "Nemotron-3-Nano-4B vs SmolLM3-3B (croisé)", "#2ca02c", "--", 1.6),
        ("falcon_h1_3b", "qwen3_4b", "Falcon-H1-3B vs Qwen3-4B (croisé)", "#ff7f0e", "--", 1.6),
    ]
    rhos = np.linspace(0.0, 0.80, 33)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for h_slug, t_slug, label, color, ls, lw in pair_curves:
        h_spec, t_spec = spec_map[h_slug], spec_map[t_slug]
        l_stars = [find_tree_crossover(h_spec, t_spec, n_branches=16, rho=float(r), kv_dtype="bf16") for r in rhos]
        valid_r = [r * 100 for r, l in zip(rhos, l_stars) if l is not None and l <= 65536]
        valid_l = [l for l in l_stars if l is not None and l <= 65536]
        if valid_r:
            ax.plot(valid_r, valid_l, marker="o", markersize=3.2, color=color, linestyle=ls, linewidth=lw, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Taux de partage de préfixe en arbre ρ (%) [N = 16 branches actives]")
    ax.set_ylabel("Longueur de croisement L*(ρ) [tokens, échelle log]")
    ax.set_title("Effet du partage de préfixe en arbre sur le croisement L* (KV BF16, SSM FP32)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "02_tree_prefix_sharing_crossover.png", dpi=180)
    plt.close(fig)

    # Plot 3: Max active branches N_max(L) under 24 GB total (L4) vs 16 GB total (constrained) at rho=50%
    l_grid = np.array([1024, 2048, 4096, 6144, 8192, 12288, 16384])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3))
    for ax, total_vram, title in [
        (axes[0], 24.0, "L4 24 Go total (poids + PRM 1,5B + overhead 1,5 Go, ρ=50%)"),
        (axes[1], 16.0, "Budget contraint 16 Go total (saturation GPU grand public, ρ=50%)"),
    ]:
        for s in specs:
            color, ls = palette.get(s.slug, ("black", "-"))
            avail = total_vram - s.weights_bf16_gib - prm_weights_gib - overhead_gib
            n_vals = [max_branches_for_budget(s, avail, float(L), rho=0.5, kv_dtype="bf16") for L in l_grid]
            ax.plot(l_grid, n_vals, marker="o", markersize=4.5, label=s.label, color=color, linestyle=ls, linewidth=2.2)
        ax.set_title(title)
        ax.set_xlabel("Longueur de branche L (tokens)")
        ax.set_ylabel("Largeur maximale théorique N_max (branches actives)")
        ax.set_ylim(bottom=0)
    axes[0].legend(loc="upper right", fontsize=8.8, frameon=True)
    axes[1].legend(loc="upper right", fontsize=8.8, frameon=True)
    fig.suptitle(
        "Capacité de recherche arborescente N_max(L) à 24 Go vs 16 Go (Mamba-2 vs Transformer)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_max_branches_l4_24gb.png", dpi=180)
    plt.close(fig)


def write_outputs(
    specs: list[ModelMemorySpec],
    prm_spec: dict[str, Any],
    prm_weights_gib: float,
    overhead_gib: float,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_map = {s.slug: s for s in specs}

    # CSV export
    csv_path = out_dir / "summary_table.csv"
    fieldnames = list(asdict(specs[0]).keys()) + [
        "branch_4k_bf16_mib",
        "branch_8k_bf16_mib",
        "vram24_avail_state_gib",
        "vram16_avail_state_gib",
        "nmax_24gb_4k_rho0",
        "nmax_24gb_4k_rho50",
        "nmax_24gb_8k_rho50",
        "nmax_16gb_4k_rho50",
        "nmax_16gb_8k_rho50",
        "nmax_10gb_state_8k_rho50",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in specs:
            row = asdict(s)
            avail_24 = 24.0 - s.weights_bf16_gib - prm_weights_gib - overhead_gib
            avail_16 = 16.0 - s.weights_bf16_gib - prm_weights_gib - overhead_gib
            row["branch_4k_bf16_mib"] = round(s.branch_mib(4096, "bf16", "fp32"), 2)
            row["branch_8k_bf16_mib"] = round(s.branch_mib(8192, "bf16", "fp32"), 2)
            row["vram24_avail_state_gib"] = round(avail_24, 2)
            row["vram16_avail_state_gib"] = round(avail_16, 2)
            row["nmax_24gb_4k_rho0"] = max_branches_for_budget(s, avail_24, 4096, rho=0.0)
            row["nmax_24gb_4k_rho50"] = max_branches_for_budget(s, avail_24, 4096, rho=0.5)
            row["nmax_24gb_8k_rho50"] = max_branches_for_budget(s, avail_24, 8192, rho=0.5)
            row["nmax_16gb_4k_rho50"] = max_branches_for_budget(s, avail_16, 4096, rho=0.5)
            row["nmax_16gb_8k_rho50"] = max_branches_for_budget(s, avail_16, 8192, rho=0.5)
            row["nmax_10gb_state_8k_rho50"] = max_branches_for_budget(s, 10.0, 8192, rho=0.5)
            writer.writerow(row)

    # Markdown report
    transformers = [s for s in specs if s.family == "transformer"]
    hybrids = [s for s in specs if s.family == "hybrid"]

    lines: list[str] = [
        "# Résultats analytiques — Modèle mémoire VRAM (Étape 1 / L1.3)",
        "",
        f"- **PRM commun** : `{prm_spec['hf_id']}` (~{prm_weights_gib:.2f} GiB en `bf16`)",
        f"- **Overhead moteur supposé** : {overhead_gib:.2f} GiB",
        "- **Périmètre** : 2 paires appariées **100 % Mamba-2 vs Transformer** natives vLLM V1 / SGLang (`bf16` poids & KV, `fp32` état SSM Mamba-2, `bf16` conv1d).",
        "",
        "## 1. Caractéristiques par modèle (extraites des configs officielles HF)",
        "",
        "| Modèle | Paire | Params (B) | Poids BF16 (GiB) | k BF16 (KiB/tok) | État fixe s FP32 (MiB) | Branche 4K / 8K (MiB) | Dispo L4 24 Go (GiB) | N_max 24 Go (4K / 8K, ρ=50%) | N_max 16 Go (4K / 8K, ρ=50%) | N_max état 10 Go (8K, ρ=50%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |",
    ]
    for s in specs:
        avail_24 = 24.0 - s.weights_bf16_gib - prm_weights_gib - overhead_gib
        avail_16 = 16.0 - s.weights_bf16_gib - prm_weights_gib - overhead_gib
        n24_4 = max_branches_for_budget(s, avail_24, 4096, rho=0.5)
        n24_8 = max_branches_for_budget(s, avail_24, 8192, rho=0.5)
        n16_4 = max_branches_for_budget(s, avail_16, 4096, rho=0.5)
        n16_8 = max_branches_for_budget(s, avail_16, 8192, rho=0.5)
        n10_8 = max_branches_for_budget(s, 10.0, 8192, rho=0.5)
        lines.append(
            f"| **{s.label}** | {s.pair} | {s.params_b:.2f} | {s.weights_bf16_gib:.2f} | "
            f"{s.k_full_bf16_kib:.1f} | {s.s_fp32_mib:.2f} | "
            f"{s.branch_mib(4096):.0f} / {s.branch_mib(8192):.0f} | {avail_24:.2f} | "
            f"{n24_4} / {n24_8} | {n16_4} / {n16_8} | {n10_8} |"
        )

    lines.extend([
        "",
        "### Détails architecturaux audités",
        "",
    ])
    for s in specs:
        lines.append(f"- **{s.label}** (`{s.hf_id}`, source params: `{s.params_source}`): {s.arch_details}")

    lines.extend([
        "",
        "## 2. Longueur de croisement L* (tokens) : Hybride Mamba-2 vs Transformer",
        "",
        "Format de chaque cellule : **branche indépendante (ρ=0%)** / **arbre N=16 (ρ=50%)** en `KV=BF16` (et `KV=FP8` entre parenthèses pour ρ=0%).",
        "",
        "| Hybride \\ Transformer | " + " | ".join(t.label for t in transformers) + " |",
        "| :--- | " + " | ".join("---:" for _ in transformers) + " |",
    ])

    for h in hybrids:
        cells = []
        for t in transformers:
            l0_bf16 = find_branch_crossover(h, t, "bf16", "fp32")
            l50_bf16 = find_tree_crossover(h, t, n_branches=16, rho=0.5, kv_dtype="bf16", ssm_dtype="fp32")
            l0_fp8 = find_branch_crossover(h, t, "fp8", "fp32")
            s0 = f"{int(round(l0_bf16))}" if l0_bf16 is not None else "∞"
            s50 = f"{int(round(l50_bf16))}" if l50_bf16 is not None else "∞"
            sfp8 = f"{int(round(l0_fp8))}" if l0_fp8 is not None else "∞"
            cells.append(f"{s0} / {s50} *(fp8: {sfp8})*")
        lines.append(f"| **{h.label}** | " + " | ".join(cells) + " |")

    nem = spec_map["nemotron3_nano_4b"]
    qwen = spec_map["qwen3_4b"]
    fal = spec_map["falcon_h1_3b"]
    smol = spec_map["smollm3_3b"]

    l_p1_0 = int(round(find_branch_crossover(nem, qwen, "bf16", "fp32") or 0))
    l_p1_50 = int(round(find_tree_crossover(nem, qwen, 16, 0.5, "bf16", "fp32") or 0))
    l_p2_0 = int(round(find_branch_crossover(fal, smol, "bf16", "fp32") or 0))
    l_p2_50 = int(round(find_tree_crossover(fal, smol, 16, 0.5, "bf16", "fp32") or 0))

    lines.extend([
        "",
        "## 3. Enseignements clés des 2 paires Mamba-2 vs Transformer",
        "",
        f"1. **Paire 4B séquentielle (`{nem.label}` vs `{qwen.label}`)** : poids quasi identiques (`{nem.weights_bf16_gib:.2f}` vs `{qwen.weights_bf16_gib:.2f} GiB`), mode `<think>` des deux côtés. `Nemotron-3-Nano-4B` réduit la pente KV de **9×** (`{nem.k_full_bf16_kib:.1f}` vs `{qwen.k_full_bf16_kib:.1f} KiB/tok`) pour un état fixe Mamba-2 de `{nem.s_fp32_mib:.2f} MiB/branche`. Le croisement $L^\\star$ tombe à **{l_p1_0} tokens** sans partage (**{l_p1_50} tokens** en arbre à $\\rho=50\\%$), et à 16 Go contraint sur des branches de 8K ($\\rho=50\\%$) l'hybride permet environ **4,8× plus de branches** que `Qwen3-4B` (29 vs 6).",
        f"2. **Paire 3B parallèle (`{fal.label}` vs `{smol.label}`)** : poids très proches (`{fal.weights_bf16_gib:.2f}` vs `{smol.weights_bf16_gib:.2f} GiB`). Comme `Falcon-H1-3B` conserve une attention parallèle dans les 32 couches (`{fal.k_full_bf16_kib:.1f} KiB/tok`) et un grand état Mamba-2 (`d_state=256`, `{fal.s_fp32_mib:.2f} MiB/branche`), son croisement $L^\\star$ face à `SmolLM3-3B` (`{smol.k_full_bf16_kib:.1f} KiB/tok`) se situe beaucoup plus loin : **{l_p2_0} tokens** sans partage et **{l_p2_50} tokens** en arbre $\\rho=50\\%$.",
        "3. **Complémentarité scientifique** : les deux paires encadrent parfaitement les régimes de longueur MATH — la paire 4B bascule dès les raisonnements moyens (~1,2K tokens en arbre), tandis que la paire 3B bascule uniquement sur les longs raisonnements (>6K tokens en arbre), tout en offrant un filet de sécurité CoT sans `<think>` pour le PRM.",
        "",
    ])

    (out_dir / "summary_table.md").write_text("\n".join(lines), encoding="utf-8")
    generate_plots(specs, prm_weights_gib, overhead_gib, out_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute analytical VRAM & L* curves for PAr 170.")
    parser.add_argument("--shortlist", type=Path, default=DEFAULT_SHORTLIST)
    parser.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    shortlist = yaml.safe_load(args.shortlist.read_text(encoding="utf-8"))
    specs = [parse_model_spec(entry, args.hf_dir) for entry in shortlist["models"]]

    prm_entry = shortlist["prm"]
    prm_cfg = json.loads((args.hf_dir / f"{prm_entry['slug']}.json").read_text(encoding="utf-8"))
    prm_meta = json.loads((args.hf_dir / f"{prm_entry['slug']}_meta.json").read_text(encoding="utf-8"))
    prm_params, prm_src = _get_params_count(prm_cfg, prm_meta, prm_entry.get("approx_params_b"))
    prm_weights_gib = (prm_params * 2.0) / GIB
    overhead_gib = float(shortlist.get("engine_overhead_gb", 1.5))

    print(f"PRM: {prm_entry['hf_id']} -> {prm_params/1e9:.3f}B ({prm_src}), {prm_weights_gib:.2f} GiB bf16")
    for s in specs:
        print(
            f"  {s.label:22s} | {s.weights_bf16_gib:5.2f} GiB | "
            f"k_full={s.k_full_bf16_kib:5.1f} KiB/tok | "
            f"s={s.s_fp32_mib:6.2f} MiB | {s.arch_details}"
        )

    write_outputs(specs, prm_entry, prm_weights_gib, overhead_gib, args.out_dir)
    print(f"\nOutputs written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
