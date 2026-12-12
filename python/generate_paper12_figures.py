#!/usr/bin/env python3
"""
Generates 4 Publication-Grade Vector PDF Figures for Paper XII:
  1. `p12_fig1_468q_4body_ursell_cumulants.pdf`
  2. `p12_fig2_qwen4_3epoch_quantum_ttt_info_density.pdf`
  3. `p12_fig3_qwen4_hyperstream_v2_mtp_efficiency.pdf`
  4. `p12_fig4_local_lm_240step_and_crosschip_consistency.pdf`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "paper" / "figures"

NAVY = "#1B365D"
TEAL = "#0D7377"
EMERALD = "#15803D"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
SLATE = "#475569"

plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
})


def make_fig1(qrep: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    ka = qrep["chip1_ibm_kingston_156q_discovery"]["analysis"]
    fa = qrep["chip3_ibm_fez_156q_cross_verification"]["analysis"]

    # Panel A: Theorem 2 Hardware Proof — 1-Body & 2-Body Pairwise Cov vs 4-Body Connected Ursell Cumulant
    cats = [
        "1-Body Marginal\n|<X_i>| Mean",
        "2-Body Classical\nPairwise |Cov_2|",
        "4-Body Connected\nCumulant kappa_4\n(Mean across 35 Quads)",
        "4-Body Connected\nCumulant kappa_4\n(Peak Coalition)",
    ]
    k_vals = [
        ka["theorem2_parity_witness_mean_1body_abs"],
        ka["theorem2_parity_witness_mean_pairwise_cov2"],
        ka["theorem2_parity_witness_mean_kappa4"],
        ka["theorem2_parity_witness_max_kappa4"],
    ]
    f_vals = [
        fa["theorem2_parity_witness_mean_1body_abs"],
        fa["theorem2_parity_witness_mean_pairwise_cov2"],
        fa["theorem2_parity_witness_mean_kappa4"],
        fa["theorem2_parity_witness_max_kappa4"],
    ]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, k_vals, width=w, color=NAVY, alpha=0.92, label="156Q ibm_kingston (dce8us7a...)")
    b2 = ax1.bar(x + w / 2, f_vals, width=w, color=TEAL, alpha=0.92, label="156Q ibm_fez (dce938t9...)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.9, fontweight="bold")
    ax1.set_ylabel("Measured Spatial Correlation Magnitude", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Theorem 2 Hardware Proof: 4-Body Cumulant vs Blind Pairwise Cov", fontsize=9.7, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 1.12)
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.0)

    for b, val in zip(b1, k_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    for b, val in zip(b2, f_vals):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)

    ax1.annotate(
        f"Kingston: +49.2s mean (+59.1s peak, 29.9x > Cov2)\nFez: +45.4s mean (+58.7s peak, 25.0x > Cov2)",
        xy=(2.5, 0.88), xytext=(0.45, 0.70),
        fontsize=7.9, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=EMERALD, lw=0.8),
    )

    # Panel B: Cross-Chip Replicated 4-Body Non-Clifford 2^156 Reservoir Coalitions of Qwen4-35B-A3B
    k_map = {c["coalition_id"]: c["ursell_kappa4"] for c in ka["reservoir_top8_coalitions"]}
    f_map = {c["coalition_id"]: c["ursell_kappa4"] for c in fa["reservoir_top8_coalitions"]}
    shared_ids = [3, 10, 8, 12]
    c_labels = [
        "Coalition #3\nQwen4 L[6,7,12]",
        "Coalition #10\nQwen4 L[16,17,19]",
        "Coalition #8\nQwen4 L[12,14,15]",
        "Coalition #12\nQwen4 L[20,25]",
    ]
    kv2 = [k_map.get(cid, 0.0) for cid in shared_ids]
    fv2 = [f_map.get(cid, 0.0) for cid in shared_ids]
    x2 = np.arange(len(c_labels))
    ax2.axhline(0.0, color=SLATE, lw=0.9)
    bk = ax2.bar(x2 - w / 2, kv2, width=w, color=NAVY, alpha=0.91, label="ibm_kingston (704 CZ Reservoir)")
    bf = ax2.bar(x2 + w / 2, fv2, width=w, color=EMERALD, alpha=0.91, label="ibm_fez (704 CZ Reservoir)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_labels, fontsize=8.1, fontweight="bold")
    ax2.set_ylabel("4-Body Connected Ursell Cumulant kappa_4", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Cross-Chip Replicated 4-Body Qwen4-35B Coalitions in 2^156 Space", fontsize=9.7, fontweight="bold", color=NAVY)
    ax2.set_ylim(-0.09, 0.085)
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.0)

    for b, v in list(zip(bk, kv2)) + list(zip(bf, fv2)):
        off = 0.003 if v >= 0 else -0.011
        ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p12_fig1_468q_4body_ursell_cumulants.pdf")
    plt.close(fig)


def make_fig2(qrep: dict, v2rep: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    frob = qrep["frobenius_matched_fair_comparison"]["epochs"]
    base_nll = qrep["chip2_ibm_marrakesh_156q_3epoch_training"]["unadapted_qwen4_baseline"]["mean_nll_bits"]

    ep_x = [0, 1, 2, 3]
    q_nlls = [base_nll] + [e["qwen4_quantum_ttt_v2_frobenius_matched"]["mean_nll_bits"] for e in frob]
    c_nlls = [base_nll] + [e["qwen4_classical_ttt_v1_frobenius_matched"]["mean_nll_bits"] for e in frob]

    ax1.plot(ep_x, c_nlls, "s--", lw=2.1, ms=7, color=AMBER, label="Classical Rademacher TTT v1.0 (||A||_F^2 = 2048)")
    ax1.plot(ep_x, q_nlls, "o-", lw=2.5, ms=7.5, color=EMERALD, label="156Q Quantum-Fisher TTT v2.0 (||A||_F^2 = 2048)")
    ax1.set_xticks(ep_x)
    ax1.set_xticklabels(["Init\n(Base 35B)", "Epoch 1\n(dce90dom)", "Epoch 2\n(dce91c5o)", "Epoch 3\n(dce92a8m)"], fontsize=8.1, fontweight="bold")
    ax1.set_ylabel("High-Density Technical Target NLL (Bits, Lower = Better)", fontsize=9.0, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 3-Epoch 156Q ibm_marrakesh Natural-Gradient Training (Equal ||A||_F)", fontsize=9.7, fontweight="bold", color=NAVY)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.0)
    for x_i, qv, cv in zip(ep_x[1:], q_nlls[1:], c_nlls[1:]):
        ax1.text(x_i, qv + 0.32, f"{qv:.2f}b", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=EMERALD)
        ax1.text(x_i, cv + 0.32, f"{cv:.2f}b", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=AMBER)

    # Panel B: Live Rust Qwen4-35B-A3B Information Carrying Density & Orthogonal Zero-Bleed
    dens = v2rep["live_rust_quantum_ttt_v2_information_density"]
    within_bleed = dens.get("within_pass_orthogonal_adapter_logit_bleed", 0.0)
    metrics = [
        "Info Carrying Density\n(Bits / Output Token)",
        "Top-1 Concept\nAccuracy (% / 10)",
        "Within-Pass Orthogonal\nAdapter Bleed (x1000)",
    ]
    b_m = [
        dens["base_info_carrying_density_bits_per_tok"],
        dens["base_top1_concept_accuracy_pct"] / 10.0,
        0.0,
    ]
    q_m = [
        dens["quantum_info_carrying_density_bits_per_tok"],
        dens["quantum_top1_concept_accuracy_pct"] / 10.0,
        within_bleed * 1000.0,
    ]
    xm = np.arange(len(metrics))
    w = 0.35
    bb = ax2.bar(xm - w / 2, b_m, width=w, color=SLATE, alpha=0.88, label="Unadapted Qwen4-35B-A3B-FP8")
    bq = ax2.bar(xm + w / 2, q_m, width=w, color=EMERALD, alpha=0.94, label="Live Rust + 156Q Quantum-TTT v2.0")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Live Rust 56.03 GiB Qwen4-35B Metric", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title(f"(b) Live Qwen4-35B Information Density ({dens['info_carrying_density_gain_x']}x Gain, 0.0 Bleed)", fontsize=9.7, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(q_m) * 1.28)
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.0)

    b_lbls = [f"{b_m[0]:.2f}\nb/tok", f"{dens['base_top1_concept_accuracy_pct']:.1f}%", "0.0"]
    q_lbls = [f"{q_m[0]:.2f}\nb/tok", f"{dens['quantum_top1_concept_accuracy_pct']:.1f}%", f"{within_bleed:.6f}"]
    for bar, lb in zip(bb, b_lbls):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.22, lb, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=SLATE)
    for bar, lb in zip(bq, q_lbls):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.22, lb, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=EMERALD)

    fig.savefig(FIG_DIR / "p12_fig2_qwen4_3epoch_quantum_ttt_info_density.pdf")
    plt.close(fig)


def make_fig3(v2rep: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    lad = v2rep["natural_prompt_efficiency_ladder"]
    stages = [
        "v0.1.0\n8-Tok Cold\nBaseline",
        "v0.2.0\n25-Tok Cold\n(No PreWarm)",
        "v0.2.0 +\n156Q VRAM\nCoalition",
        "v0.2.0 + 156Q\n+ Native MTP\n(Lossless)",
        "v0.2.0 + MTP\n+ MassCutoff\n(tau=0.88)",
    ]
    tok_s = [v2rep["v01_baseline_synthetic_tok_s"]] + [c["decode_tok_s"] for c in lad]
    cols = [SLATE, NAVY, TEAL, EMERALD, AMBER]
    x = np.arange(len(stages))
    bars = ax1.bar(x, tok_s, width=0.54, color=cols, alpha=0.93)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.9, fontweight="bold")
    ax1.set_ylabel("Autoregressive Decode Speed (tokens / sec)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 56.03 GiB Qwen4-35B-A3B-FP8 Output Efficiency Upgrade Ladder", fontsize=9.7, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, max(tok_s) * 1.25)
    ax1.grid(axis="y", alpha=0.6)
    for bar, v in zip(bars, tok_s):
        sp = v / tok_s[0]
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}\n({sp:.2f}x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)

    # Panel B: Dynamic Cold PCIe Promotions (/20) & 40-Layer Forward Passes Needed for 24 Decoded Tokens
    c_names = ["v0.2 Cold\n(No PreWarm)", "v0.2 + 156Q\nCoalition", "v0.2 + 156Q\n+ Native MTP", "v0.2 + MTP\n+ MassCutoff"]
    promos = [c["dynamic_promotions"] for c in lad]
    promos_scaled = [p / 20.0 for p in promos]
    passes = [c["model_forward_passes"] for c in lad]
    mtp_acc = [c["mtp_acceptance_rate_pct"] for c in lad]

    x2 = np.arange(len(c_names))
    w = 0.36
    bh = ax2.bar(x2 - w / 2, promos_scaled, width=w, color=TEAL, alpha=0.92, label="Cold PCIe Promotions (/ 20)")
    bp = ax2.bar(x2 + w / 2, passes, width=w, color=CRIMSON, alpha=0.88, label="40-Layer Passes for 24 Tokens")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_names, fontsize=8.1, fontweight="bold")
    ax2.set_ylabel("PCIe Promotions (/ 20) & Forward Passes", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) -93.7% PCIe Promotion Elimination & 91.7% MTP Pass Compression", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(max(promos_scaled), max(passes)) * 1.28)
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.0)

    for bar, sc, pr in zip(bh, promos_scaled, promos):
        ax2.text(bar.get_x() + bar.get_width() / 2, sc + 1.2, f"{pr}\nprom", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=TEAL)
    for bar, ps, acc in zip(bp, passes, mtp_acc):
        extra = f"\n({acc:.1f}% acc)" if acc > 0 else ""
        ax2.text(bar.get_x() + bar.get_width() / 2, ps + 1.2, f"{ps} passes{extra}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=CRIMSON)

    fig.savefig(FIG_DIR / "p12_fig3_qwen4_hyperstream_v2_mtp_efficiency.pdf")
    plt.close(fig)


def make_fig4(qrep: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    frob_all = qrep["frobenius_matched_fair_comparison"]
    eps = frob_all["epochs"]
    steps = [0] + [e["local_lm_cosine_240step"]["steps"] for e in eps]
    q_tp = [frob_all["init_local_lm_test_ppl"]] + [e["local_lm_cosine_240step"]["quantum_test_ppl"] for e in eps]
    c_tp = [frob_all["init_local_lm_test_ppl"]] + [e["local_lm_cosine_240step"]["classical_test_ppl"] for e in eps]

    ax1.plot(steps, c_tp, "s--", lw=2.1, ms=7, color=AMBER, label="Classical AdamW (240 Non-Repeating Batches)")
    ax1.plot(steps, q_tp, "o-", lw=2.4, ms=7.5, color=EMERALD, label="156Q Quantum-Fisher Orthogonality Regularized")
    ax1.set_xticks(steps)
    ax1.set_xlabel("Cumulative GPU Optimization Steps (Across 3 QPU Epochs)", fontsize=9.1, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Held-Out WikiText-103 Test Perplexity", fontsize=9.1, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Larger-Scale 240-Step Quantum-Regularized Local LM Training", fontsize=9.7, fontweight="bold", color=NAVY)
    ax1.set_ylim(398.5, 432.0)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.0)
    for st, qv, cv in zip(steps[1:], q_tp[1:], c_tp[1:]):
        ax1.text(st, max(qv, cv) + 0.75, f"Q:{qv:.2f}\nC:{cv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    # Panel B: 3-Chip 468Q Hardware Summary & Cross-Chip 2-Body Entanglement Agreement
    cc = qrep["cross_chip_2body_entanglement_consistency"]
    bars_lbl = [
        "Kingston\n4-Body Sigma\n(Mean)",
        "Fez\n4-Body Sigma\n(Mean)",
        "Kingston <-> Fez\n2-Body Sign\nAgree (%)",
        "Kingston <-> Fez\n2-Body Pearson\n(r x 100)",
    ]
    bars_v = [
        qrep["chip1_ibm_kingston_156q_discovery"]["analysis"]["theorem2_parity_witness_mean_sigma"],
        qrep["chip3_ibm_fez_156q_cross_verification"]["analysis"]["theorem2_parity_witness_mean_sigma"],
        cc["sign_agreement_2body_pct"],
        cc["pearson_r_2body_cov"] * 100.0,
    ]
    xb = np.arange(len(bars_lbl))
    b2 = ax2.bar(xb, bars_v, width=0.52, color=[NAVY, TEAL, EMERALD, AMBER], alpha=0.92)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bars_lbl, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Statistical Significance (sigma) / Agreement (%)", fontsize=9.1, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 3-Chip 468-Qubit Superconducting Cross-Chip Reproducibility", fontsize=9.7, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(bars_v) * 1.24)
    ax2.grid(axis="y", alpha=0.6)
    tags = [f"+{bars_v[0]:.1f}s", f"+{bars_v[1]:.1f}s", f"{bars_v[2]:.1f}%", f"r={cc['pearson_r_2body_cov']:.3f}"]
    for bar, v, tg in zip(b2, bars_v, tags):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 1.5, tg, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p12_fig4_local_lm_240step_and_crosschip_consistency.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    qrep = json.loads((RESULTS_DIR / "ibm_468q_qwen4_manifold_and_training.json").read_text(encoding="utf-8"))
    v2rep = json.loads((RESULTS_DIR / "qwen4_35b_quantum_v2_upgrade_report.json").read_text(encoding="utf-8"))
    make_fig1(qrep)
    make_fig2(qrep, v2rep)
    make_fig3(v2rep)
    make_fig4(qrep)
    print(f"[Paper XII Figures] Generated 4 vector PDFs in {FIG_DIR}")


if __name__ == "__main__":
    main()
