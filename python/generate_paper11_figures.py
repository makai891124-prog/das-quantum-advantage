#!/usr/bin/env python3
"""
Generates 4 Publication-Grade Vector PDF Figures for Paper XI (16-Compute-Unit Campaign):
  1. `p11_fig1_16cu_quantum_copruning_and_dasp.pdf`
  2. `p11_fig2_real_btec_algebraic_pruning_98pct.pdf`
  3. `p11_fig3_baremetal_x86_vex_machinecode_25tgeps.pdf`
  4. `p11_fig4_colab_l4_cross_os_and_live_instance.pdf`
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


def make_fig1(loc_ibm: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    # Panel A: Equal-Budget 50% Structural Pruning Zero-Shot & Recovered WikiText-103 Test PPL (CU-06, CU-07, CU-13)
    cu02 = loc_ibm["cu02_weight_redundancy_audit"]
    cu07 = loc_ibm["cu07_equal_budget_zeroshot_comparison"]
    cu13 = loc_ibm["cu13_equivalence_recovery_and_dasp_compression"]

    labels = [
        "Random 50%\nPruned\n(Zero-Shot)",
        "Naive L1 Mag.\n50% Pruned\n(Zero-Shot)",
        "156Q ibm_marrakesh\nCo-Pruned\n(Zero-Shot)",
        "156Q Co-Pruned\n+ .dasp Recovery\n(5.45 MiB Disk)",
        "Unpruned FP32\nBaseline .pt\n(51.93 MiB Disk)",
    ]
    ppls = [
        cu07["zeroshot_wt103_ppl_random_50pct"],
        cu07["zeroshot_wt103_ppl_naive_l1_magnitude_50pct"],
        cu07["zeroshot_wt103_ppl_156q_quantum_copruned_50pct"],
        cu13["reloaded_from_dasp_disk_test_ppl"],
        cu02["baseline_wt103_test_ppl"],
    ]
    cols = [CRIMSON, AMBER, TEAL, EMERALD, NAVY]
    x = np.arange(len(labels))
    bars = ax1.bar(x, ppls, width=0.55, color=cols, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9, fontweight="bold")
    ax1.set_ylabel("Held-Out WikiText-103 Test Perplexity (Lower = Better)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 156Q ibm_marrakesh Co-Pruning (+193.7 sigma) & .dasp Equivalence Recovery", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(395, max(ppls) * 1.07)
    ax1.grid(axis="y", alpha=0.6)
    for bar, v in zip(bars, ppls):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.2,
            f"{v:.2f}",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY,
        )

    # Panel B: Multi-Checkpoint & 156Q Simulation Twin Compression Ratios (CU-08 & CU-13)
    add_cks = cu13["additional_compressed_local_checkpoints"]
    cu08 = loc_ibm["cu08_pruned_simulation_twin"]
    c_names = [
        "das_tensegrity\n_wt103.pt\n(51.93 -> 5.45 MiB)",
        "vital_symplectic\n_backbone.pt\n(48.87 -> 5.07 MiB)",
        "hyperworld_fast\n_architect.safetensors\n(5.27 -> 0.185 MiB)",
        "156Q Sim Twin\nBundle .dastwin\n(29.3 -> 5.67 KiB)",
    ]
    ratios = [
        cu13["file_size_compression_ratio_x"],
        add_cks[0]["compression_ratio_x"],
        add_cks[1]["compression_ratio_x"],
        cu08["simulation_weight_compression_x"],
    ]
    c_cols = [NAVY, TEAL, EMERALD, AMBER]
    cx = np.arange(len(c_names))
    b2 = ax2.bar(cx, ratios, width=0.52, color=c_cols, alpha=0.92)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(c_names, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("On-Disk File Compression Ratio (x)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Local Weight Files (.dasp) & 156Q Simulation Twin (.dastwin) Compression", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(ratios) * 1.22)
    ax2.grid(axis="y", alpha=0.6)
    notes = ["9.53x file\n(12.44x vs FP32)", "9.64x file\n(packed 2b)", "28.49x file\n(rank-pruned)", "5.17x bundle\n(0.0 comm. err)"]
    for bar, r, nt in zip(b2, ratios, notes):
        ax2.text(bar.get_x() + bar.get_width() / 2, r + 0.55, nt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p11_fig1_16cu_quantum_copruning_and_dasp.pdf")
    plt.close(fig)


def make_fig2(loc_ibm: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    circs = loc_ibm["cu09_to_cu12_btec_pruning_and_baremetal_jit"]["cu10_cu11_cu12_baremetal_jit_report"]["circuits"]
    names = [
        "STE 4b Adder\nParity Mux16",
        "Order-4 Parity\n16b (.btec)",
        "Mux-4 Router\n16b (.btec)",
        "Full-Adder Carry2\n16b (.btec)",
    ]
    orig_g = [c["orig_gates"] for c in circs]
    prun_g = [c["pruned_gates"] for c in circs]
    red_pct = [c["gate_pruning_reduction_pct"] for c in circs]

    x = np.arange(len(names))
    w = 0.36
    b_o = ax1.bar(x - w / 2, orig_g, width=w, color=SLATE, alpha=0.88, label="Raw Unpruned .btec Gates")
    b_p = ax1.bar(x + w / 2, prun_g, width=w, color=EMERALD, alpha=0.95, label="Algebraically Pruned DAG Gates")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.2, fontweight="bold")
    ax1.set_ylabel("Boolean LUT8 Gate Count", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("(a) Real On-Disk .btec Circuit Algebraic Equivalence Pruning (Up to -98.56%)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, max(orig_g) * 1.24)
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.2)

    for bo, bp, og, pg, rp in zip(b_o, b_p, orig_g, prun_g, red_pct):
        ax1.text(bo.get_x() + bo.get_width() / 2, og + 5, f"{og}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=SLATE)
        ax1.text(bp.get_x() + bp.get_width() / 2, pg + 5, f"{pg}\n(-{rp:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=EMERALD)

    # Panel B: Stacked Breakdown of Eliminated Redundant Gates (Folded/Aliased vs CSE vs Dead)
    folded = np.array([c["folded_or_aliased_gates"] for c in circs])
    cse = np.array([c["cse_merged_gates"] for c in circs])
    dead = np.array([c["dead_gates_eliminated"] for c in circs])

    ax2.bar(x, folded, width=0.52, color=TEAL, alpha=0.92, label="Constant/Idempotent Folded & Aliased")
    ax2.bar(x, cse, width=0.52, bottom=folded, color=AMBER, alpha=0.92, label="Polarity-Aware Structural CSE Merged")
    ax2.bar(x, dead, width=0.52, bottom=folded + cse, color=CRIMSON, alpha=0.90, label="Backward Reachability Dead-Gate Pruned")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Eliminated Redundant Gates (65,536/65,536 Bit-Exact)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Decomposition of Eliminated Gates & Exhaustive 2^16 Truth-Table Proof", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(folded + cse + dead) * 1.25)
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.0)

    for xi, tot, mc_b in zip(x, folded + cse + dead, [c["raw_machine_code_bytes"] for c in circs]):
        ax2.text(xi, tot + 5, f"-{int(tot)} gates\n({mc_b} B VEX)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p11_fig2_real_btec_algebraic_pruning_98pct.pdf")
    plt.close(fig)


def make_fig3(loc_ibm: dict, ledger: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    circs = loc_ibm["cu09_to_cu12_btec_pruning_and_baremetal_jit"]["cu10_cu11_cu12_baremetal_jit_report"]["circuits"]
    names = ["STE 4b Adder\nMux16", "Order-4 Parity\n16b (.btec)", "Mux-4 Router\n16b (.btec)", "Full-Adder Carry2\n16b (.btec)"]
    sp_scalar = [c["speedup_vs_unpruned_scalar_x"] for c in circs]
    sp_interp = [c["speedup_vs_bitsliced_interpreter_x"] for c in circs]
    tgeps = [c["effective_trillion_gate_evals_per_s"] for c in circs]

    x = np.arange(len(names))
    b1 = ax1.bar(x, sp_scalar, width=0.52, color=[NAVY, TEAL, AMBER, EMERALD], alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Speedup vs Unpruned Scalar Execution (x)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 24-Thread x 256-Lane (6,144-Way) Bare-Metal VEX/AVX2 Machine-Code Speedup", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, max(sp_scalar) * 1.24)
    ax1.grid(axis="y", alpha=0.6)
    for bar, sps, spi in zip(b1, sp_scalar, sp_interp):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            sps + 900,
            f"{sps:,.0f}x\n({spi:.0f}x vs AVX2 loop)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY,
        )

    # Panel B: Effective Trillion Gate Evaluations / Second (TGEPS) across 4,194,304 Trajectories
    peak_live = ledger["cu15_live_local_instance"]["baremetal_jit_peak_tgeps"]
    t_names = names + ["CU-15 Live\nCo-Controller\nPeak Burst"]
    t_vals = tgeps + [peak_live]
    tx = np.arange(len(t_names))
    b2 = ax2.bar(tx, t_vals, width=0.52, color=[NAVY, TEAL, AMBER, EMERALD, CRIMSON], alpha=0.92)
    ax2.set_xticks(tx)
    ax2.set_xticklabels(t_names, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Effective Trillion Gate Evals / s (TGEPS)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Zero-Interpreter Raw VEX Machine Code (`c4 41 05 76 ff...`) Throughput", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(t_vals) * 1.22)
    ax2.grid(axis="y", alpha=0.6)
    for bar, tv in zip(b2, t_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, tv + 0.55, f"{tv:.2f}\nTGEPS", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p11_fig3_baremetal_x86_vex_machinecode_25tgeps.pdf")
    plt.close(fig)


def make_fig4(loc_ibm: dict, colab_rep: dict, ledger: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)

    # Panel A: 3-Budget Live 156Q `ibm_marrakesh` Quantum Co-Pruning Energy Cooling & Sigma Significance
    cu06 = loc_ibm["cu06_ibm_156q_hardware_copruning"]
    budgets = cu06["budgets"]
    b_labels = ["Light 25%\nPrune Budget", "Balanced 50%\nPrune Budget", "Aggressive 62.5%\nPrune Budget"]
    q_mean = [-b["qpu_mean_ising_energy"] for b in budgets]
    q_best = [-b["qpu_best_ising_energy"] for b in budgets]
    sigs = [b["quantum_cooling_sigma"] for b in budgets]

    x = np.arange(len(b_labels))
    w = 0.35
    b_m = ax1.bar(x - w / 2, q_mean, width=w, color=TEAL, alpha=0.92, label="156Q QPU Mean Cooling (-<E_Ising>)")
    b_b = ax1.bar(x + w / 2, q_best, width=w, color=EMERALD, alpha=0.95, label="156Q QPU Best Sampled Mask (-E_min)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("Ising Co-Pruning Energy Gain (-E > 0)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title(f"(a) Live 156Q {cu06['chip_name']} Co-Pruning ({cu06['job_id'][:10]}...)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, max(q_best) * 1.28)
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.0)

    for bm, bb, qm, qb, sg in zip(b_m, b_b, q_mean, q_best, sigs):
        ax1.text(bm.get_x() + bm.get_width() / 2, qm + 1.3, f"-{qm:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL)
        ax1.text(bb.get_x() + bb.get_width() / 2, qb + 1.3, f"-{qb:.1f}\n(+{sg:.1f}s)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=EMERALD)

    # Panel B: Cross-OS Hardware-Direct Verification (Colab L4 Linux vs Local Windows) & CU-15 Live Instance
    cu15 = ledger["cu15_live_local_instance"]
    ljit = colab_rep["linux_mmap_baremetal_x86_jit"]
    lptx = colab_rep["linux_libcuda_direct_ptx"]

    m_labels = [
        "Colab Linux\nmmap VEX JIT\n(1-Core TGEPS)",
        "Colab L4 GPU\nlibcuda PTX\n(TOPS x10)",
        "Local Win64\n24-Thread JIT\n(Peak TGEPS)",
        "CU-15 Live\n.dasp LM\n(kTok/s)",
        "CU-15 Cold\nBoot Speed\n(10s / boot_s)",
    ]
    m_vals = [
        ljit["effective_208gate_tgeps"],
        lptx["ptx_ternary_popc_tops"] * 10.0,
        cu15["baremetal_jit_peak_tgeps"],
        cu15["batched_throughput_tok_per_s"] / 1000.0,
        10.0 / (cu15["cold_boot_ms"] / 1000.0),
    ]
    m_tags = [
        f"{ljit['effective_208gate_tgeps']:.2f}\nTGEPS\n(65,536 ok)",
        f"{lptx['ptx_ternary_popc_tops']:.2f}\nTOPS\n(32,768 ok)",
        f"{cu15['baremetal_jit_peak_tgeps']:.2f}\nTGEPS\n(6,144 lanes)",
        f"{cu15['batched_throughput_tok_per_s']:,.0f}\ntok/s\n(5.45 MiB)",
        f"{cu15['cold_boot_ms']:.1f} ms\nboot\n({cu15['peak_gpu_vram_mib']:.0f} MiB)",
    ]
    mx = np.arange(len(m_labels))
    b2 = ax2.bar(mx, m_vals, width=0.52, color=[TEAL, AMBER, EMERALD, NAVY, SLATE], alpha=0.92)
    ax2.set_xticks(mx)
    ax2.set_xticklabels(m_labels, fontsize=7.9, fontweight="bold")
    ax2.set_ylabel("Normalized Throughput / Performance Index", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("(b) Cross-OS Windows/Linux Silicon Parity & CU-15 Live Pruned Instance", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(m_vals) * 1.30)
    ax2.grid(axis="y", alpha=0.6)
    for bar, mv, tg in zip(b2, m_vals, m_tags):
        ax2.text(bar.get_x() + bar.get_width() / 2, mv + 0.6, tg, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    fig.savefig(FIG_DIR / "p11_fig4_colab_l4_cross_os_and_live_instance.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    loc_ibm = json.loads((RESULTS_DIR / "local_and_ibm_16cu_pruning_results.json").read_text(encoding="utf-8"))
    colab_rep = json.loads((RESULTS_DIR / "colab_cloud_16cu_pruning_and_jit_verification.json").read_text(encoding="utf-8"))
    ledger = json.loads((RESULTS_DIR / "sixteen_compute_units_execution_ledger.json").read_text(encoding="utf-8"))

    make_fig1(loc_ibm)
    make_fig2(loc_ibm)
    make_fig3(loc_ibm, ledger)
    make_fig4(loc_ibm, colab_rep, ledger)
    print(f"[Paper XI Figures] Generated 4 vector PDFs in {FIG_DIR}")


if __name__ == "__main__":
    main()
