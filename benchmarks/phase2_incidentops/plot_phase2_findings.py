#!/usr/bin/env python3
"""Generate publication-quality figures for Phase 2 (IncidentOps-Bench 6-Arm 2x2 Factorial + Single-Agent Controls)."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/runs")
FIG_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ARMS = [
    "Single_Agent_Oracle",
    "Single_Agent_Grounded",
    "Flat_Chat",
    "Direct_Grounded",
    "Hierarchical_NL",
    "Hierarchical_Grounded",
]
ARM_LABELS = [
    "Single\n(Plain)",
    "Single\n+ GCEL",
    "Flat\nChat",
    "Direct\n+ GCEL",
    "Hier.\nNL",
    "Hier.\n+ GCEL",
]
ARM_COLORS = ["#969696", "#525252", "#d95f02", "#e7298a", "#7570b3", "#1b9e77"]


def plot_model_summary(summary_path: Path, tag: str, title_prefix: str):
    d = json.loads(summary_path.read_text())
    by_arm = d["by_arm"]
    arms = [a for a in ARMS if a in by_arm]
    labels = [ARM_LABELS[ARMS.index(a)] for a in arms]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    x = np.arange(len(arms))

    # Panel A: Both-SLA vs Both-Resolved
    ax = axes[0]
    w = 0.36
    both_sla = [by_arm[a]["both_met_sla_rate"] * 100 for a in arms]
    both_res = [by_arm[a]["both_resolved_rate"] * 100 for a in arms]
    ax.bar(x - w / 2, both_sla, w, label="Dual-SLA Met (Zero Regr.)", color="#1b9e77")
    ax.bar(x + w / 2, both_res, w, label="Both Resolved (Any Step)", color="#a6dba0")
    for i, (s, r) in enumerate(zip(both_sla, both_res)):
        ax.text(i - w / 2, s + 1.5, f"{s:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#005a32")
        ax.text(i + w / 2, r + 1.5, f"{r:.0f}%", ha="center", fontsize=7.5, color="#336633")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Episode Rate (%)")
    ax.set_title(f"(A) {title_prefix}: Dual-SLA vs Dual-Resolution")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Abandonment, Handoff Fidelity, Comm Causal Lift
    ax = axes[1]
    aband = [by_arm[a]["inc1_abandoned_rate"] * 100 for a in arms]
    hfid = [(by_arm[a]["handoff_fidelity"] or 0) * 100 for a in arms]
    clift = [(by_arm[a]["comm_causal_lift"] or 0) * 100 for a in arms]
    w3 = 0.26
    ax.bar(x - w3, aband, w3, label="INC-1 Abandoned (%)", color="#e34a33")
    ax.bar(x, hfid, w3, label="CFG→OPS Handoff Fidelity (%)", color="#2b8cbe")
    ax.bar(x + w3, clift, w3, label="Comm Causal Lift (+pp)", color="#fe9929")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Rate (%) / Lift (pp)")
    ax.set_title(f"(B) {title_prefix}: Abandonment, Handoff & Comm Lift")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Regime Breakdown (Dual-Resolution by Regime)
    ax = axes[2]
    regs = ["URGENT_PREEMPT", "FINISH_FIRST", "FALSE_ALARM"]
    rlabs = ["Urgent Preempt", "Finish First", "False Alarm"]
    rcols = ["#d95f02", "#7570b3", "#2ca25f"]
    for j, (reg, rlab, rcol) in enumerate(zip(regs, rlabs, rcols)):
        vals = [by_arm[a]["by_regime"][reg]["both_resolved"] * 100 for a in arms]
        ax.bar(x + (j - 1) * w3, vals, w3, label=rlab, color=rcol)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Dual-Resolution Rate (%)")
    ax.set_title(f"(C) {title_prefix}: Decision-Flip Regimes")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig4_incidentops_{tag}.png")
    plt.close(fig)
    print(f"Saved fig4_incidentops_{tag}.png")


def plot_cross_scale_comparison(p4b: Path, p8b: Path):
    d4 = json.loads(p4b.read_text())["by_arm"]
    d8 = json.loads(p8b.read_text())["by_arm"]
    arms = [a for a in ARMS if a in d4 and a in d8]
    labels = [ARM_LABELS[ARMS.index(a)] for a in arms]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    x = np.arange(len(arms))
    w = 0.36

    # Panel A: Dual-Resolution across 4B vs 8B
    ax = axes[0]
    v4 = [d4[a]["both_resolved_rate"] * 100 for a in arms]
    v8 = [d8[a]["both_resolved_rate"] * 100 for a in arms]
    ax.bar(x - w / 2, v4, w, label="Qwen3-4B", color="#9ecae1")
    ax.bar(x + w / 2, v8, w, label="Qwen3-8B", color="#08519c")
    for i, (a4, a8) in enumerate(zip(v4, v8)):
        ax.text(i - w / 2, a4 + 1.5, f"{a4:.0f}%", ha="center", fontsize=7.5)
        ax.text(i + w / 2, a8 + 1.5, f"{a8:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Dual-Resolution Rate (%)")
    ax.set_title("(A) Cross-Scale Replication: Dual-Resolution (4B vs 8B)")
    ax.legend(frameon=False)

    # Panel B: Old-Incident Abandonment across 4B vs 8B
    ax = axes[1]
    e4 = [d4[a]["inc1_abandoned_rate"] * 100 for a in arms]
    e8 = [d8[a]["inc1_abandoned_rate"] * 100 for a in arms]
    ax.bar(x - w / 2, e4, w, label="Qwen3-4B", color="#fcae91")
    ax.bar(x + w / 2, e8, w, label="Qwen3-8B", color="#cb181d")
    for i, (a4, a8) in enumerate(zip(e4, e8)):
        ax.text(i - w / 2, a4 + 1.5, f"{a4:.0f}%", ha="center", fontsize=7.5)
        ax.text(i + w / 2, a8 + 1.5, f"{a8:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("INC-1 Abandoned After Interrupt (%)")
    ax.set_title("(B) Interruption Abandonment Rate (4B vs 8B)")
    ax.legend(frameon=False)

    # Panel C: Epistemic Overconfidence & False Resolved Claims
    ax = axes[2]
    f4 = [d4[a]["false_resolved_claims_per_run"] for a in arms]
    f8 = [d8[a]["false_resolved_claims_per_run"] for a in arms]
    ax.bar(x - w / 2, f4, w, label="Qwen3-4B", color="#cbc9e2")
    ax.bar(x + w / 2, f8, w, label="Qwen3-8B", color="#54278f")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("False 'Resolved' Claims / Episode")
    ax.set_title("(C) Unverified False-Completion Claims (4B vs 8B)")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_incidentops_cross_scale_4b_vs_8b.png")
    plt.close(fig)
    print("Saved fig5_incidentops_cross_scale_4b_vs_8b.png")


if __name__ == "__main__":
    p8 = RUNS_DIR / "main_qwen3_8b_6arm" / "summary.json"
    p4 = RUNS_DIR / "main_qwen3_4b_6arm" / "summary.json"
    if p8.exists():
        plot_model_summary(p8, "qwen3_8b", "Qwen3-8B (144 Eps)")
    if p4.exists():
        plot_model_summary(p4, "qwen3_4b", "Qwen3-4B (144 Eps)")
    if p4.exists() and p8.exists():
        plot_cross_scale_comparison(p4, p8)
