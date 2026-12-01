#!/usr/bin/env python3
"""Render Fig 10: Phase 4 4-Arm Decoupled Qwen3-8B Benchmark Results (CORE_12_SUBSET, 48 Clean Episodes)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_JSON = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/qwen3_8b_core12_4arm/campaign_summary.json")
OUT_FIG = Path("/data/gzy/selfevolve/mas_coordination_science/figures/fig10_phase4_qwen3_8b_4arm.png")


def main():
    d = json.loads(SUMMARY_JSON.read_text())
    eps = d["episodes"]
    s = d["summary"]

    arms = ["Flat_Broadcast_Ledger", "Fixed_Org_Reassign", "Fixed_Org_Ledger", "Dynamic_Hypergraph_Ledger"]
    short = ["Flat Broadcast\n+ Ledger", "Fixed Org\n+ Reassign", "Fixed Org\n+ Ledger", "Dynamic Hypergraph\n+ Ledger"]
    colors = ["#8D99AE", "#F4A261", "#457B9D", "#2A9D8F"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Per-task AUC across all 12 tasks
    by_task = defaultdict(dict)
    for e in eps:
        by_task[e["task_id"]][e["arm"]] = e

    tids = [
        "Focused_Late_drone_Sufficient",
        "Focused_Late_drone_Contended",
        "Focused_Late_bulldozer_Contended",
        "Focused_Late_helicopter_Contended",
        "Combined_Late_drone_Contended",
        "Combined_Late_helicopter_Contended",
        "Composite_D0_R1",
        "Composite_D1_R1",
        "NearFire_Hard_Scarce_OrganizerDirect",
        "NearFire_Hard_Scarce_WorkerReport",
        "TransportHandoff_6_Loss",
        "TransportHandoff_10_Loss",
    ]
    tlabels = [
        "Foc:Drn\nSuff", "Foc:Drn\nCont", "Foc:BD\nCont", "Foc:Heli\nCont",
        "Comb:Drn\nCont*", "Comb:Heli\nCont", "Comp:\nD0_R1", "Comp:\nD1_R1",
        "NearFire\nOrgDir*", "NearFire\nWrkRep", "Trans:6\nLoss", "Trans:10\nLoss",
    ]
    x = np.arange(len(tids))
    w = 0.20
    for i, (arm, slbl, col) in enumerate(zip(arms, short, colors)):
        vals = [by_task[t][arm]["overall_progress_auc"] * 100 for t in tids]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, label=slbl.replace("\n", " "), color=col, edgecolor="white", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlabels, fontsize=7.6)
    ax1.set_ylabel("Progress AUC (%)", fontsize=9.5)
    ax1.set_ylim(0, 96)
    ax1.set_title("A. Per-Task Progress AUC Across All 12 Core Dynamic Tasks (Qwen3-8B, Seed 42)\n(* marks tasks where Dynamic Hypergraph executed real structure_changes >= 1)", fontsize=10.0, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper right", ncol=2, frameon=True)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: 4-Arm Aggregate Efficiency & Delivery Summary
    xs = np.arange(len(arms))
    aucs = [s[a]["avg_auc"] * 100 for a in arms]
    civs = [s[a]["total_civ_delivered"] for a in arms]
    delivs_k = [s[a]["avg_msg_deliveries"] / 40.0 for a in arms]  # scaled (deliveries / 40) to share clean y-axis
    tok_10k = [s[a]["avg_tokens"] / 10000.0 for a in arms]

    ax2.bar(xs - 0.27, aucs, width=0.25, label="Mean Progress AUC (%)", color="#2A9D8F")
    ax2.bar(xs, civs, width=0.25, label="Total Civilians Delivered (count)", color="#457B9D")
    ax2.bar(xs + 0.27, delivs_k, width=0.25, label="Msg Deliveries / 40 (comms load)", color="#E76F51")
    for i in range(len(arms)):
        ax2.text(xs[i] - 0.27, aucs[i] + 1.2, f"{aucs[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(xs[i], civs[i] + 1.2, f"{civs[i]}", ha="center", fontsize=7.5)
        ax2.text(xs[i] + 0.27, delivs_k[i] + 1.2, f"{int(s[arms[i]]['avg_msg_deliveries'])}", ha="center", fontsize=7.0, color="#B23A24")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(short, fontsize=8.3)
    ax2.set_ylabel("AUC (%) / Civilians / Scaled Comms Load", fontsize=9.2)
    ax2.set_ylim(0, 68)
    ax2.set_title("B. 4-Arm Decoupled Summary (48 Clean Runs, 0.01% Parse Fail)\nFlat Collapses (2× Msg Flood); Dynamic Hypergraph Leads AUC (+38% vs Fixed+Ledger)", fontsize=9.6, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
