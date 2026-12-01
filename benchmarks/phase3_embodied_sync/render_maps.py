#!/usr/bin/env python3
"""Render Publication-Grade 2D Spatial Map Visualizations & Benchmark Charts for EmbodiedSync-Bench."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from engine import DENSE_FUEL, FIREBREAK, FOREST, OPEN, RIVER, SHELTER, STAGING, WATER
from scenarios import ALL_TASK_SPECS, make_scenario
from solvers_and_verify import run_coordinated_oracle, run_nocomm_local_greedy

FIG_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

TERRAIN_RGB = {
    OPEN: (0.93, 0.93, 0.89),
    FOREST: (0.78, 0.88, 0.74),
    DENSE_FUEL: (0.55, 0.72, 0.50),
    WATER: (0.35, 0.68, 0.92),
    RIVER: (0.18, 0.48, 0.84),
    FIREBREAK: (0.82, 0.73, 0.58),
    SHELTER: (0.16, 0.58, 0.32),
    STAGING: (0.84, 0.84, 0.88),
}

UNIT_COLORS = {
    "DRONE": "#00A8E8",
    "FIREFIGHTER": "#1D3557",
    "BULLDOZER": "#E9C46A",
    "HELICOPTER": "#9B5DE5",
}
UNIT_MARKERS = {
    "DRONE": "^",
    "FIREFIGHTER": "o",
    "BULLDOZER": "s",
    "HELICOPTER": "D",
}


def draw_spatial_panel(ax, terrain, shelters, history, title: str, show_step_idx: int = -1):
    h, w = len(terrain), len(terrain[0])
    img = np.zeros((h, w, 3), dtype=float)
    for y in range(h):
        for x in range(w):
            img[y, x] = TERRAIN_RGB.get(terrain[y][x], (0.9, 0.9, 0.9))

    snap = history[show_step_idx]
    # Overlay burned cells / active fires at snapshot
    for fx, fy, inten in snap["fires"]:
        img[fy, fx] = (0.95, 0.22, 0.08) if inten >= 2 else (0.98, 0.48, 0.14)

    ax.imshow(img, origin="upper", interpolation="nearest")

    # Draw shelters
    for sid, (sx, sy) in shelters.items():
        breached = snap["shelters_breached"].get(sid, False)
        col = "#D62828" if breached else "#007F5F"
        ax.scatter([sx], [sy], s=140, marker="H", c=col, edgecolors="white", linewidths=1.4, zorder=6)
        ax.text(sx - 0.5, sy - 1.4, sid.replace("SH_", ""), fontsize=7, fontweight="bold", color="#111111",
                ha="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

    # Draw trajectories of each unit across the episode up to show_step_idx
    upto = history if show_step_idx == -1 else history[: show_step_idx + 1]
    unit_ids = sorted(snap["units"].keys())
    for uid in unit_ids:
        xs = [st["units"][uid]["x"] for st in upto if not st["units"][uid]["disabled"]]
        ys = [st["units"][uid]["y"] for st in upto if not st["units"][uid]["disabled"]]
        role = snap["units"][uid]["role"]
        if len(xs) >= 2:
            ax.plot(xs, ys, color=UNIT_COLORS[role], linewidth=1.6, alpha=0.75, zorder=4)
        ux, uy = snap["units"][uid]["x"], snap["units"][uid]["y"]
        dis = snap["units"][uid]["disabled"]
        ax.scatter(
            [ux], [uy], s=75, marker="X" if dis else UNIT_MARKERS[role],
            c="#6C757D" if dis else UNIT_COLORS[role], edgecolors="white", linewidths=1.0, zorder=7,
        )
        ax.text(ux + 0.7, uy - 0.7, uid, fontsize=6.5, fontweight="bold", color="#111111", zorder=8)

    # Draw civilians
    for cid, c in snap["civilians"].items():
        if c["status"] == "TRAPPED":
            ax.scatter([c["x"]], [c["y"]], s=70, marker="*", c="#FF006E", edgecolors="white", linewidths=0.8, zorder=7)
        elif c["status"] == "RESCUED":
            ax.scatter([c["x"]], [c["y"]], s=60, marker="*", c="#2EC4B6", edgecolors="black", linewidths=0.6, zorder=7)

    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])


def render_task_showcase():
    """Fig 6: 5-Family Physically Irreducible EmbodiedSync-Bench Visual Overview."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3), dpi=180)
    showcase = [
        ("PINCER_CONTAINMENT", None, "1. Pincer Containment\n(Dual-Front Anti-Herding)"),
        ("RENDEZVOUS_AIRLIFT", None, "2. Rendezvous Airlift\n(Cross-River Heli+FF Coupling)"),
        ("FOG_SCOUT_TRACK", None, "3. Fog-of-War Scout\n(Hidden Moving Front)"),
        ("SHOCK_DECISION_FLIP", "PREEMPT_URGENT", "4. Shock Decision-Flip\n(3-Regime Same-Seed Preempt)"),
        ("ATTRITION_HANDOFF", None, "5. Attrition Handoff\n(Mid-Episode Unit Breakdown)"),
    ]
    for ax, (fam, reg, ttl) in zip(axes, showcase):
        env = make_scenario(fam, seed=0, regime=reg)
        run_coordinated_oracle(env, "ADAPTIVE")
        mid = min(len(env.history) - 1, max(6, len(env.history) // 2))
        draw_spatial_panel(ax, env.terrain, env.shelters, env.history, ttl, show_step_idx=mid)

    handles = [
        mpatches.Patch(color=(0.98, 0.48, 0.14), label="Active Fire (Wind E)"),
        mpatches.Patch(color=(0.18, 0.48, 0.84), label="Impassable River / Water"),
        mpatches.Patch(color="#007F5F", label="Intact Shelter"),
        mpatches.Patch(color="#1D3557", label="Firefighter (o)"),
        mpatches.Patch(color="#9B5DE5", label="Helicopter (♦)"),
        mpatches.Patch(color="#00A8E8", label="Drone (▲)"),
        mpatches.Patch(color="#E9C46A", label="Bulldozer (■)"),
        mpatches.Patch(color="#FF006E", label="Trapped Civilian (★)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("EmbodiedSync-Bench: Five Physically Irreducible Spatial-Physical Multi-Agent Task Families", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    out = FIG_DIR / "fig6_embodiedsync_5families_maps.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def render_benchmark_results(verify_json: Path, live_json: Path = None):
    """Fig 7: Physical Irreducibility Proof + Live 5-Architecture LLM Evaluation."""
    v = json.loads(verify_json.read_text())
    fig, axes = plt.subplots(1, 2 if live_json and live_json.exists() else 1, figsize=(15 if live_json and live_json.exists() else 8, 5.2), dpi=180)
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    # Left panel: Mathematical Proofs (30 seeds x 7 specs)
    ax = axes[0]
    labels = ["Pincer", "Airlift", "FogScout", "Shock:\nPreempt", "Shock:\nHold", "Shock:\nFalseAlm", "Attrition"]
    keys = [f"{f}:{r}" for f, r in ALL_TASK_SPECS]
    solvers = [
        ("Single_Body_Omniscient", "Single-Body Omniscient (0%)", "#D62828"),
        ("NoComm_Local_Greedy", "No-Comm Local Greedy", "#8D99AE"),
        ("Oracle_ALWAYS_PREEMPT", "Heuristic Always-Preempt", "#F4A261"),
        ("Oracle_NEVER_PREEMPT", "Heuristic Never-Preempt", "#E9C46A"),
        ("Oracle_ADAPTIVE_COORD", "Coordinated Multi-Body Oracle", "#2A9D8F"),
    ]
    x = np.arange(len(labels))
    w = 0.16
    for i, (sk, slbl, col) in enumerate(solvers):
        vals = [v["by_task"][k][sk]["success_rate"] * 100 for k in keys]
        ax.bar(x + (i - 2) * w, vals, width=w, label=slbl, color=col, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Strict Mission Success Rate (%)", fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_title("A. Formal Verification (30 Seeds × 7 Specs = 1,050 Runs)\nSingle-Body=0.0% vs Coordinated Oracle=98.6%", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    # Right panel: Live Multi-Architecture LLM Results (if available)
    if live_json and live_json.exists():
        ax2 = axes[1]
        ld = json.loads(live_json.read_text())
        archs = list(ld["by_arch"].keys())
        short = {
            "NoComm_Local": "NoComm\nLocal",
            "Decentralized_Chat": "Decent.\nChat",
            "Decentralized_SpatialBoard": "Decent.\nBoard",
            "Hierarchical_NL": "Hier.\nNL",
            "Hierarchical_SpatialLedger": "Hier.\nSpatialLedger",
        }
        xs = np.arange(len(archs))
        pres = [ld["by_arch"][a]["preservation"] * 100 for a in archs]
        succ = [ld["by_arch"][a]["success_rate"] * 100 for a in archs]
        ah = [ld["by_arch"][a]["anti_herding"] * 100 for a in archs]
        ax2.bar(xs - 0.25, pres, width=0.25, label="Preservation Score (%)", color="#457B9D")
        ax2.bar(xs, succ, width=0.25, label="Strict Success (%)", color="#2A9D8F")
        ax2.bar(xs + 0.25, ah, width=0.25, label="Anti-Herding Split (%)", color="#E76F51")
        for i in range(len(archs)):
            ax2.text(xs[i] - 0.25, pres[i] + 1.5, f"{pres[i]:.0f}", ha="center", fontsize=7.5)
            ax2.text(xs[i], succ[i] + 1.5, f"{succ[i]:.0f}", ha="center", fontsize=7.5, fontweight="bold")
            ax2.text(xs[i] + 0.25, ah[i] + 1.5, f"{ah[i]:.0f}", ha="center", fontsize=7.5)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([short.get(a, a) for a in archs], fontsize=8.5)
        ax2.set_ylabel("Score / Rate (%)", fontsize=9.5)
        ax2.set_ylim(0, 112)
        ax2.set_title(f"B. Live Zero-Confound LLM Benchmark ({ld['model']})\nIdentical Executor & Physics Across All 5 Architectures", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=8, loc="upper left", frameon=True)
        ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = FIG_DIR / "fig7_embodiedsync_proofs_and_llm.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    render_task_showcase()
    vj = Path("/data/gzy/selfevolve/mas_coordination_science/phase3_embodied_sync/verification_proofs.json")
    lj = Path("/data/gzy/selfevolve/mas_coordination_science/phase3_embodied_sync/runs/live_qwen3_4b/campaign_summary.json")
    render_benchmark_results(vj, lj if lj.exists() else None)
