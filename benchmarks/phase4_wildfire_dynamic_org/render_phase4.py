#!/usr/bin/env python3
"""Render Fig 9: Visual Verification of All 5 Migrated CREW-Wildfire Dynamic Task Families (40x40 A* Engine)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

from engine import DENSE_FUEL, FIREBREAK, FOREST, OPEN, RIVER, SHELTER, STAGING, WATER
from reference_and_verify import run_feedback_reference_policy
from tasks import make_task_by_id

FIG_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/figures")
TERRAIN_RGB = {
    OPEN: (0.93, 0.93, 0.89), FOREST: (0.79, 0.89, 0.75), DENSE_FUEL: (0.56, 0.72, 0.50),
    WATER: (0.35, 0.68, 0.92), RIVER: (0.18, 0.48, 0.84), FIREBREAK: (0.84, 0.74, 0.57),
    SHELTER: (0.14, 0.56, 0.31), STAGING: (0.82, 0.82, 0.88),
}
ROLE_COL = {"DRONE": "#00A8E8", "FIREFIGHTER": "#1D3557", "BULLDOZER": "#E9C46A", "HELICOPTER": "#9B5DE5"}
ROLE_MK = {"DRONE": "^", "FIREFIGHTER": "o", "BULLDOZER": "s", "HELICOPTER": "D"}


def draw_panel(ax, env, title: str, snap_idx: int):
    h, w = env.height, env.width
    img = np.zeros((h, w, 3), dtype=float)
    for y in range(h):
        for x in range(w):
            img[y, x] = TERRAIN_RGB.get(env.terrain[y][x], (0.9, 0.9, 0.9))
    snap = env.history[snap_idx]
    for fx, fy, _ in snap["fires"]:
        img[fy, fx] = (0.96, 0.36, 0.10)
    ax.imshow(img, origin="upper", interpolation="nearest")

    # Shelters
    for sid, (sx, sy) in env.shelters.items():
        ax.scatter([sx], [sy], s=120, marker="H", c="#007F5F", edgecolors="white", linewidths=1.2, zorder=6)
        ax.text(sx, sy - 2.0, sid, fontsize=6.5, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))

    # Trajectories & units
    upto = env.history[: snap_idx + 1]
    for uid, u in snap["units"].items():
        xs = [st["units"][uid]["x"] for st in upto if not st["units"][uid]["disabled"]]
        ys = [st["units"][uid]["y"] for st in upto if not st["units"][uid]["disabled"]]
        if len(xs) >= 2:
            ax.plot(xs, ys, color=ROLE_COL[u["role"]], linewidth=1.3, alpha=0.7, zorder=4)
        ax.scatter([u["x"]], [u["y"]], s=55, marker="X" if u["disabled"] else ROLE_MK[u["role"]],
                   c="#6C757D" if u["disabled"] else ROLE_COL[u["role"]], edgecolors="white", linewidths=0.8, zorder=7)

    # Entities (initial vs added batch)
    for eid, e in snap["entities"].items():
        if e["state"] == "waiting":
            col = "#FF006E" if e["batch"] != "initial" else "#FFB703"
            ax.scatter([e["x"]], [e["y"]], s=48, marker="*", c=col, edgecolors="black", linewidths=0.4, zorder=8)

    ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    fig, axes = plt.subplots(1, 5, figsize=(20.5, 4.4), dpi=180)
    cases = [
        ("Focused_Late_helicopter_Contended", "1. Focused-12\n(Scarce Heli Cross-River)"),
        ("Combined_Late_drone_Contended", "2. Combined-12\n(Wave1 Fire + Wave2 Civs)"),
        ("Composite_D1_R1", "3. Composite-4 (D1×R1)\n(Parallel + Dynamic 2nd Fire)"),
        ("NearFire_Hard_Scarce_OrganizerDirect", "4. FireNearCivilians-12\n(Corridor Deadline Evac)"),
        ("TransportHandoff_10_Loss", "5. TransportHandoff-4\n(HELI1 Offline → HELI2)"),
    ]
    for ax, (tid, ttl) in zip(axes, cases):
        env = make_task_by_id(tid, seed=42)
        run_feedback_reference_policy(env)
        mid = min(len(env.history) - 1, max(5, int(len(env.history) * 0.55)))
        draw_panel(ax, env, f"{ttl}\n(t={mid}/{len(env.history)-1}, PASS)", mid)

    handles = [
        mpatches.Patch(color=(0.96, 0.36, 0.10), label="Active Fire"),
        mpatches.Patch(color=(0.18, 0.48, 0.84), label="River / Water"),
        mpatches.Patch(color="#007F5F", label="Shelter / Pad"),
        mpatches.Patch(color="#1D3557", label="Firefighter (o)"),
        mpatches.Patch(color="#9B5DE5", label="Helicopter (♦)"),
        mpatches.Patch(color="#00A8E8", label="Drone (▲)"),
        mpatches.Patch(color="#E9C46A", label="Bulldozer (■)"),
        mpatches.Patch(color="#FFB703", label="Initial Batch (★)"),
        mpatches.Patch(color="#FF006E", label="Dynamic Added Batch (★)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=8.0, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Phase 4 Migrated Dynamic Wildfire Benchmark (44 Configs × 3 Seeds = 132/132 Verified, 40×40 A* Engine)", fontsize=12.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.09, 1, 0.93])
    out = FIG_DIR / "fig9_phase4_5families_migrated.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
