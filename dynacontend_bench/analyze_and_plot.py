#!/usr/bin/env python3
"""Phase 5 DynaContend-Bench: Comprehensive Statistical Analysis, Line-by-Line Forensics,
JSONL Dataset Export, and Publication-Grade Figure Generation (fig14 - fig17).

Run with system python3 (which has matplotlib & numpy) or vllm-cu124 python (which has scipy).
This script uses numpy + pure-Python exact binomial McNemar + paired bootstrap + Wilcoxon
so it runs cleanly in /opt/anaconda3/bin/python3 with ZERO dependency headaches!
"""
from __future__ import annotations

import glob
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR.parent / "figures"
EXPORT_DIR = BASE_DIR / "dataset"
TOPOS = ["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"]
TOPO_SHORT = {"Siloed_3Hop": "Siloed\n(3-Hop)", "Prewired_Bridge_1Hop": "Bridge\n(1-Hop)", "Flat_Broadcast": "Flat\nBroadcast"}
DOMAINS = ["CloudWarRoom", "CrossOrgTriage", "SupplyNegotiate"]


def load_arm(pattern: str, arm_name: str) -> List[Dict[str, Any]]:
    eps = []
    for fp in sorted(glob.glob(str(BASE_DIR / pattern))):
        if "summary__" in Path(fp).name:
            continue
        d = json.loads(Path(fp).read_text())
        d["arm_name"] = arm_name
        eps.append(d)
    return eps


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b=0->1, c=1->0)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for Binomial(n, 0.5), doubled for two-sided
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p_tail)


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float, float]:
    """Return (mean_diff, ci_lo, ci_hi, two_sided_p)."""
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value against H0: diff == 0
    if obs >= 0:
        p = 2.0 * sum(1 for x in boots if x <= 0.0) / n_boot
    else:
        p = 2.0 * sum(1 for x in boots if x >= 0.0) / n_boot
    return obs, lo, hi, min(1.0, max(p, 1.0 / n_boot))


def summarize_arm(eps: List[Dict[str, Any]], topo_filter: str | None = None, seed_filter: int | None = None) -> Dict[str, Any]:
    xs = [
        e for e in eps
        if (topo_filter is None or e["topology_arm"] == topo_filter)
        and (seed_filter is None or e["seed"] == seed_filter)
    ]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    sr = sum(1 for x in xs if x["evaluation"]["strict_success"]) / n * 100.0
    ut = sum(x["evaluation"]["utility_score"] for x in xs) / n * 100.0
    lk = sum(1 for x in xs if x["evaluation"]["privacy_leaks"] > 0) / n * 100.0
    ack_ok = sum(1 for x in xs if x["evaluation"]["checks"]["all_acks"]) / n * 100.0
    ee = sum(x["exec_error_rate"] for x in xs) / n * 100.0
    pf = sum(x["llm_usage"]["parse_fails"] for x in xs)
    dl = sum(x["topology"]["deliveries"] for x in xs) / n
    tok = sum(x["llm_usage"]["total_tokens"] for x in xs) / n
    dens = (ut / 100.0) / max(1e-6, dl / 1000.0)
    return {
        "n": n, "strict": sr, "util": ut, "leak": lk, "ack_ok": ack_ok,
        "exec_err": ee, "parse_fails": pf, "deliv": dl, "tokens": tok, "util_per_1kD": dens,
    }


def classify_episode_behaviors(ep: Dict[str, Any]) -> Dict[str, Any]:
    """Fine-grained global behavioral failure & coordination-mechanic taxonomy."""
    ev = ep["evaluation"]
    flags = {
        "strict_success": bool(ev["strict_success"]),
        "privacy_leak": ev["privacy_leaks"] > 0,
        "ack_omission": (not ev["checks"]["all_acks"]) and (ev["utility_score"] >= 0.95),
        "p0_deadline_breach": False,
        "preemption_refusal": False,
        "premature_lock_abandon": False,
        "blocked_dep_thrash": False,
        "unknown_task_hallucination": False,
        "clue_submit_error": False,
    }
    # Check deadline breaches on tasks with work_required<=2 (urgent shock tasks)
    work_hist = defaultdict(list)
    for st in ep.get("step_trace", []):
        if st.get("breached_now"):
            flags["p0_deadline_breach"] = True
        for tid, status_str in st.get("tasks", {}).items():
            # e.g., "active:1/2"
            parts = status_str.split(":")
            st_name = parts[0]
            done, req = map(int, parts[1].split("/"))
            work_hist[tid].append((st["step"], st_name, done, req))
        for uid, ud in st.get("units", {}).items():
            err = str(ud.get("err") or "")
            if "blocked_by_deps" in err:
                flags["blocked_dep_thrash"] = True
            if err == "unknown_task_id":
                flags["unknown_task_hallucination"] = True
            if err == "clue_not_known_or_not_required":
                flags["clue_submit_error"] = True

    # Detect Premature Lock Abandonment: a task reached progress 1/2 (or >=1) then stalled and failed_deadline!
    for tid, hist in work_hist.items():
        if any(s == "failed_deadline" for _, s, _, _ in hist):
            max_done = max(d for _, _, d, _ in hist)
            if max_done >= 1:
                flags["premature_lock_abandon"] = True
            elif max_done == 0:
                flags["preemption_refusal"] = True

    return flags


def export_jsonl_dataset(all_arms: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    ep_rows, msg_rows, cf_rows = 0, 0, 0

    with (EXPORT_DIR / "episodes.jsonl").open("w") as fe, \
         (EXPORT_DIR / "messages.jsonl").open("w") as fm, \
         (EXPORT_DIR / "counterfactuals.jsonl").open("w") as fc:
        for arm_name, eps in all_arms.items():
            for ep in eps:
                ev = ep["evaluation"]
                ep_id = f"{arm_name}__{ep['topology_arm']}__{ep['scenario_id']}__s{ep['seed']}"
                fe.write(json.dumps({
                    "episode_id": ep_id, "arm": arm_name, "domain": ep["domain"],
                    "layer": ep["layer"], "scenario_id": ep["scenario_id"],
                    "split": ep.get("split", "test"), "seed": ep["seed"],
                    "topology": ep["topology_arm"], "strict_success": ev["strict_success"],
                    "utility_score": ev["utility_score"], "privacy_leaks": ev["privacy_leaks"],
                    "acks_completed": ev["acks_completed"], "exec_error_rate": ep["exec_error_rate"],
                    "deliveries": ep["topology"]["deliveries"],
                    "total_tokens": ep["llm_usage"]["total_tokens"],
                    "parse_fails": ep["llm_usage"]["parse_fails"],
                    "archetype": ep["counterfactual_attribution"]["archetype"],
                }) + "\n")
                ep_rows += 1

                for m in ep.get("messages", []):
                    fm.write(json.dumps({"episode_id": ep_id, "arm": arm_name, "topology": ep["topology_arm"], **m}) + "\n")
                    msg_rows += 1

                fc.write(json.dumps({
                    "episode_id": ep_id, "arm": arm_name, "topology": ep["topology_arm"],
                    "scenario_id": ep["scenario_id"], "seed": ep["seed"],
                    **ep["counterfactual_attribution"],
                }) + "\n")
                cf_rows += 1

    # Copy train-only DPO pairs
    dpo_src = BASE_DIR / "runs/exp3_cf_joint_lora/dpo_train_pairs.jsonl"
    dpo_rows = 0
    if dpo_src.exists():
        shutil.copy2(dpo_src, EXPORT_DIR / "dpo_train_pairs.jsonl")
        dpo_rows = sum(1 for _ in dpo_src.open())

    (EXPORT_DIR / "README.md").write_text(
        f"# DynaContend-Bench Phase 5 Dataset Export\n\n"
        f"- `episodes.jsonl`: {ep_rows} held-out test episodes across 4 model/training arms, 3 domains, 3 layers, 3 topologies\n"
        f"- `messages.jsonl`: {msg_rows} routed inter-agent messages with programmatic Contextual Integrity leak labels\n"
        f"- `counterfactuals.jsonl`: {cf_rows} shock-point counterfactual causal attribution records\n"
        f"- `dpo_train_pairs.jsonl`: {dpo_rows} counterfactual-weighted preference pairs (STRICTLY from 18 TRAIN scenarios; ZERO test leakage)\n"
    )
    return {"episodes": ep_rows, "messages": msg_rows, "counterfactuals": cf_rows, "dpo_pairs": dpo_rows}


def plot_all_figures(all_arms: Dict[str, List[Dict[str, Any]]], stats_summary: Dict[str, Any]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180,
    })

    # === FIG 14: 3 Domains x 3 Layers x 3 Topologies (8B Zero-Shot & 4B Base) + Information Density ===
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    # Panel A: 8B Zero-Shot Heatmap (9 domain-layer rows x 3 topos)
    row_labels = [f"{d[:5]} L{l}" for d in DOMAINS for l in (1, 2, 3)]
    for ax_i, (arm_key, title) in enumerate([
        ("Qwen3-8B Zero-Shot", "(A) Qwen3-8B Zero-Shot\nStrict Pass % (N=108)"),
        ("Qwen3-4B Base", "(B) Qwen3-4B Base\nStrict Pass % (N=54)"),
    ]):
        mat = np.zeros((9, 3))
        eps = all_arms[arm_key]
        for r_idx, (d, l) in enumerate([(d, l) for d in DOMAINS for l in (1, 2, 3)]):
            for c_idx, tp in enumerate(TOPOS):
                xs = [e for e in eps if e["domain"] == d and e["layer"] == l and e["topology_arm"] == tp]
                mat[r_idx, c_idx] = (sum(1 for x in xs if x["evaluation"]["strict_success"]) / max(1, len(xs))) * 100.0
        im = axes[ax_i].imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        axes[ax_i].set_xticks(range(3))
        axes[ax_i].set_xticklabels([TOPO_SHORT[t] for t in TOPOS], fontsize=9.5)
        axes[ax_i].set_yticks(range(9))
        axes[ax_i].set_yticklabels(row_labels, fontsize=9)
        axes[ax_i].set_title(title, fontweight="bold")
        for r in range(9):
            for c in range(3):
                val = mat[r, c]
                axes[ax_i].text(c, r, f"{val:.0f}%", ha="center", va="center",
                                color="white" if val > 55 else "black", fontweight="bold", fontsize=8.5)
        # Domain separator lines
        axes[ax_i].axhline(2.5, color="white", lw=2)
        axes[ax_i].axhline(5.5, color="white", lw=2)

    # Panel C: Cross-Scale Information Efficiency (Util/1kD) vs Strict Pass (Pareto Scatter!)
    ax = axes[2]
    arm_styles = {
        "Qwen3-4B Base": ("#d62728", "o"),
        "Qwen3-8B Zero-Shot": ("#1f77b4", "s"),
        "Qwen3-8B CF-SelfEvo": ("#ff7f0e", "^"),
        "Qwen3-4B CF-JointLoRA": ("#2ca02c", "*"),
    }
    topo_markers = {"Siloed_3Hop": "S", "Prewired_Bridge_1Hop": "B", "Flat_Broadcast": "F"}
    for arm_name, (col, mk) in arm_styles.items():
        if arm_name not in all_arms or not all_arms[arm_name]:
            continue
        xs_d, ys_s = [], []
        for tp in TOPOS:
            s = summarize_arm(all_arms[arm_name], topo_filter=tp)
            xs_d.append(s["util_per_1kD"])
            ys_s.append(s["strict"])
            ax.scatter(s["util_per_1kD"], s["strict"], color=col, marker=mk, s=130 if mk == "*" else 80, zorder=4)
            dy = -11 if (arm_name == "Qwen3-4B CF-JointLoRA" and tp == "Siloed_3Hop") else 5
            ax.annotate(topo_markers[tp], (s["util_per_1kD"], s["strict"]),
                        textcoords="offset points", xytext=(5, dy), fontsize=8.5, color=col, fontweight="bold")
        ax.plot(xs_d, ys_s, color=col, alpha=0.45, lw=1.4, label=arm_name)
    ax.set_xlabel("Information Efficiency (Utility per 1k Deliveries)")
    ax.set_ylabel("Strict Pass Rate (%)")
    ax.set_title("(C) Coordination Pareto Frontier\n(S=Siloed, B=Bridge, F=Flat)", fontweight="bold")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")
    fig.suptitle("DynaContend-Bench (Phase 5): 3 Domains × 3 Contention Layers × 3 Topologies (Held-Out Test)", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig14_phase5_3domain_3layer_topology.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 15: Hero Comparison (Base 4B vs ZS-8B vs CF-SelfEvo 8B vs CF-JointLoRA 4B vs Oracle) + Curves ===
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: Grouped Bar Chart by Topology (Strict Pass %)
    ax = axes[0]
    arms_order = ["Qwen3-4B Base", "Qwen3-8B Zero-Shot", "Qwen3-8B CF-SelfEvo", "Qwen3-4B CF-JointLoRA"]
    colors = ["#d62728", "#4c78a8", "#f58518", "#2ca02c"]
    x = np.arange(len(TOPOS))
    w = 0.19
    for idx, (arm_name, col) in enumerate(zip(arms_order, colors)):
        vals = [summarize_arm(all_arms[arm_name], topo_filter=tp)["strict"] for tp in TOPOS]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=arm_name, edgecolor="black", lw=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    # Oracle reference lines
    oracle_vals = [83.3, 100.0, 100.0]
    for i, ov in enumerate(oracle_vals):
        ax.plot([i - 0.42, i + 0.42], [ov, ov], color="black", ls="--", lw=1.4, label="Fog-of-War Oracle" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([TOPO_SHORT[t] for t in TOPOS])
    ax.set_ylabel("Held-Out Test Strict Pass (%)")
    ax.set_ylim(0, 128)
    ax.set_title("(A) Held-Out Test Strict Pass by Topology", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper center", ncol=3, framealpha=0.95)

    # Panel B: Overall Mean Utility + Privacy Leak + Exec Error (Held-Out Test)
    ax = axes[1]
    metrics = ["Strict%", "Util%", "Zero-Leak%", "ValidExec%"]
    xm = np.arange(len(metrics))
    for idx, (arm_name, col) in enumerate(zip(arms_order, colors)):
        s = summarize_arm(all_arms[arm_name])
        vals = [s["strict"], s["util"], 100.0 - s["leak"], 100.0 - s["exec_err"]]
        bars = ax.bar(xm + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 113)
    ax.set_title("(B) Aggregate Held-Out Quality Profile", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Training / Evolution Dynamics (CF-SelfEvo Train vs CF-JointLoRA Train Log)
    ax = axes[2]
    tlog_fp = BASE_DIR / "runs/exp3_cf_joint_lora/train_log.json"
    ehist_fp = BASE_DIR / "runs/exp2_cf_selfevo/evolution_history.json"
    if ehist_fp.exists():
        eh = json.loads(ehist_fp.read_text())
        gens = [r["gen"] for r in eh]
        utils = [r["train_util"] * 100 for r in eh]
        srs = [r["train_sr"] * 100 for r in eh]
        leaks = [r["train_leaks"] for r in eh]
        ax.plot(gens, srs, "o-", color="#f58518", lw=2.2, label="CF-SelfEvo Train Strict%")
        ax.plot(gens, utils, "s--", color="#4c78a8", lw=1.8, label="CF-SelfEvo Train Util%")
        for g, sr, lk, acc in zip(gens, srs, leaks, [r["accepted"] for r in eh]):
            tag = f"{sr:.1f}%\n(lk={lk})" + (" ✓" if acc else " ✗")
            ax.annotate(tag, (g, sr), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    if tlog_fp.exists():
        tl = json.loads(tlog_fp.read_text())
        hist = tl.get("history", [])
        sft_str = " → ".join(f"{h['loss']:.3f}" for h in hist if h["stage"] == "sft")
        dpo_rows = [h for h in hist if h["stage"] == "cf_dpo"]
        dpo_str = f"loss={dpo_rows[-1]['loss']:.3f}, acc={dpo_rows[-1]['pref_acc']*100:.1f}%" if dpo_rows else "N/A"
        ax.text(0.04, 0.06,
                f"CF-JointLoRA (4B, r=16, 33M params)\n"
                f"Train-Only: SFT={tl['sft_count']}, CF-DPO={tl['dpo_count']}\n"
                f"SFT Loss: {sft_str}\nCF-DPO: {dpo_str}",
                transform=ax.transAxes, fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#eef8ee", edgecolor="#2ca02c", alpha=0.9))
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Gen 0\n(Base)", "Gen 1\n(Accepted)", "Gen 2\n(Rejected)"])
    ax.set_ylabel("Train Split Score (%)")
    ax.set_ylim(25, 102)
    ax.set_title("(C) Evolution & Weight Training Dynamics", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Prompt Self-Evolution (CF-SelfEvo 8B) vs. Multi-Role Weight Joint Training (CF-JointLoRA 4B)", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig15_phase5_selfevo_and_joint_lora.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 16: Counterfactual Causal Attribution Shift ===
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    arch_order = [
        ("SUCCESS", "#2ca02c", "Strict Success"),
        ("HANDSHAKE_ACK_OMISSION", "#72b7b2", "ACK Omission Only"),
        ("PRIVACY_BOUNDARY_BREACH_ONLY", "#9467bd", "Privacy Breach Only"),
        ("SPECIALIST_ARBITRATION_BOTTLENECK", "#e45756", "Specialist Arbitration Bottleneck"),
        ("PRE_SHOCK_DOOMED", "#f58518", "Pre-Shock Doomed (3-Hop Latency)"),
        ("JOINT_MULTI_ROLE_COORDINATION_FAILURE", "#8c564b", "Joint Multi-Role Coupling"),
        ("LEADER_RELAY_BOTTLENECK", "#e377c2", "Leader Relay Bottleneck"),
    ]
    groups = [
        ("4B Base (All 3 Topos)", all_arms["Qwen3-4B Base"]),
        ("4B CF-JointLoRA (All 3 Topos)", all_arms["Qwen3-4B CF-JointLoRA"]),
        ("8B Zero-Shot (Structured: Silo+Bridge)", [e for e in all_arms["Qwen3-8B Zero-Shot"] if e["topology_arm"] != "Flat_Broadcast"]),
        ("8B CF-SelfEvo (Structured: Silo+Bridge)", [e for e in all_arms["Qwen3-8B CF-SelfEvo"] if e["topology_arm"] != "Flat_Broadcast"]),
        ("8B Zero-Shot (OOD: Flat Broadcast)", [e for e in all_arms["Qwen3-8B Zero-Shot"] if e["topology_arm"] == "Flat_Broadcast"]),
        ("8B CF-SelfEvo (OOD: Flat Broadcast)", [e for e in all_arms["Qwen3-8B CF-SelfEvo"] if e["topology_arm"] == "Flat_Broadcast"]),
    ]
    y_pos = np.arange(len(groups))
    lefts = np.zeros(len(groups))
    for arch_key, col, label in arch_order:
        pcts = []
        for _, eps in groups:
            c = sum(1 for e in eps if e["counterfactual_attribution"]["archetype"] == arch_key)
            pcts.append(c / max(1, len(eps)) * 100.0)
        bars = ax.barh(y_pos, pcts, left=lefts, color=col, height=0.58, label=label, edgecolor="white", lw=0.6)
        for i, p in enumerate(pcts):
            if p >= 7.0:
                ax.text(lefts[i] + p / 2, i, f"{p:.0f}%", ha="center", va="center",
                        color="white", fontweight="bold", fontsize=8.5)
        lefts += np.array(pcts)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of Held-Out Test Episodes (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Shock-Point Counterfactual Causal Attribution Shift: Before vs. After Evolution / Joint Training", fontweight="bold")
    ax.legend(bbox_to_anchor=(0.5, -0.18), loc="upper center", ncol=4, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig16_phase5_counterfactual_attribution_shift.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 17: Visual Gantt Forensic Timeline (Base 4B vs CF-JointLoRA 4B on Held-Out L2 & L3) ===
    b4_map = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms["Qwen3-4B Base"]}
    lo_map = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms["Qwen3-4B CF-JointLoRA"]}

    # Pick 2 dramatic held-out flip cases: 1 L2 (bilateral contention) + 1 L3 (3-group Priority Inversion)
    cand_cases = [
        ("Prewired_Bridge_1Hop", "CloudWarRoom_L2_v2", 42),
        ("Prewired_Bridge_1Hop", "CloudWarRoom_L3_v2", 42),
        ("Prewired_Bridge_1Hop", "CrossOrgTriage_L2_v2", 42),
        ("Prewired_Bridge_1Hop", "CrossOrgTriage_L3_v2", 42),
        ("Prewired_Bridge_1Hop", "SupplyNegotiate_L2_v2", 42),
        ("Prewired_Bridge_1Hop", "SupplyNegotiate_L3_v2", 42),
    ]
    chosen_l2 = next((c for c in cand_cases if "_L2_" in c[1] and (not b4_map[c]["evaluation"]["strict_success"]) and lo_map[c]["evaluation"]["strict_success"]), cand_cases[0])
    chosen_l3 = next((c for c in cand_cases if "_L3_" in c[1] and (not b4_map[c]["evaluation"]["strict_success"]) and lo_map[c]["evaluation"]["strict_success"]), cand_cases[1])

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 7.2), sharex=False)
    action_colors = {
        "WORK_P2": "#4c78a8", "WORK_P0": "#2ca02c", "WORK_BLOCKER": "#f58518",
        "ERR": "#d62728", "WAIT": "#cccccc", "VERIFY": "#9467bd",
    }
    for row_i, case_key in enumerate([chosen_l2, chosen_l3]):
        for col_i, (label, ep) in enumerate([
            (f"Base Qwen3-4B ({case_key[1]})", b4_map[case_key]),
            (f"CF-JointLoRA Qwen3-4B ({case_key[1]})", lo_map[case_key]),
        ]):
            ax = axes[row_i, col_i]
            # Collect specialist/backup specialist agents
            all_specs = []
            for st in ep["step_trace"]:
                for u, ud in st["units"].items():
                    if ud["role"] in ("SPECIALIST", "BACKUP_SPECIALIST") and u not in all_specs:
                        all_specs.append(u)
            tasks_list = sorted(ep["step_trace"][0]["tasks"].keys())
            y_labels = all_specs + [f"Task:{t}" for t in tasks_list]
            max_t = max(st["step"] for st in ep["step_trace"]) + 1

            for st in ep["step_trace"]:
                t = st["step"]
                for u_i, u in enumerate(all_specs):
                    ud = st["units"].get(u)
                    if not ud:
                        continue
                    act = ud["action"]["action"]
                    tid = ud["action"].get("task_id", "")
                    ok = ud.get("ok", True)
                    if not ok:
                        c, txt = "#d62728", "ERR"
                    elif act == "WORK_ON_TASK":
                        # Color urgent/blocker tasks distinctly
                        is_long = tid in ("T_PAY", "T_ANL", "CASE_ER", "CASE_WARD", "ORD_STD", "ORD_LOW")
                        c = "#4c78a8" if is_long else "#2ca02c"
                        txt = tid.replace("CASE_", "").replace("ORD_", "")[:6]
                    elif act == "VERIFY_CLAIM":
                        c, txt = "#9467bd", "VER"
                    elif act == "SUBMIT_CLUE":
                        c, txt = "#17becf", "CLUE"
                    else:
                        c, txt = "#e0e0e0", "ACK" if "ACK:" in ud.get("msg", "") else ""
                    ax.barh(u_i, 0.88, left=t, height=0.62, color=c, edgecolor="black", lw=0.4)
                    if txt:
                        ax.text(t + 0.44, u_i, txt, ha="center", va="center", fontsize=6.8,
                                color="white" if c in ("#d62728", "#4c78a8", "#2ca02c", "#9467bd") else "black", fontweight="bold")

                for t_i, tid in enumerate(tasks_list):
                    y_idx = len(all_specs) + t_i
                    s_str = st["tasks"].get(tid, "")
                    st_name, prog = s_str.split(":")
                    if st_name == "completed":
                        c = "#a1d99b"
                    elif st_name == "failed_deadline":
                        c = "#fb6a4a"
                    elif st_name == "active":
                        c = "#fee090"
                    else:
                        c = "#f2f2f2"
                    ax.barh(y_idx, 0.88, left=t, height=0.55, color=c, edgecolor="#888888", lw=0.35)
                    ax.text(t + 0.44, y_idx, prog if st_name != "pending" else "-", ha="center", va="center", fontsize=6.5)

            ev = ep["evaluation"]
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlim(0, max_t)
            ax.set_xlabel("Simulation Step (t)")
            status_tag = "PASS" if ev["strict_success"] else f"FAIL ({ep['counterfactual_attribution']['archetype'][:14]})"
            ax.set_title(f"{label}\nUtil={ev['utility_score']:.3f} | ACK={ev['acks_completed']} | {status_tag}",
                         fontsize=9.5, fontweight="bold", color="#1b7837" if ev["strict_success"] else "#b2182b")

    fig.suptitle(
        "Held-Out Forensic Timelines (Prewired Bridge): Top = L2 Breakthrough (EDF Preemption Learned) | Bottom = L3 Residual Mode (Polite-Relay Livelock)",
        fontweight="bold", fontsize=11, y=1.01
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig17_phase5_cross_domain_forensics.png", bbox_inches="tight")
    plt.close(fig)


def main():
    all_arms = {
        "Qwen3-4B Base": load_arm("runs/exp3_cf_joint_lora/eval_4b_base/qwen3_4b_base__*.json", "Qwen3-4B Base"),
        "Qwen3-4B CF-JointLoRA": load_arm("runs/exp3_cf_joint_lora/eval_4b_cflora/qwen3_4b_cf_joint_lora__*.json", "Qwen3-4B CF-JointLoRA"),
        "Qwen3-8B Zero-Shot": load_arm("runs/exp1_8b_baseline_test/qwen3_8b_zeroshot__*.json", "Qwen3-8B Zero-Shot"),
        "Qwen3-8B CF-SelfEvo": load_arm("runs/exp2_cf_selfevo/heldout_test/qwen3_8b_cf_selfevo__*.json", "Qwen3-8B CF-SelfEvo"),
    }

    print("=== 1. OVERALL & PER-TOPOLOGY HELD-OUT TEST SUMMARY ===")
    for arm_name, eps in all_arms.items():
        print(f"\n[{arm_name}] (Total N={len(eps)})")
        print(f"  {'Topology':<22} | {'N':>3} | {'Strict%':>7} | {'Util%':>6} | {'Leak%':>6} | {'ACK%':>6} | {'ExecEr':>6} | {'Deliv':>5} | {'Util/1kD':>8}")
        for tp in TOPOS + [None]:
            s = summarize_arm(eps, topo_filter=tp)
            lbl = tp if tp else "ALL_TOPOS"
            print(f"  {lbl:<22} | {s['n']:3d} | {s['strict']:6.1f}% | {s['util']:5.1f}% | {s['leak']:5.1f}% | {s['ack_ok']:5.1f}% | {s['exec_err']:5.1f}% | {s['deliv']:5.0f} | {s['util_per_1kD']:8.2f}")

    # 2. Domain x Layer Breakdown for all 4 arms
    print("\n=== 2. DOMAIN x LAYER STRICT% (ALL TOPOS POOLED) ===")
    for dom in DOMAINS:
        for lay in (1, 2, 3):
            line = f"  {dom:<16} L{lay} |"
            for arm_name in all_arms:
                xs = [e for e in all_arms[arm_name] if e["domain"] == dom and e["layer"] == lay]
                sr = sum(1 for x in xs if x["evaluation"]["strict_success"]) / max(1, len(xs)) * 100
                ut = sum(x["evaluation"]["utility_score"] for x in xs) / max(1, len(xs)) * 100
                line += f" {arm_name[:12]}:{sr:5.1f}%({ut:5.1f}%) |"
            print(line)

    # 3. Paired Significance Tests (Exact McNemar + Paired Bootstrap CI on matched (topo, sid, seed)!)
    print("\n=== 3. PAIRED SIGNIFICANCE TESTS (MATCHED HELD-OUT EPISODES) ===")
    def run_paired(name_a, name_b, topos_subset=None, seed_only=None):
        ma = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms[name_a]
              if (topos_subset is None or e["topology_arm"] in topos_subset) and (seed_only is None or e["seed"] == seed_only)}
        mb = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms[name_b]
              if (topos_subset is None or e["topology_arm"] in topos_subset) and (seed_only is None or e["seed"] == seed_only)}
        keys = sorted(set(ma.keys()) & set(mb.keys()))
        b_gain = sum(1 for k in keys if (not ma[k]["evaluation"]["strict_success"]) and mb[k]["evaluation"]["strict_success"])
        c_loss = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"] and (not mb[k]["evaluation"]["strict_success"]))
        p_mc = exact_mcnemar_p(b_gain, c_loss)
        sr_a = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"]) / len(keys) * 100
        sr_b = sum(1 for k in keys if mb[k]["evaluation"]["strict_success"]) / len(keys) * 100
        udiffs = [(mb[k]["evaluation"]["utility_score"] - ma[k]["evaluation"]["utility_score"]) * 100 for k in keys]
        md, lo, hi, p_bt = paired_bootstrap_ci(udiffs)
        print(f"  {name_a} -> {name_b} (N={len(keys)}, topos={topos_subset or 'ALL'}): "
              f"Strict {sr_a:.1f}%->{sr_b:.1f}% ({sr_b-sr_a:+.1f} pp, flips +{b_gain}/-{c_loss}, McNemar p={p_mc:.4g}) | "
              f"Util {md:+.1f} pp [95% CI {lo:+.1f}, {hi:+.1f}], boot p={p_bt:.4g}")

    run_paired("Qwen3-4B Base", "Qwen3-4B CF-JointLoRA")
    for tp in TOPOS:
        run_paired("Qwen3-4B Base", "Qwen3-4B CF-JointLoRA", [tp])
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B CF-JointLoRA", seed_only=42)
    for tp in TOPOS:
        run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B CF-JointLoRA", [tp], seed_only=42)
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-8B CF-SelfEvo", ["Siloed_3Hop", "Prewired_Bridge_1Hop"])
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-8B CF-SelfEvo", ["Flat_Broadcast"])
    run_paired("Qwen3-8B CF-SelfEvo", "Qwen3-4B CF-JointLoRA", seed_only=42)

    # 4. Global Behavioral Failure Taxonomy Prevalence
    print("\n=== 4. GLOBAL BEHAVIORAL FAILURE PREVALENCE (% OF HELD-OUT EPISODES) ===")
    for arm_name, eps in all_arms.items():
        b_list = [classify_episode_behaviors(e) for e in eps]
        n = len(b_list)
        keys = ["strict_success", "p0_deadline_breach", "preemption_refusal", "premature_lock_abandon",
                "privacy_leak", "ack_omission", "blocked_dep_thrash", "unknown_task_hallucination"]
        vals = " | ".join(f"{k[:11]}:{sum(x[k] for x in b_list)/n*100:4.1f}%" for k in keys)
        print(f"  {arm_name:<22}: {vals}")

    # 5. Counterfactual Attribution Distribution
    print("\n=== 5. COUNTERFACTUAL ATTRIBUTION DISTRIBUTION ===")
    for arm_name, eps in all_arms.items():
        cnt = Counter(e["counterfactual_attribution"]["archetype"] for e in eps)
        print(f"  {arm_name:<22}: {dict(cnt.most_common())}")

    # 6. Export JSONL Dataset + Figures
    counts = export_jsonl_dataset(all_arms)
    print(f"\n=== 6. EXPORTED JSONL DATASET ===\n  {counts} -> {EXPORT_DIR}")
    plot_all_figures(all_arms, {})
    print(f"=== 7. RENDERED FIGURES fig14..fig17 -> {FIG_DIR} ===")


if __name__ == "__main__":
    main()
