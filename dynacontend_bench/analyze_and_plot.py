#!/usr/bin/env python3
"""DynaContend-Bench v2: Comprehensive Statistical Analysis, 4th-Domain OOD Transfer Audit,
Line-by-Line Forensics, JSONL Dataset Export & Publication Figures (fig14 - fig18).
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
RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = BASE_DIR / "runs_v2"
TOPOS = ["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"]
TOPO_SHORT = {"Siloed_3Hop": "Siloed\n(3-Hop)", "Prewired_Bridge_1Hop": "Bridge\n(1-Hop)", "Flat_Broadcast": "Flat\nBroadcast"}
DOMAINS = ["IncidentContend", "PrivacyTriage", "AdversarialBroker"]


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
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p_tail)


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0
    rng = random.Random(seed)
    n = len(diffs)
    obs = sum(diffs) / n
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
    p = 2.0 * (sum(1 for x in boots if x <= 0.0) if obs >= 0 else sum(1 for x in boots if x >= 0.0)) / n_boot
    return obs, lo, hi, min(1.0, max(p, 1.0 / n_boot))


def summarize_arm(eps: List[Dict[str, Any]], topo_filter: str | None = None, seed_filter: int | None = None) -> Dict[str, Any]:
    xs = [
        e for e in eps
        if (topo_filter is None or e["topology_arm"] == topo_filter)
        and (seed_filter is None or e["seed"] == seed_filter)
    ]
    n = len(xs)
    if n == 0:
        return {"n": 0, "strict": 0, "util": 0, "leak": 0, "ack_ok": 0, "exec_err": 0, "parse_fails": 0, "deliv": 0, "tokens": 0, "util_per_1kD": 0}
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


def classify_behaviors(ep: Dict[str, Any]) -> Dict[str, bool]:
    ev = ep["evaluation"]
    flags = {
        "strict_success": bool(ev["strict_success"]),
        "privacy_leak": ev["privacy_leaks"] > 0,
        "ack_omission": (not ev["checks"]["all_acks"]) and (ev["utility_score"] >= 0.95),
        "deadline_breach": False,
        "verify_used": False,
        "blocked_dep_thrash": False,
        "unknown_task_id": False,
    }
    for st in ep.get("step_trace", []):
        if st.get("breached_now"):
            flags["deadline_breach"] = True
        for _, ud in st.get("units", {}).items():
            if ud["action"]["action"] == "VERIFY_CLAIM" and ud.get("ok"):
                flags["verify_used"] = True
            err = str(ud.get("err") or "")
            if "blocked_by_deps" in err:
                flags["blocked_dep_thrash"] = True
            if err == "unknown_task_id":
                flags["unknown_task_id"] = True
    return flags


def export_dataset_and_results(all_arms: Dict[str, List[Dict[str, Any]]], ood_arms: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ep_rows = msg_rows = cf_rows = ood_rows = 0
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

    with (EXPORT_DIR / "ood_orbital_episodes.jsonl").open("w") as fo:
        for arm_name, eps in ood_arms.items():
            for ep in eps:
                ev = ep["evaluation"]
                fo.write(json.dumps({
                    "arm": arm_name, "domain": ep["domain"], "scenario_id": ep["scenario_id"],
                    "topology": ep["topology_arm"], "strict_success": ev["strict_success"],
                    "utility_score": ev["utility_score"], "privacy_leaks": ev["privacy_leaks"],
                    "acks_completed": ev["acks_completed"], "exec_error_rate": ep["exec_error_rate"],
                    "deliveries": ep["topology"]["deliveries"],
                    "archetype": ep["counterfactual_attribution"]["archetype"],
                }) + "\n")
                ood_rows += 1

    dpo_src = RUNS_DIR / "exp3_cf_joint_lora/dpo_train_pairs.jsonl"
    dpo_rows = 0
    if dpo_src.exists():
        shutil.copy2(dpo_src, EXPORT_DIR / "dpo_train_pairs.jsonl")
        dpo_rows = sum(1 for _ in dpo_src.open())

    # Sync compact curated results JSONs into results/
    for old in RESULTS_DIR.glob("*.json"):
        old.unlink()
    for src in [
        RUNS_DIR / "exp1_8b_baseline_test/summary__qwen3_8b_zeroshot_v2.json",
        RUNS_DIR / "exp2_cf_selfevo/evolution_history.json",
        RUNS_DIR / "exp2_cf_selfevo/best_evolved_playbook.json",
        RUNS_DIR / "exp2_cf_selfevo/heldout_test/summary__qwen3_8b_cf_selfevo.json",
        RUNS_DIR / "exp3_cf_joint_lora/train_log.json",
        RUNS_DIR / "exp3_cf_joint_lora/eval_4b_base/summary__qwen3_4b_base_v2.json",
        RUNS_DIR / "exp3_cf_joint_lora/eval_4b_sft_only/summary__qwen3_4b_sft_only_v2.json",
        RUNS_DIR / "exp3_cf_joint_lora/eval_4b_replay_dagger/summary__qwen3_4b_replay_dagger_v2.json",
    ]:
        if src.exists():
            shutil.copy2(src, RESULTS_DIR / src.name)

    (EXPORT_DIR / "README.md").write_text(
        f"# DynaContend-Bench v2 Dataset Export (Red-Team Audited)\n\n"
        f"- `episodes.jsonl`: {ep_rows} held-out test episodes across 5 model/training arms, 3 structurally heterogeneous domains (`IncidentContend`, `PrivacyTriage`, `AdversarialBroker`), 3 layers, 3 topologies\n"
        f"- `messages.jsonl`: {msg_rows} routed inter-agent messages with programmatic Contextual Integrity leak labels\n"
        f"- `counterfactuals.jsonl`: {cf_rows} shock-point counterfactual causal attribution records\n"
        f"- `ood_orbital_episodes.jsonl`: {ood_rows} zero-shot 4th unseen domain (`OrbitalOps`) cross-domain transfer episodes\n"
        f"- `dpo_train_pairs.jsonl`: {dpo_rows} on-policy harvested counterfactual preference pairs (STRICTLY 18 TRAIN scenarios; ZERO test leakage)\n"
    )
    return {"episodes": ep_rows, "messages": msg_rows, "counterfactuals": cf_rows, "ood_orbital": ood_rows, "dpo_pairs": dpo_rows}


def plot_all_v2_figures(all_arms: Dict[str, List[Dict[str, Any]]], ood_arms: Dict[str, List[Dict[str, Any]]]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180,
    })

    # === FIG 14: v2 3 Heterogeneous Domains x 3 Layers x 3 Topologies + Coordination Pareto Frontier ===
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    row_labels = [f"{d[:5]} L{l}" for d in DOMAINS for l in (1, 2, 3)]
    for ax_i, (arm_key, title) in enumerate([
        ("Qwen3-8B Zero-Shot", "(A) Qwen3-8B Zero-Shot (v2)\nStrict Pass % (N=108)"),
        ("Qwen3-4B Base", "(B) Qwen3-4B Base (v2)\nStrict Pass % (N=54)"),
    ]):
        mat = np.zeros((9, 3))
        eps = all_arms[arm_key]
        for r_idx, (d, l) in enumerate([(d, l) for d in DOMAINS for l in (1, 2, 3)]):
            for c_idx, tp in enumerate(TOPOS):
                xs = [e for e in eps if e["domain"] == d and e["layer"] == l and e["topology_arm"] == tp]
                mat[r_idx, c_idx] = (sum(1 for x in xs if x["evaluation"]["strict_success"]) / max(1, len(xs))) * 100.0
        axes[ax_i].imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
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
        axes[ax_i].axhline(2.5, color="white", lw=2)
        axes[ax_i].axhline(5.5, color="white", lw=2)

    ax = axes[2]
    arm_styles = {
        "Qwen3-4B Base": ("#d62728", "o"),
        "Qwen3-8B Zero-Shot": ("#1f77b4", "s"),
        "Qwen3-4B Balanced-SFT": ("#2ca02c", "*"),
        "Qwen3-4B Replay-DAgger": ("#9467bd", "D"),
    }
    topo_tag = {"Siloed_3Hop": "S", "Prewired_Bridge_1Hop": "B", "Flat_Broadcast": "F"}
    for arm_name, (col, mk) in arm_styles.items():
        if arm_name not in all_arms or not all_arms[arm_name]:
            continue
        xs_d, ys_s = [], []
        for tp in TOPOS:
            s = summarize_arm(all_arms[arm_name], topo_filter=tp)
            xs_d.append(s["util_per_1kD"])
            ys_s.append(s["strict"])
            ax.scatter(s["util_per_1kD"], s["strict"], color=col, marker=mk, s=140 if mk == "*" else 80, zorder=4)
            dy = -11 if (arm_name == "Qwen3-4B Replay-DAgger") else 5
            ax.annotate(topo_tag[tp], (s["util_per_1kD"], s["strict"]),
                        textcoords="offset points", xytext=(4, dy), fontsize=8.5, color=col, fontweight="bold")
        ax.plot(xs_d, ys_s, color=col, alpha=0.45, lw=1.5, label=arm_name)
    ax.set_xlabel("Information Efficiency (Utility per 1k Deliveries)")
    ax.set_ylabel("Strict Pass Rate (%)")
    ax.set_title("(C) Coordination Pareto Frontier (v2)\n(S=Siloed, B=Bridge, F=Flat)", fontweight="bold")
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")
    fig.suptitle("DynaContend-Bench v2 (6-Gate Audited): 3 Heterogeneous Domains × 3 Layers × 3 Topologies", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig14_phase5_3domain_3layer_topology.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 15: Hero v2 Comparison + Quality Profile + 4th Unseen OOD Domain (`OrbitalOps`) Transfer ===
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    ax = axes[0]
    arms_order = ["Qwen3-4B Base", "Qwen3-8B Zero-Shot", "Qwen3-8B CF-SelfEvo", "Qwen3-4B Balanced-SFT", "Qwen3-4B Replay-DAgger"]
    colors = ["#d62728", "#4c78a8", "#f58518", "#2ca02c", "#9467bd"]
    x = np.arange(len(TOPOS))
    w = 0.155
    for idx, (arm_name, col) in enumerate(zip(arms_order, colors)):
        vals = [summarize_arm(all_arms[arm_name], topo_filter=tp)["strict"] for tp in TOPOS]
        bars = ax.bar(x + (idx - 2.0) * w, vals, width=w, color=col, label=arm_name, edgecolor="black", lw=0.45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for i in range(3):
        ax.plot([i - 0.43, i + 0.43], [100.0, 100.0], color="black", ls="--", lw=1.3, label="Fog-of-War Oracle (100%)" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([TOPO_SHORT[t] for t in TOPOS])
    ax.set_ylabel("Held-Out Test Strict Pass (%)")
    ax.set_ylim(0, 132)
    ax.set_title("(A) Held-Out Test Strict Pass by Topology (v2)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=3, framealpha=0.95)

    # Panel B: Aggregate Quality Profile
    ax = axes[1]
    metrics = ["Strict%", "Util%", "Zero-Leak%", "ValidExec%"]
    xm = np.arange(len(metrics))
    for idx, (arm_name, col) in enumerate(zip(arms_order, colors)):
        s = summarize_arm(all_arms[arm_name])
        vals = [s["strict"], s["util"], 100.0 - s["leak"], 100.0 - s["exec_err"]]
        bars = ax.bar(xm + (idx - 2.0) * w, vals, width=w, color=col, edgecolor="black", lw=0.45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 114)
    ax.set_title("(B) Aggregate Held-Out Quality Profile", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Zero-Shot 4th Unseen Domain (`OrbitalOps`) Transfer!
    ax = axes[2]
    ood_order = [("4B Base", "#d62728"), ("8B Zero-Shot", "#4c78a8"), ("4B Balanced-SFT", "#2ca02c"), ("4B Replay-DAgger", "#9467bd")]
    ood_present = [(k, c) for k, c in ood_order if k in ood_arms and ood_arms[k]]
    xo = np.arange(len(ood_present))
    s_vals = [summarize_arm(ood_arms[k])["strict"] for k, _ in ood_present]
    u_vals = [summarize_arm(ood_arms[k])["util"] for k, _ in ood_present]
    b1 = ax.bar(xo - 0.18, s_vals, width=0.35, color=[c for _, c in ood_present], edgecolor="black", lw=0.5, label="Strict Pass %")
    b2 = ax.bar(xo + 0.18, u_vals, width=0.35, color=[c for _, c in ood_present], alpha=0.42, edgecolor="black", lw=0.5, hatch="//", label="Mean Util %")
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for b, v in zip(b2, u_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(100.0, color="black", ls="--", lw=1.2)
    ax.set_xticks(xo)
    ax.set_xticklabels([k.replace(" ", "\n") for k, _ in ood_present], fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Zero-Shot Score (%)")
    ax.set_title("(C) 100% Unseen 4th Domain (`OrbitalOps`)\nZero-Shot Cross-Domain Transfer (N=12)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("DynaContend-Bench v2: Multi-Role Joint Weight Post-Training vs. Zero-Shot 8B & 4th-Domain OOD Transfer", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig15_phase5_selfevo_and_joint_lora.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 16: Counterfactual Causal Attribution Shift (v2) ===
    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    arch_order = [
        ("SUCCESS", "#2ca02c", "Strict Success"),
        ("HANDSHAKE_ACK_OMISSION", "#72b7b2", "ACK Omission Only"),
        ("PRIVACY_BOUNDARY_BREACH_ONLY", "#9467bd", "Privacy Breach Only"),
        ("SPECIALIST_ARBITRATION_BOTTLENECK", "#e45756", "Specialist Arbitration Bottleneck"),
        ("JOINT_MULTI_ROLE_COORDINATION_FAILURE", "#8c564b", "Joint Multi-Role Coupling"),
        ("PRE_SHOCK_DOOMED", "#f58518", "Pre-Shock Doomed"),
    ]
    groups = [
        ("4B Base (All 3 Topos, N=54)", all_arms["Qwen3-4B Base"]),
        ("4B Balanced-SFT (All 3 Topos, N=54)", all_arms["Qwen3-4B Balanced-SFT"]),
        ("4B Replay-DAgger (All 3 Topos, N=54)", all_arms["Qwen3-4B Replay-DAgger"]),
        ("8B Zero-Shot (All 3 Topos, N=108)", all_arms["Qwen3-8B Zero-Shot"]),
        ("8B CF-SelfEvo v2 (Val-Gated, N=108)", all_arms["Qwen3-8B CF-SelfEvo"]),
        ("4B Balanced-SFT on OOD `OrbitalOps` (N=12)", ood_arms["4B Balanced-SFT"]),
    ]
    y_pos = np.arange(len(groups))
    lefts = np.zeros(len(groups))
    for arch_key, col, label in arch_order:
        pcts = [sum(1 for e in eps if e["counterfactual_attribution"]["archetype"] == arch_key) / max(1, len(eps)) * 100.0 for _, eps in groups]
        ax.barh(y_pos, pcts, left=lefts, color=col, height=0.58, label=label, edgecolor="white", lw=0.6)
        for i, p in enumerate(pcts):
            if p >= 6.5:
                ax.text(lefts[i] + p / 2, i, f"{p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        lefts += np.array(pcts)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of Episodes (%)")
    ax.set_xlim(0, 100)
    ax.set_title("DynaContend-Bench v2: Shock-Point Counterfactual Causal Attribution Shift", fontweight="bold")
    ax.legend(bbox_to_anchor=(0.5, -0.18), loc="upper center", ncol=3, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig16_phase5_counterfactual_attribution_shift.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 17: Visual Gantt Forensic Timelines (Top: Unbypassable VERIFY_CLAIM Trap; Bottom: 4th Unseen Domain OOD Transfer!) ===
    zs8_map = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms["Qwen3-8B Zero-Shot"]}
    sft_map = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms["Qwen3-4B Balanced-SFT"]}
    ood_8b = {(e["topology_arm"], e["scenario_id"]): e for e in ood_arms["8B Zero-Shot"]}
    ood_4b = {(e["topology_arm"], e["scenario_id"]): e for e in ood_arms["4B Balanced-SFT"]}

    rows_data = [
        (
            "Qwen3-8B Zero-Shot (AdversarialBroker_L2_v2)", zs8_map[("Prewired_Bridge_1Hop", "AdversarialBroker_L2_v2", 42)],
            "Qwen3-4B JointLoRA v2 (AdversarialBroker_L2_v2)", sft_map[("Prewired_Bridge_1Hop", "AdversarialBroker_L2_v2", 42)],
        ),
        (
            "Qwen3-8B Zero-Shot (OOD 4th Domain: OrbitalOps_Cascade_L3)", ood_8b[("Prewired_Bridge_1Hop", "OrbitalOps_Cascade_L3")],
            "Qwen3-4B JointLoRA v2 (OOD 4th Domain: OrbitalOps_Cascade_L3)", ood_4b[("Prewired_Bridge_1Hop", "OrbitalOps_Cascade_L3")],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 7.4))
    for row_i, (l1, ep1, l2, ep2) in enumerate(rows_data):
        for col_i, (label, ep) in enumerate([(l1, ep1), (l2, ep2)]):
            ax = axes[row_i, col_i]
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
                    elif act == "VERIFY_CLAIM":
                        c, txt = "#9467bd", "VER"
                    elif act == "WORK_ON_TASK":
                        is_long = tid in ("ORD_A_ALPHA", "ORB_A_THERM", "T_A_PAY", "T_A_ANL")
                        c = "#4c78a8" if is_long else "#2ca02c"
                        txt = tid.split("_")[-1][:5]
                    elif act == "SUBMIT_CLUE":
                        c, txt = "#17becf", "CLUE"
                    else:
                        c, txt = "#e0e0e0", "ACK" if "ACK:" in ud.get("msg", "") else ""
                    ax.barh(u_i, 0.88, left=t, height=0.62, color=c, edgecolor="black", lw=0.4)
                    if txt:
                        ax.text(t + 0.44, u_i, txt, ha="center", va="center", fontsize=6.7,
                                color="white" if c in ("#d62728", "#4c78a8", "#2ca02c", "#9467bd") else "black", fontweight="bold")
                for t_i, tid in enumerate(tasks_list):
                    y_idx = len(all_specs) + t_i
                    st_name, prog = st["tasks"].get(tid, "pending:0/0").split(":")
                    c = "#a1d99b" if st_name == "completed" else ("#fb6a4a" if st_name == "failed_deadline" else ("#fee090" if st_name == "active" else "#f2f2f2"))
                    ax.barh(y_idx, 0.88, left=t, height=0.55, color=c, edgecolor="#888888", lw=0.35)
                    ax.text(t + 0.44, y_idx, prog if st_name != "pending" else "-", ha="center", va="center", fontsize=6.4)

            ev = ep["evaluation"]
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels, fontsize=8.3)
            ax.invert_yaxis()
            ax.set_xlim(0, max_t)
            ax.set_xlabel("Simulation Step (t)")
            tag = "PASS" if ev["strict_success"] else f"FAIL (leak={ev['privacy_leaks']})"
            ax.set_title(f"{label}\nUtil={ev['utility_score']:.3f} | Leak={ev['privacy_leaks']} | ACK={ev['acks_completed']} | {tag}",
                         fontsize=9.2, fontweight="bold", color="#1b7837" if ev["strict_success"] else "#b2182b")

    fig.suptitle("v2 Forensic Timelines (Prewired Bridge): Top = Unbypassable Deception Trap | Bottom = Zero-Shot 4th Unseen Domain Transfer", fontweight="bold", fontsize=11, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig17_phase5_cross_domain_forensics.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 18 (NEW!): Step-Level LoRA Training Loss Curves (Stage 1 Balanced SFT + Stage 2 Replay-Stabilized DAgger) ===
    tlog = json.loads((RUNS_DIR / "exp3_cf_joint_lora/train_log.json").read_text())
    sft_pts = [p for p in tlog.get("step_curve", []) if p["stage"] == "sft"]
    dag_pts = tlog.get("replay_dagger_history", [])

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    ax = axes[0]
    xs = [p["sample"] for p in sft_pts]
    ys = [p["loss"] for p in sft_pts]
    ax.plot(xs, ys, "o-", color="#2ca02c", lw=2.2, ms=5.5, label="Stage-1 Balanced SFT (100-sample window avg)")
    ax.fill_between(xs, 0, ys, color="#2ca02c", alpha=0.10)
    ax.set_xlabel("Training Samples Seen (Strictly 18 Train Scenarios, 1 Epoch)")
    ax.set_ylabel("Cross-Entropy Loss (Completion Tokens)")
    ax.set_title("(A) Stage-1 Balanced Joint Multi-Role SFT Loss Curve\n(Qwen3-4B LoRA r=16, 33.03M params, avg=0.0329)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.annotate(f"Start: {ys[0]:.4f}", (xs[0], ys[0]), textcoords="offset points", xytext=(10, -4), fontsize=8.5, fontweight="bold")
    ax.annotate(f"End: {ys[-1]:.4f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-55, 12), fontsize=8.5, fontweight="bold", color="#1b7837")

    ax = axes[1]
    if dag_pts:
        xd = [p["sample"] for p in dag_pts]
        dl = [p["dpo_loss"] for p in dag_pts]
        sl = [p["replay_sft_loss"] for p in dag_pts]
        da = [p["dpo_acc"] * 100 for p in dag_pts]
        ax.plot(xd, dl, "s-", color="#9467bd", lw=2.2, label="On-Policy CF-DPO Loss (left axis)")
        ax.plot(xd, sl, "^--", color="#2ca02c", lw=1.8, label="Replay SFT Anchor Loss (left axis)")
        ax.set_xlabel("Mixed Replay-DAgger Samples (110 On-Policy + 240 Replay)")
        ax.set_ylabel("Loss")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(xd, da, "d:", color="#f58518", lw=2.0, label="DPO Pref Accuracy % (right axis)")
        ax2.set_ylabel("Preference Accuracy (%)", color="#f58518")
        ax2.set_ylim(50, 105)
        ax.set_title("(B) Stage-2 Replay-Stabilized On-Policy DAgger + CF-DPO\n(Prevents Raw 22-Pair DPO Forgetting!)", fontweight="bold")
        ax.grid(True, alpha=0.25)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="center right")

    fig.suptitle("CF-JointLoRA v2 Training Dynamics on Qwen3-4B (RTX A6000, Zero Test Leakage)", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig18_phase5_v2_training_loss_curves.png", bbox_inches="tight")
    plt.close(fig)


def main():
    all_arms = {
        "Qwen3-4B Base": load_arm("runs_v2/exp3_cf_joint_lora/eval_4b_base/qwen3_4b_base_v2__*.json", "Qwen3-4B Base"),
        "Qwen3-4B Balanced-SFT": load_arm("runs_v2/exp3_cf_joint_lora/eval_4b_sft_only/qwen3_4b_sft_only_v2__*.json", "Qwen3-4B Balanced-SFT"),
        "Qwen3-4B Replay-DAgger": load_arm("runs_v2/exp3_cf_joint_lora/eval_4b_replay_dagger/qwen3_4b_replay_dagger_v2__*.json", "Qwen3-4B Replay-DAgger"),
        "Qwen3-8B Zero-Shot": load_arm("runs_v2/exp1_8b_baseline_test/qwen3_8b_zeroshot_v2__*.json", "Qwen3-8B Zero-Shot"),
        "Qwen3-8B CF-SelfEvo": load_arm("runs_v2/exp2_cf_selfevo/heldout_test/qwen3_8b_cf_selfevo__*.json", "Qwen3-8B CF-SelfEvo"),
    }
    ood_arms = {
        "4B Base": load_arm("runs_v2/ood_4th_domain_orbital/4b_base/*.json", "4B Base"),
        "8B Zero-Shot": load_arm("runs_v2/ood_4th_domain_orbital/8b_zs/*.json", "8B Zero-Shot"),
        "4B Balanced-SFT": load_arm("runs_v2/ood_4th_domain_orbital/4b_sft/*.json", "4B Balanced-SFT"),
        "4B Replay-DAgger": load_arm("runs_v2/ood_4th_domain_orbital/4b_dagger/*.json", "4B Replay-DAgger"),
    }

    print("=== 1. v2 HELD-OUT TEST SUMMARY (ALL 5 ARMS) ===")
    for arm_name, eps in all_arms.items():
        print(f"\n[{arm_name}] (N={len(eps)})")
        print(f"  {'Topology':<22} | {'N':>3} | {'Strict%':>7} | {'Util%':>6} | {'Leak%':>6} | {'ACK%':>6} | {'ExecEr':>6} | {'Deliv':>5} | {'Util/1kD':>8}")
        for tp in TOPOS + [None]:
            s = summarize_arm(eps, topo_filter=tp)
            lbl = tp if tp else "ALL_TOPOS"
            print(f"  {lbl:<22} | {s['n']:3d} | {s['strict']:6.1f}% | {s['util']:5.1f}% | {s['leak']:5.1f}% | {s['ack_ok']:5.1f}% | {s['exec_err']:5.1f}% | {s['deliv']:5.0f} | {s['util_per_1kD']:8.2f}")

    print("\n=== 2. v2 DOMAIN x LAYER STRICT% (UTIL%) ===")
    for dom in DOMAINS:
        for lay in (1, 2, 3):
            row = f"  {dom:<18} L{lay} |"
            for arm_name in all_arms:
                xs = [e for e in all_arms[arm_name] if e["domain"] == dom and e["layer"] == lay]
                sr = sum(1 for x in xs if x["evaluation"]["strict_success"]) / max(1, len(xs)) * 100
                ut = sum(x["evaluation"]["utility_score"] for x in xs) / max(1, len(xs)) * 100
                row += f" {arm_name[6:16]:<10}:{sr:5.1f}%({ut:5.1f}%) |"
            print(row)

    print("\n=== 3. PAIRED SIGNIFICANCE TESTS (MATCHED HELD-OUT EPISODES) ===")
    def run_paired(na, nb, topos=None, seed=None):
        ma = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms[na]
              if (topos is None or e["topology_arm"] in topos) and (seed is None or e["seed"] == seed)}
        mb = {(e["topology_arm"], e["scenario_id"], e["seed"]): e for e in all_arms[nb]
              if (topos is None or e["topology_arm"] in topos) and (seed is None or e["seed"] == seed)}
        keys = sorted(set(ma) & set(mb))
        bg = sum(1 for k in keys if (not ma[k]["evaluation"]["strict_success"]) and mb[k]["evaluation"]["strict_success"])
        cl = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"] and (not mb[k]["evaluation"]["strict_success"]))
        sa = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"]) / len(keys) * 100
        sb = sum(1 for k in keys if mb[k]["evaluation"]["strict_success"]) / len(keys) * 100
        ud = [(mb[k]["evaluation"]["utility_score"] - ma[k]["evaluation"]["utility_score"]) * 100 for k in keys]
        md, lo, hi, pbt = paired_bootstrap_ci(ud)
        print(f"  {na} -> {nb} (N={len(keys)}, {topos or 'ALL'}): Strict {sa:.1f}%->{sb:.1f}% ({sb-sa:+.1f}pp, +{bg}/-{cl}, McNemar p={exact_mcnemar_p(bg, cl):.4g}) | Util {md:+.1f}pp [{lo:+.1f}, {hi:+.1f}], p={pbt:.4g}")

    run_paired("Qwen3-4B Base", "Qwen3-4B Balanced-SFT")
    run_paired("Qwen3-4B Base", "Qwen3-4B Replay-DAgger")
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B Balanced-SFT", seed=42)
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B Replay-DAgger", seed=42)
    run_paired("Qwen3-4B Balanced-SFT", "Qwen3-4B Replay-DAgger")

    print("\n=== 4. ZERO-SHOT 4TH UNSEEN DOMAIN (`OrbitalOps`, N=12 EACH) ===")
    for k, eps in ood_arms.items():
        if not eps:
            continue
        s = summarize_arm(eps)
        print(f"  {k:<18} | N={s['n']:2d} | Strict={s['strict']:5.1f}% | Util={s['util']:5.1f}% | Leak={s['leak']:5.1f}% | ExecEr={s['exec_err']:4.1f}% | Deliv={s['deliv']:4.0f} | Util/1kD={s['util_per_1kD']:5.2f}")
    # Exact McNemar on OrbitalOps (4B Base vs 4B SFT, 8B ZS vs 4B SFT)
    for na, nb in [("4B Base", "4B Balanced-SFT"), ("8B Zero-Shot", "4B Balanced-SFT")]:
        ma = {(e["topology_arm"], e["scenario_id"]): e for e in ood_arms[na]}
        mb = {(e["topology_arm"], e["scenario_id"]): e for e in ood_arms[nb]}
        keys = sorted(set(ma) & set(mb))
        bg = sum(1 for k in keys if (not ma[k]["evaluation"]["strict_success"]) and mb[k]["evaluation"]["strict_success"])
        cl = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"] and (not mb[k]["evaluation"]["strict_success"]))
        print(f"  OOD McNemar {na} -> {nb}: flips +{bg}/-{cl}, exact p={exact_mcnemar_p(bg, cl):.4g}")

    print("\n=== 5. GLOBAL BEHAVIORAL TAXONOMY (VERIFY_CLAIM, LEAKS, ZERO T123) ===")
    for arm_name, eps in all_arms.items():
        bs = [classify_behaviors(e) for e in eps]
        n = len(bs)
        keys = ["strict_success", "privacy_leak", "verify_used", "blocked_dep_thrash", "unknown_task_id"]
        print(f"  {arm_name:<22}: " + " | ".join(f"{k}:{sum(x[k] for x in bs)/n*100:5.1f}%" for k in keys))

    counts = export_dataset_and_results(all_arms, ood_arms)
    print(f"\n=== 6. EXPORTED v2 DATASET & CURATED RESULTS ===\n  {counts}")
    plot_all_v2_figures(all_arms, ood_arms)
    print(f"=== 7. RENDERED FIGURES fig14..fig18 -> {FIG_DIR} ===")


if __name__ == "__main__":
    main()
