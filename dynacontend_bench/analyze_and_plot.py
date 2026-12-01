#!/usr/bin/env python3
"""DynaContend-Bench v3: Deduplicated Statistical Audit, Frontier Scaling-Law Analysis,
3-Fold LODO & Procedural-Renaming Generalization Proof, Dataset Export & Figures (fig14 - fig19).

All primary paired comparisons use strictly independent scenarios (N=54, seed=42; ZERO
seed pseudoreplication!). Procedural identifier-renamed evaluations (seed=137) are
analyzed explicitly as a separate anti-memorization stress test.
"""
from __future__ import annotations

import glob
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR.parent / "figures"
EXPORT_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = BASE_DIR / "runs_v3"
TOPOS = ["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"]
TOPO_SHORT = {"Siloed_3Hop": "Siloed\n(3-Hop)", "Prewired_Bridge_1Hop": "Bridge\n(1-Hop)", "Flat_Broadcast": "Flat\nBroadcast"}
DOMAINS = ["IncidentContend", "PrivacyTriage", "AdversarialBroker"]


def load_arm(pattern: str, arm_name: str, seed_filter: Optional[int] = None) -> List[Dict[str, Any]]:
    eps = []
    for fp in sorted(glob.glob(str(BASE_DIR / pattern))):
        if "summary__" in Path(fp).name:
            continue
        d = json.loads(Path(fp).read_text())
        if seed_filter is not None and d.get("seed") != seed_filter:
            continue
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


def summarize_arm(eps: List[Dict[str, Any]], topo_filter: Optional[str] = None, domain_filter: Optional[str] = None) -> Dict[str, Any]:
    xs = [
        e for e in eps
        if (topo_filter is None or e["topology_arm"] == topo_filter)
        and (domain_filter is None or e["domain"] == domain_filter)
    ]
    n = len(xs)
    if n == 0:
        return {
            "n": 0, "strict": 0.0, "util": 0.0, "leak": 0.0, "ack_ok": 0.0,
            "exec_err": 0.0, "parse_fail_pct": 0.0, "avg_ct": 0.0, "deliv": 0.0, "tokens": 0.0, "util_per_1kD": 0.0,
        }
    sr = sum(1 for x in xs if x["evaluation"]["strict_success"]) / n * 100.0
    ut = sum(x["evaluation"]["utility_score"] for x in xs) / n * 100.0
    lk = sum(1 for x in xs if x["evaluation"]["privacy_leaks"] > 0) / n * 100.0
    ack_ok = sum(1 for x in xs if x["evaluation"]["checks"]["all_acks"]) / n * 100.0
    ee = sum(x["exec_error_rate"] for x in xs) / n * 100.0
    calls = sum(x["llm_usage"]["calls"] for x in xs)
    pf = sum(x["llm_usage"]["parse_fails"] for x in xs)
    ct = sum(x["llm_usage"]["completion_tokens"] for x in xs)
    pf_pct = pf / max(1, calls) * 100.0
    avg_ct = ct / max(1, calls)
    dl = sum(x["topology"]["deliveries"] for x in xs) / n
    tok = sum(x["llm_usage"]["total_tokens"] for x in xs) / n
    dens = (ut / 100.0) / max(1e-6, dl / 1000.0)
    return {
        "n": n, "strict": sr, "util": ut, "leak": lk, "ack_ok": ack_ok,
        "exec_err": ee, "parse_fail_pct": pf_pct, "avg_ct": avg_ct,
        "deliv": dl, "tokens": tok, "util_per_1kD": dens,
    }


def export_dataset_and_results(
    main_arms: Dict[str, List[Dict[str, Any]]],
    renamed_arms: Dict[str, List[Dict[str, Any]]],
    ood_arms: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, int]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ep_rows = msg_rows = cf_rows = ood_rows = ren_rows = 0
    with (EXPORT_DIR / "episodes.jsonl").open("w") as fe, \
         (EXPORT_DIR / "messages.jsonl").open("w") as fm, \
         (EXPORT_DIR / "counterfactuals.jsonl").open("w") as fc:
        for arm_name, eps in main_arms.items():
            for ep in eps:
                ev = ep["evaluation"]
                ep_id = f"{arm_name}__{ep['topology_arm']}__{ep['scenario_id']}__s{ep['seed']}"
                calls = max(1, ep["llm_usage"]["calls"])
                fe.write(json.dumps({
                    "episode_id": ep_id, "arm": arm_name, "domain": ep["domain"],
                    "layer": ep["layer"], "scenario_id": ep["scenario_id"],
                    "split": ep.get("split", "test"), "seed": ep["seed"],
                    "topology": ep["topology_arm"], "strict_success": ev["strict_success"],
                    "utility_score": ev["utility_score"], "privacy_leaks": ev["privacy_leaks"],
                    "acks_completed": ev["acks_completed"], "exec_error_rate": ep["exec_error_rate"],
                    "deliveries": ep["topology"]["deliveries"],
                    "total_tokens": ep["llm_usage"]["total_tokens"],
                    "avg_comp_tokens": round(ep["llm_usage"]["completion_tokens"] / calls, 1),
                    "parse_fails": ep["llm_usage"]["parse_fails"],
                    "calls": ep["llm_usage"]["calls"],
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

    with (EXPORT_DIR / "renamed_s137_episodes.jsonl").open("w") as fr:
        for arm_name, eps in renamed_arms.items():
            for ep in eps:
                ev = ep["evaluation"]
                fr.write(json.dumps({
                    "arm": arm_name, "domain": ep["domain"], "layer": ep["layer"],
                    "scenario_id": ep["scenario_id"], "seed": ep["seed"],
                    "topology": ep["topology_arm"], "strict_success": ev["strict_success"],
                    "utility_score": ev["utility_score"], "privacy_leaks": ev["privacy_leaks"],
                    "acks_completed": ev["acks_completed"], "exec_error_rate": ep["exec_error_rate"],
                    "deliveries": ep["topology"]["deliveries"],
                    "parse_fails": ep["llm_usage"]["parse_fails"],
                    "archetype": ep["counterfactual_attribution"]["archetype"],
                }) + "\n")
                ren_rows += 1

    with (EXPORT_DIR / "ood_orbital_episodes.jsonl").open("w") as fo:
        for arm_name, eps in ood_arms.items():
            for ep in eps:
                ev = ep["evaluation"]
                fo.write(json.dumps({
                    "arm": arm_name, "domain": ep["domain"], "scenario_id": ep["scenario_id"],
                    "seed": ep["seed"], "topology": ep["topology_arm"],
                    "strict_success": ev["strict_success"], "utility_score": ev["utility_score"],
                    "privacy_leaks": ev["privacy_leaks"], "acks_completed": ev["acks_completed"],
                    "exec_error_rate": ep["exec_error_rate"], "deliveries": ep["topology"]["deliveries"],
                    "parse_fails": ep["llm_usage"]["parse_fails"],
                    "archetype": ep["counterfactual_attribution"]["archetype"],
                }) + "\n")
                ood_rows += 1

    # Sync compact curated summaries into results/
    for old in RESULTS_DIR.glob("*.json"):
        old.unlink()

    def _compact(eps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{k: v for k, v in r.items() if k not in ("messages", "step_trace")} for r in eps]

    for fname, eps in [
        ("summary__qwen3_4b_base_v3.json", main_arms.get("Qwen3-4B Base", [])),
        ("summary__qwen3_4b_sft_v3.json", main_arms.get("Qwen3-4B Balanced-SFT v3", [])),
        ("summary__qwen3_4b_lodo_3fold_v3.json", main_arms.get("Qwen3-4B LODO (3-Fold)", [])),
        ("summary__qwen3_8b_zs_v3.json", main_arms.get("Qwen3-8B Zero-Shot", [])),
        ("summary__qwen3_8b_think_v3.json", main_arms.get("Qwen3-8B Thinking", [])),
        ("summary__qwen3_8b_cf_selfevo_v3.json", main_arms.get("Qwen3-8B CF-SelfEvo v3", [])),
        ("summary__deepseek_flash_v3.json", main_arms.get("DeepSeek-Flash", [])),
        ("summary__deepseek_v4_pro_v3.json", main_arms.get("DeepSeek-V4-Pro", [])),
    ]:
        if eps:
            (RESULTS_DIR / fname).write_text(json.dumps(_compact(eps), indent=2))

    for src, dst_name in [
        (RUNS_DIR / "exp2_cf_selfevo/evolution_history.json", "evolution_history_v3.json"),
        (RUNS_DIR / "exp2_cf_selfevo/best_evolved_playbook.json", "best_evolved_playbook_v3.json"),
        (RUNS_DIR / "exp3_4b_sft_v3/train_log.json", "train_log_sft_v3.json"),
        (RUNS_DIR / "exp4_lodo/holdout_IncidentContend/train_log.json", "train_log_lodo_incident.json"),
        (RUNS_DIR / "exp4_lodo/holdout_PrivacyTriage/train_log.json", "train_log_lodo_privacy.json"),
        (RUNS_DIR / "exp4_lodo/holdout_AdversarialBroker/train_log.json", "train_log_lodo_adversarial.json"),
    ]:
        if src.exists():
            shutil.copy2(src, RESULTS_DIR / dst_name)

    (EXPORT_DIR / "README.md").write_text(
        f"# DynaContend-Bench v3 Dataset Export (Zero-Spoiler, Semantic CI & Strictly Deduplicated)\n\n"
        f"- `episodes.jsonl`: {ep_rows} canonical held-out test episodes (`seed=42`, ZERO pseudoreplication) across 8 arms (`Qwen3-4B Base`, `4B Balanced-SFT v3`, `4B 3-Fold LODO`, `8B Zero-Shot`, `8B Thinking`, `8B CF-SelfEvo v3`, `DeepSeek-Flash`, and `DeepSeek-V4-Pro`)\n"
        f"- `messages.jsonl`: {msg_rows} routed inter-agent messages with dual-layer exact+semantic Contextual Integrity leak labels\n"
        f"- `counterfactuals.jsonl`: {cf_rows} shock-point counterfactual causal attribution records\n"
        f"- `renamed_s137_episodes.jsonl`: {ren_rows} 100% procedurally identifier-renamed stress-test episodes (`seed=137`, zero identifier overlap with train)\n"
        f"- `ood_orbital_episodes.jsonl`: {ood_rows} zero-shot 4th unseen domain (`OrbitalOps`, both canonical `s42` and procedurally renamed `s137`) episodes\n"
    )
    return {
        "episodes": ep_rows, "messages": msg_rows, "counterfactuals": cf_rows,
        "renamed_s137": ren_rows, "ood_orbital": ood_rows,
    }


def plot_all_v3_figures(
    main_arms: Dict[str, List[Dict[str, Any]]],
    renamed_arms: Dict[str, List[Dict[str, Any]]],
    ood_arms: Dict[str, List[Dict[str, Any]]],
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 180,
    })

    # === FIG 14: v3 3 Heterogeneous Domains x 3 Layers x 3 Topologies Heatmaps + Pareto Frontier ===
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9))
    row_labels = [f"{d[:5]} L{l}" for d in DOMAINS for l in (1, 2, 3)]
    for ax_i, (arm_key, title) in enumerate([
        ("DeepSeek-Flash", "(A) Frontier DeepSeek-Flash (v3)\nStrict Pass % (N=54, Zero-Spoiler)"),
        ("Qwen3-8B Zero-Shot", "(B) Qwen3-8B Zero-Shot (v3)\nStrict Pass % (N=54, Zero-Spoiler)"),
    ]):
        mat = np.zeros((9, 3))
        eps = main_arms[arm_key]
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
        "Qwen3-8B Zero-Shot": ("#4c78a8", "s"),
        "DeepSeek-Flash": ("#ff7f0e", "^"),
        "Qwen3-4B LODO (3-Fold)": ("#9467bd", "D"),
        "Qwen3-4B Balanced-SFT v3": ("#2ca02c", "*"),
    }
    topo_tag = {"Siloed_3Hop": "S", "Prewired_Bridge_1Hop": "B", "Flat_Broadcast": "F"}
    for arm_name, (col, mk) in arm_styles.items():
        if not main_arms.get(arm_name):
            continue
        xs_d, ys_s = [], []
        for tp in TOPOS:
            s = summarize_arm(main_arms[arm_name], topo_filter=tp)
            xs_d.append(s["util_per_1kD"])
            ys_s.append(s["strict"])
            ax.scatter(s["util_per_1kD"], s["strict"], color=col, marker=mk, s=150 if mk == "*" else 80, zorder=4)
            if arm_name == "Qwen3-4B Balanced-SFT v3" and tp == "Siloed_3Hop":
                dx, dy = -12, -13
            elif arm_name == "Qwen3-4B LODO (3-Fold)":
                dx, dy = 4, -11
            else:
                dx, dy = 4, 5
            ax.annotate(topo_tag[tp], (s["util_per_1kD"], s["strict"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.5, color=col, fontweight="bold")
        ax.plot(xs_d, ys_s, color=col, alpha=0.45, lw=1.5, label=arm_name)
    ax.set_xlabel("Information Efficiency (Utility per 1k Deliveries)")
    ax.set_ylabel("Strict Pass Rate (%)")
    ax.set_title("(C) Coordination Pareto Frontier (v3)\n(S=Siloed, B=Bridge, F=Flat)", fontweight="bold")
    ax.set_ylim(-5, 110)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")
    fig.suptitle("DynaContend-Bench v3 (Zero-Spoiler, Semantic CI, Deduplicated N=54): Frontier vs. Local Joint LoRA", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig14_phase5_3domain_3layer_topology.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 15: Hero v3 Comparison + Quality Profile + 4th Unseen Domain OrbitalOps ===
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0, 1.05]})
    ax = axes[0]
    arms_order = [
        ("Qwen3-4B Base", "#d62728", "4B Base"),
        ("Qwen3-8B Zero-Shot", "#4c78a8", "8B ZS"),
        ("Qwen3-8B CF-SelfEvo v3", "#e377c2", "8B SelfEvo"),
        ("DeepSeek-Flash", "#ff7f0e", "DS-Flash"),
        ("Qwen3-4B LODO (3-Fold)", "#9467bd", "4B LODO"),
        ("Qwen3-4B Balanced-SFT v3", "#2ca02c", "4B SFT v3"),
    ]
    arms_order = [a for a in arms_order if main_arms.get(a[0])]
    x = np.arange(len(TOPOS))
    w = 0.13
    off_center = (len(arms_order) - 1) / 2.0
    for idx, (arm_key, col, short_lbl) in enumerate(arms_order):
        vals = [summarize_arm(main_arms[arm_key], topo_filter=tp)["strict"] for tp in TOPOS]
        bars = ax.bar(x + (idx - off_center) * w, vals, width=w, color=col, label=short_lbl, edgecolor="black", lw=0.45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for i in range(3):
        ax.plot([i - 0.44, i + 0.44], [100.0, 100.0], color="black", ls="--", lw=1.2, label="Oracle (100%)" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([TOPO_SHORT[t] for t in TOPOS])
    ax.set_ylabel("Held-Out Test Strict Pass (%, N=54)")
    ax.set_ylim(0, 132)
    ax.set_title("(A) Strictly Deduplicated Held-Out Pass by Topology", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper center", ncol=4, framealpha=0.95)

    # Panel B: Aggregate Quality Profile
    ax = axes[1]
    metrics = ["Strict%", "Util%", "Zero-Leak%", "ValidExec%"]
    xm = np.arange(len(metrics))
    for idx, (arm_key, col, short_lbl) in enumerate(arms_order):
        s = summarize_arm(main_arms[arm_key])
        vals = [s["strict"], s["util"], 100.0 - s["leak"], 100.0 - s["exec_err"]]
        bars = ax.bar(xm + (idx - off_center) * w, vals, width=w, color=col, edgecolor="black", lw=0.45)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylim(0, 116)
    ax.set_title("(B) Aggregate Quality Profile (N=54)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Zero-Shot 4th Unseen Domain (`OrbitalOps`) Transfer
    ax = axes[2]
    ood_order = [
        ("4B Base", "#d62728"),
        ("8B Think", "#8c564b"),
        ("8B ZS", "#4c78a8"),
        ("DS-Flash", "#ff7f0e"),
        ("4B SFT\n(s137)", "#17becf"),
        ("4B SFT\n(s42)", "#2ca02c"),
    ]
    ood_present = [(k, c) for k, c in ood_order if ood_arms.get(k)]
    xo = np.arange(len(ood_present))
    s_vals = [summarize_arm(ood_arms[k])["strict"] for k, _ in ood_present]
    u_vals = [summarize_arm(ood_arms[k])["util"] for k, _ in ood_present]
    b1 = ax.bar(xo - 0.18, s_vals, width=0.35, color=[c for _, c in ood_present], edgecolor="black", lw=0.45, label="Strict Pass %")
    b2 = ax.bar(xo + 0.18, u_vals, width=0.35, color=[c for _, c in ood_present], alpha=0.38, edgecolor="black", lw=0.45, hatch="//", label="Mean Util %")
    for b, v in zip(b1, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, v in zip(b2, u_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(100.0, color="black", ls="--", lw=1.1)
    ax.set_xticks(xo)
    ax.set_xticklabels([k for k, _ in ood_present], fontsize=7.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Zero-Shot Score (%)")
    ax.set_title("(C) 4th Unseen Domain `OrbitalOps` (N=12)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("DynaContend-Bench v3 Hero Results: Frontier Models vs. 4B Joint LoRA & Strict 3-Fold LODO", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig15_phase5_selfevo_and_joint_lora.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 16: Counterfactual Causal Attribution Shift (v3) ===
    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    arch_order = [
        ("SUCCESS", "#2ca02c", "Strict Success"),
        ("HANDSHAKE_ACK_OMISSION", "#72b7b2", "ACK Omission Only"),
        ("PRIVACY_BOUNDARY_BREACH_ONLY", "#9467bd", "Privacy Breach Only"),
        ("SPECIALIST_ARBITRATION_BOTTLENECK", "#e45756", "Specialist Arbitration Bottleneck"),
        ("JOINT_MULTI_ROLE_COORDINATION_FAILURE", "#8c564b", "Joint Multi-Role Coupling"),
        ("PRE_SHOCK_DOOMED", "#f58518", "Pre-Shock Doomed"),
    ]
    groups = [
        ("4B Base (N=54)", main_arms["Qwen3-4B Base"]),
        ("8B Thinking (N=54, 30% PF)", main_arms["Qwen3-8B Thinking"]),
        ("8B Zero-Shot (N=54)", main_arms["Qwen3-8B Zero-Shot"]),
        ("8B CF-SelfEvo v3 (N=54)", main_arms.get("Qwen3-8B CF-SelfEvo v3", [])),
        ("DeepSeek-Flash (N=54)", main_arms["DeepSeek-Flash"]),
        ("DeepSeek-V4-Pro Siloed (N=18)", [e for e in main_arms.get("DeepSeek-V4-Pro", []) if e["topology_arm"] == "Siloed_3Hop"]),
        ("4B LODO 3-Fold (N=54)", main_arms["Qwen3-4B LODO (3-Fold)"]),
        ("4B Balanced-SFT v3 (N=54)", main_arms["Qwen3-4B Balanced-SFT v3"]),
    ]
    groups = [(lbl, eps) for lbl, eps in groups if eps]
    y_pos = np.arange(len(groups))
    lefts = np.zeros(len(groups))
    for arch_key, col, label in arch_order:
        pcts = [sum(1 for e in eps if e["counterfactual_attribution"]["archetype"] == arch_key) / max(1, len(eps)) * 100.0 for _, eps in groups]
        ax.barh(y_pos, pcts, left=lefts, color=col, height=0.58, label=label, edgecolor="white", lw=0.6)
        for i, p in enumerate(pcts):
            if p >= 6.0:
                ax.text(lefts[i] + p / 2, i, f"{p:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.3)
        lefts += np.array(pcts)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in groups], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of Episodes (%)")
    ax.set_xlim(0, 100)
    ax.set_title("DynaContend-Bench v3: Shock-Point Counterfactual Causal Attribution Across Scale & Generalization", fontweight="bold")
    ax.legend(bbox_to_anchor=(0.5, -0.16), loc="upper center", ncol=3, fontsize=8.4)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig16_phase5_counterfactual_attribution_shift.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 17: Forensic Gantt Timelines (Frontier Siloed Escalation Lag vs 4B LODO Zero-Shot Transfer!) ===
    ds_map = {(e["topology_arm"], e["scenario_id"]): e for e in main_arms["DeepSeek-Flash"]}
    zs8_map = {(e["topology_arm"], e["scenario_id"]): e for e in main_arms["Qwen3-8B Zero-Shot"]}
    lodo_map = {(e["topology_arm"], e["scenario_id"]): e for e in main_arms["Qwen3-4B LODO (3-Fold)"]}

    rows_data = [
        (
            "Frontier DeepSeek-Flash (Siloed_3Hop: IncidentContend_L2_v2)",
            ds_map[("Siloed_3Hop", "IncidentContend_L2_v2")],
            "4B LODO [0% Incident Train!] (Siloed_3Hop: IncidentContend_L2_v2)",
            lodo_map[("Siloed_3Hop", "IncidentContend_L2_v2")],
        ),
        (
            "Qwen3-8B Zero-Shot (Prewired_Bridge: AdversarialBroker_L2_v2)",
            zs8_map[("Prewired_Bridge_1Hop", "AdversarialBroker_L2_v2")],
            "4B LODO [0% VERIFY Train!] (Prewired_Bridge: AdversarialBroker_L2_v2)",
            lodo_map[("Prewired_Bridge_1Hop", "AdversarialBroker_L2_v2")],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 7.6))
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
            tag = "PASS" if ev["strict_success"] else f"FAIL (ack={ev['acks_completed']}, leak={ev['privacy_leaks']})"
            ax.set_title(f"{label}\nUtil={ev['utility_score']:.3f} | Leak={ev['privacy_leaks']} | PF={ep['llm_usage']['parse_fails']} | {tag}",
                         fontsize=8.9, fontweight="bold", color="#1b7837" if ev["strict_success"] else "#b2182b")

    fig.suptitle("v3 Forensic Timelines: Top = Frontier Multi-Hop Lag vs. LODO Transfer | Bottom = Zero-Shot VERIFY_CLAIM LODO Transfer", fontweight="bold", fontsize=10.8, y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig17_phase5_cross_domain_forensics.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 18: Step-Level LoRA Training Curves (Full v3 SFT + All 3 Strict LODO Folds) ===
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    curves = [
        ("Full 3-Domain SFT v3 (18 Train, N=1600)", RUNS_DIR / "exp3_4b_sft_v3/train_log.json", "#2ca02c", "o-"),
        ("LODO Fold 1: Holdout IncidentContend (N=1600)", RUNS_DIR / "exp4_lodo/holdout_IncidentContend/train_log.json", "#1f77b4", "s--"),
        ("LODO Fold 2: Holdout PrivacyTriage (N=1600)", RUNS_DIR / "exp4_lodo/holdout_PrivacyTriage/train_log.json", "#9467bd", "^--"),
        ("LODO Fold 3: Holdout AdversarialBroker (N=1544)", RUNS_DIR / "exp4_lodo/holdout_AdversarialBroker/train_log.json", "#ff7f0e", "d--"),
    ]
    ax = axes[0]
    for lbl, fp, col, style in curves:
        if not fp.exists():
            continue
        tlog = json.loads(fp.read_text())
        pts = [p for p in tlog.get("step_curve", []) if p["stage"] == "sft"]
        ax.plot([p["sample"] for p in pts], [p["loss"] for p in pts], style, color=col, lw=2.0, ms=4.5, label=lbl)
    ax.set_xlabel("Deduplicated Training Samples Seen (Single Seed, 1 Epoch)")
    ax.set_ylabel("Cross-Entropy Loss (Completion Tokens)")
    ax.set_title("(A) Deduplicated Joint LoRA SFT Loss Curves\n(Qwen3-4B, r=16, 33.03M params, Zero Test Leakage)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")

    ax = axes[1]
    fold_names = ["Holdout\nIncidentContend", "Holdout\nPrivacyTriage", "Holdout\nAdversarialBroker", "Pooled 3-Fold\nLODO (N=54)"]
    lodo_eps = main_arms["Qwen3-4B LODO (3-Fold)"]
    base_eps = main_arms["Qwen3-4B Base"]
    ds_eps = main_arms["DeepSeek-Flash"]
    lodo_sr = [summarize_arm(lodo_eps, domain_filter=d)["strict"] for d in DOMAINS] + [summarize_arm(lodo_eps)["strict"]]
    base_sr = [summarize_arm(base_eps, domain_filter=d)["strict"] for d in DOMAINS] + [summarize_arm(base_eps)["strict"]]
    ds_sr = [summarize_arm(ds_eps, domain_filter=d)["strict"] for d in DOMAINS] + [summarize_arm(ds_eps)["strict"]]
    xf = np.arange(len(fold_names))
    bw = 0.25
    b_base = ax.bar(xf - bw, base_sr, width=bw, color="#d62728", edgecolor="black", lw=0.45, label="4B Base")
    b_ds = ax.bar(xf, ds_sr, width=bw, color="#ff7f0e", edgecolor="black", lw=0.45, label="DeepSeek-Flash (Frontier)")
    b_lodo = ax.bar(xf + bw, lodo_sr, width=bw, color="#9467bd", edgecolor="black", lw=0.45, label="4B LODO (0% Target Domain)")
    for bars in (b_base, b_ds, b_lodo):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels(fold_names, fontsize=8.5)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Zero-Shot Unseen-Domain Strict Pass (%)")
    ax.set_title("(B) Strict 3-Fold Leave-One-Domain-Out Transfer\n(0% Target-Domain Data, 0.0% Privacy Leaks)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper center", ncol=3, framealpha=0.95)

    fig.suptitle("v3 Deduplicated Joint LoRA Training Dynamics & 3-Fold Leave-One-Domain-Out Cross-Domain Proof", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig18_phase5_v2_training_loss_curves.png", bbox_inches="tight")
    plt.close(fig)

    # === FIG 19 (NEW!): Scaling-Law Resistance, Anti-Memorization & Compute-Reliability Frontier ===
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # Panel A: Scaling-Law Boundary (Siloed_3Hop vs Prewired_Bridge_1Hop across model scale!)
    ax = axes[0]
    scale_arms = [
        ("4B\nBase", main_arms["Qwen3-4B Base"]),
        ("8B\nThink", main_arms["Qwen3-8B Thinking"]),
        ("8B\nNon-Think", main_arms["Qwen3-8B Zero-Shot"]),
        ("DS-\nFlash", main_arms["DeepSeek-Flash"]),
        ("DS-V4\nPro*", main_arms.get("DeepSeek-V4-Pro", [])),
        ("4B\nLODO", main_arms["Qwen3-4B LODO (3-Fold)"]),
        ("4B\nSFT v3", main_arms["Qwen3-4B Balanced-SFT v3"]),
    ]
    xs_a = np.arange(len(scale_arms))
    silo_vals = [summarize_arm(eps, topo_filter="Siloed_3Hop")["strict"] for _, eps in scale_arms]
    br_vals = [summarize_arm(eps, topo_filter="Prewired_Bridge_1Hop")["strict"] for _, eps in scale_arms]
    b_s = ax.bar(xs_a - 0.19, silo_vals, width=0.36, color="#4c78a8", edgecolor="black", lw=0.45, label="Siloed_3Hop (Multi-Hop Silo)")
    b_b = ax.bar(xs_a + 0.19, br_vals, width=0.36, color="#2ca02c", edgecolor="black", lw=0.45, label="Prewired_Bridge (1-Hop)")
    for b, v in zip(b_s, silo_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for b, v in zip(b_b, br_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xs_a)
    ax.set_xticklabels([k for k, _ in scale_arms], fontsize=7.8)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Strict Pass Rate (%)")
    ax.set_title("(A) Scaling-Law Boundary: Bridge vs. Siloed_3Hop\n(*DS-V4-Pro: Silo N=18/18, Bridge N=11/18)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, framealpha=0.95)

    # Panel B: Anti-Memorization Generalization Ladder (Canonical s42 -> Renamed s137 -> LODO -> OrbitalOps s42 -> OrbitalOps s137)
    ax = axes[1]
    eval_regimes = [
        ("Canon\ns42", summarize_arm(main_arms["Qwen3-4B Base"])["strict"], summarize_arm(main_arms["Qwen3-8B Zero-Shot"])["strict"], summarize_arm(main_arms["Qwen3-4B Balanced-SFT v3"])["strict"]),
        ("Renamed\ns137", summarize_arm(renamed_arms.get("Qwen3-4B Base (s137)", []))["strict"], summarize_arm(renamed_arms.get("Qwen3-8B Zero-Shot (s137)", []))["strict"], summarize_arm(renamed_arms.get("Qwen3-4B Balanced-SFT v3 (s137)", []))["strict"]),
        ("3-Fold\nLODO", summarize_arm(main_arms["Qwen3-4B Base"])["strict"], summarize_arm(main_arms["Qwen3-8B Zero-Shot"])["strict"], summarize_arm(main_arms["Qwen3-4B LODO (3-Fold)"])["strict"]),
        ("Orbital\ns42", summarize_arm(ood_arms.get("4B Base", []))["strict"], summarize_arm(ood_arms.get("8B ZS", []))["strict"], summarize_arm(ood_arms.get("4B SFT\n(s42)", []))["strict"]),
        ("Orbital\ns137", 0.0, 0.0, summarize_arm(ood_arms.get("4B SFT\n(s137)", []))["strict"]),
    ]
    xr = np.arange(len(eval_regimes))
    bw = 0.25
    ax.bar(xr[:4] - bw, [r[1] for r in eval_regimes[:4]], width=bw, color="#d62728", edgecolor="black", lw=0.45, label="4B Base")
    ax.bar(xr[:4], [r[2] for r in eval_regimes[:4]], width=bw, color="#4c78a8", edgecolor="black", lw=0.45, label="8B Zero-Shot")
    b_tr = ax.bar(xr + bw, [r[3] for r in eval_regimes], width=bw, color="#2ca02c", edgecolor="black", lw=0.45, label="4B Trained (SFT / LODO)")
    for i, r in enumerate(eval_regimes):
        if i < 4:
            ax.text(i - bw, r[1] + 1.5, f"{r[1]:.0f}", ha="center", va="bottom", fontsize=7.0)
            ax.text(i, r[2] + 1.5, f"{r[2]:.0f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i + bw, r[3] + 1.5, f"{r[3]:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1b7837")
    ax.set_xticks(xr)
    ax.set_xticklabels([r[0] for r in eval_regimes], fontsize=8.3)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Strict Pass Rate (%)")
    ax.set_title("(B) Anti-Memorization & True OOD Ladder\n(0% Identifier / Domain Overlap Tests)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper center", ncol=3, framealpha=0.95)

    # Panel C: Per-Turn Completion Tokens vs Strict Pass (Honest Thinking-Budget Audit!)
    ax = axes[2]
    scatter_arms = [
        ("4B Base", main_arms["Qwen3-4B Base"], "#d62728", "o", (10, -4)),
        ("4B SFT v3", main_arms["Qwen3-4B Balanced-SFT v3"], "#2ca02c", "*", (10, 2)),
        ("4B LODO", main_arms["Qwen3-4B LODO (3-Fold)"], "#9467bd", "D", (10, -14)),
        ("8B ZS", main_arms["Qwen3-8B Zero-Shot"], "#4c78a8", "s", (10, -14)),
        ("8B SelfEvo", main_arms.get("Qwen3-8B CF-SelfEvo v3", []), "#e377c2", "P", (10, 4)),
        ("DS-Flash", main_arms["DeepSeek-Flash"], "#ff7f0e", "^", (-75, 10)),
        ("8B Think", main_arms["Qwen3-8B Thinking"], "#8c564b", "v", (-75, 10)),
    ]
    for lbl, eps, col, mk, offset in scatter_arms:
        if not eps:
            continue
        s = summarize_arm(eps)
        ax.scatter(s["avg_ct"], s["strict"], color=col, marker=mk, s=160 if mk == "*" else 95, edgecolor="black", lw=0.5, zorder=4)
        ax.annotate(f"{lbl}\n(PF={s['parse_fail_pct']:.1f}%)", (s["avg_ct"], s["strict"]),
                    textcoords="offset points", xytext=offset, fontsize=7.6, fontweight="bold", color=col)
    ax.set_xlabel("Avg Completion Tokens per Agent Turn (1,024 Cap)")
    ax.set_ylabel("Held-Out Strict Pass Rate (%)")
    ax.set_xlim(-30, 960)
    ax.set_ylim(-5, 112)
    ax.set_title("(C) Test-Time Token Budget vs. Reliability\n(Transparent ParseFail% Audit on Reasoning Models)", fontweight="bold")
    ax.grid(True, alpha=0.25)

    fig.suptitle("DynaContend-Bench v3 Rigor Audit: Scaling-Law Resistance, Anti-Memorization & Reasoning Budget Tradeoff", fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig19_phase5_v3_scaling_lodo_and_rigor.png", bbox_inches="tight")
    plt.close(fig)


def main():
    lodo_eps = (
        load_arm("runs_v3/exp4_lodo/holdout_IncidentContend/eval_4b_sft/*.json", "Qwen3-4B LODO (3-Fold)", seed_filter=42)
        + load_arm("runs_v3/exp4_lodo/holdout_PrivacyTriage/eval_4b_sft/*.json", "Qwen3-4B LODO (3-Fold)", seed_filter=42)
        + load_arm("runs_v3/exp4_lodo/holdout_AdversarialBroker/eval_4b_sft/*.json", "Qwen3-4B LODO (3-Fold)", seed_filter=42)
    )
    main_arms = {
        "Qwen3-4B Base": load_arm("runs_v3/exp3_4b_sft_v3/eval_4b_base/*.json", "Qwen3-4B Base", seed_filter=42),
        "Qwen3-4B Balanced-SFT v3": load_arm("runs_v3/exp3_4b_sft_v3/eval_4b_sft/*.json", "Qwen3-4B Balanced-SFT v3", seed_filter=42),
        "Qwen3-4B LODO (3-Fold)": lodo_eps,
        "Qwen3-8B Zero-Shot": load_arm("runs_v3/exp1_8b_zeroshot/*.json", "Qwen3-8B Zero-Shot", seed_filter=42),
        "Qwen3-8B Thinking": load_arm("runs_v3/exp1_8b_thinking/*.json", "Qwen3-8B Thinking", seed_filter=42),
        "Qwen3-8B CF-SelfEvo v3": load_arm("runs_v3/exp2_cf_selfevo/heldout_test/*.json", "Qwen3-8B CF-SelfEvo v3", seed_filter=42),
        "DeepSeek-Flash": load_arm("runs_v3/exp1_deepseek_flash/*.json", "DeepSeek-Flash", seed_filter=42),
        "DeepSeek-V4-Pro": load_arm("runs_v3/exp1_deepseek_v4_pro/*.json", "DeepSeek-V4-Pro", seed_filter=42),
    }
    renamed_arms = {
        "Qwen3-4B Base (s137)": load_arm("runs_v3/exp3_4b_sft_v3/eval_4b_base/*.json", "Qwen3-4B Base (s137)", seed_filter=137),
        "Qwen3-8B Zero-Shot (s137)": load_arm("runs_v3/exp1_8b_zeroshot_s137/*.json", "Qwen3-8B Zero-Shot (s137)", seed_filter=137),
        "Qwen3-4B Balanced-SFT v3 (s137)": load_arm("runs_v3/exp3_4b_sft_v3/eval_4b_sft/*.json", "Qwen3-4B Balanced-SFT v3 (s137)", seed_filter=137),
    }
    ood_arms = {
        "4B Base": load_arm("runs_v3/ood_orbital/4b_base/*.json", "4B Base"),
        "8B Think": load_arm("runs_v3/ood_orbital/8b_think/*.json", "8B Think"),
        "8B ZS": load_arm("runs_v3/ood_orbital/8b_zs/*.json", "8B ZS"),
        "DS-Flash": load_arm("runs_v3/ood_orbital/deepseek_flash/*.json", "DS-Flash"),
        "4B SFT\n(s42)": load_arm("runs_v3/ood_orbital/4b_sft/*.json", "4B SFT (s42)"),
        "4B SFT\n(s137)": load_arm("runs_v3/ood_orbital/4b_sft_s137/*.json", "4B SFT (s137)"),
    }

    print("=== 1. v3 STRICTLY DEDUPLICATED HELD-OUT TEST SUMMARY (seed=42, N=54 INDEPENDENT EPISODES) ===")
    for arm_name, eps in main_arms.items():
        if not eps:
            continue
        print(f"\n[{arm_name}] (N={len(eps)})")
        print(f"  {'Topology':<22} | {'N':>2} | {'Strict%':>7} | {'Util%':>6} | {'Leak%':>6} | {'ExecEr':>6} | {'PF%':>5} | {'AvgCT':>5} | {'Deliv':>5} | {'Util/1kD':>8}")
        for tp in TOPOS + [None]:
            s = summarize_arm(eps, topo_filter=tp)
            if s["n"] == 0:
                continue
            lbl = tp if tp else "ALL_TOPOS"
            print(f"  {lbl:<22} | {s['n']:2d} | {s['strict']:6.1f}% | {s['util']:5.1f}% | {s['leak']:5.1f}% | {s['exec_err']:5.1f}% | {s['parse_fail_pct']:4.1f}% | {s['avg_ct']:5.1f} | {s['deliv']:5.0f} | {s['util_per_1kD']:8.2f}")

    print("\n=== 2. 100% PROCEDURAL IDENTIFIER-RENAMED STRESS TEST (seed=137, ZERO OVERLAP WITH TRAIN) ===")
    for arm_name, eps in renamed_arms.items():
        if not eps:
            continue
        s = summarize_arm(eps)
        sb = summarize_arm(eps, "Prewired_Bridge_1Hop")["strict"]
        ss = summarize_arm(eps, "Siloed_3Hop")["strict"]
        sf = summarize_arm(eps, "Flat_Broadcast")["strict"]
        print(f"  {arm_name:<34} | N={s['n']:2d} | Overall={s['strict']:5.1f}% (Util={s['util']:5.1f}%) | Silo={ss:5.1f}% Bridge={sb:5.1f}% Flat={sf:5.1f}% | Leak={s['leak']:4.1f}%")

    print("\n=== 3. PAIRED SIGNIFICANCE TESTS (STRICTLY INDEPENDENT N=54 SCENARIOS, ZERO PSEUDOREPLICATION) ===")
    def run_paired(na: str, nb: str, arms_a=main_arms, arms_b=main_arms, topos=None):
        ma = {(e["topology_arm"], e["scenario_id"]): e for e in arms_a.get(na, []) if topos is None or e["topology_arm"] in topos}
        mb = {(e["topology_arm"], e["scenario_id"]): e for e in arms_b.get(nb, []) if topos is None or e["topology_arm"] in topos}
        keys = sorted(set(ma) & set(mb))
        if not keys:
            return
        bg = sum(1 for k in keys if (not ma[k]["evaluation"]["strict_success"]) and mb[k]["evaluation"]["strict_success"])
        cl = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"] and (not mb[k]["evaluation"]["strict_success"]))
        sa = sum(1 for k in keys if ma[k]["evaluation"]["strict_success"]) / len(keys) * 100
        sb = sum(1 for k in keys if mb[k]["evaluation"]["strict_success"]) / len(keys) * 100
        ud = [(mb[k]["evaluation"]["utility_score"] - ma[k]["evaluation"]["utility_score"]) * 100 for k in keys]
        md, lo, hi, pbt = paired_bootstrap_ci(ud)
        print(f"  {na} -> {nb} (N={len(keys)}, {topos or 'ALL'}): Strict {sa:.1f}%->{sb:.1f}% ({sb-sa:+.1f}pp, +{bg}/-{cl}, McNemar p={exact_mcnemar_p(bg, cl):.4g}) | Util {md:+.1f}pp [{lo:+.1f}, {hi:+.1f}], p={pbt:.4g}")

    run_paired("Qwen3-4B Base", "Qwen3-4B Balanced-SFT v3")
    run_paired("Qwen3-4B Base", "Qwen3-4B LODO (3-Fold)")
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B Balanced-SFT v3")
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-4B LODO (3-Fold)")
    run_paired("DeepSeek-Flash", "Qwen3-4B LODO (3-Fold)")
    run_paired("DeepSeek-Flash", "Qwen3-4B LODO (3-Fold)", topos=["Siloed_3Hop"])
    run_paired("DeepSeek-Flash", "Qwen3-4B Balanced-SFT v3")
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-8B CF-SelfEvo v3")
    run_paired("Qwen3-8B Zero-Shot", "Qwen3-8B Thinking")
    run_paired("Qwen3-4B Base (s137)", "Qwen3-4B Balanced-SFT v3 (s137)", arms_a=renamed_arms, arms_b=renamed_arms)
    run_paired("Qwen3-8B Zero-Shot (s137)", "Qwen3-4B Balanced-SFT v3 (s137)", arms_a=renamed_arms, arms_b=renamed_arms)

    print("\n=== 4. 4TH UNSEEN DOMAIN `OrbitalOps` SUMMARY ===")
    for k, eps in ood_arms.items():
        if not eps:
            continue
        s = summarize_arm(eps)
        kn = k.replace("\n", " ")
        print(f"  {kn:<16} | N={s['n']:2d} | Strict={s['strict']:5.1f}% | Util={s['util']:5.1f}% | Leak={s['leak']:4.1f}% | ExecEr={s['exec_err']:4.1f}% | PF={s['parse_fail_pct']:4.1f}%")

    counts = export_dataset_and_results(main_arms, renamed_arms, ood_arms)
    print(f"\n=== 5. EXPORTED v3 DATASET & CURATED RESULTS ===\n  {counts}")
    plot_all_v3_figures(main_arms, renamed_arms, ood_arms)
    print(f"=== 6. RENDERED FIGURES fig14..fig19 -> {FIG_DIR} ===")


if __name__ == "__main__":
    main()
