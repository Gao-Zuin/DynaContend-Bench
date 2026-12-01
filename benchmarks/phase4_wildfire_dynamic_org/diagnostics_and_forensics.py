#!/usr/bin/env python3
"""Unified Diagnostic, Communication-Density, Counterfactual-Attribution & Deep Case Forensics Suite.

Reads full-trace episode JSONs from `full_trace_harness.py` and produces:
  1. Multi-seed 5-Arm Statistical Table (mean ± std across seeds, 2x2 Topology x Ledger interaction, Flat collapse)
  2. Communication Information-Density & Epistemic Flow Audit:
     - Silent/VoI Discipline Rate, Message Novelty Rate, Novel Deliveries, AUC per 1k Deliveries,
       AUC per 1k Novel Messages, 3-Step Physical Conversion Rate (Phase 1F clean self-filtered protocol!),
       Mean Private Knowledge Coverage vs Team Union Coverage.
  3. Counterfactual Fork Attribution Distribution (exact simulator-verified causal archetypes across all failures)
  4. Thinking vs Non-Thinking A/B Table + Real-Time Latency Penalty Analysis
  5. Deep Instance Forensics (2D multi-step spatial replay + exact message/org-commit transcript + fork verdict)
  6. Clean JSONL Dataset Export Package (`dataset_export/episodes.jsonl`, `messages.jsonl`, `counterfactuals.jsonl`)
  7. Publication-grade Figures (`fig11_5arm_multiseed_and_density.png`, `fig12_counterfactual_and_thinking.png`, `fig13_deep_case_forensics.png`)
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from engine import DENSE_FUEL, FIREBREAK, FOREST, OPEN, RIVER, SHELTER, STAGING, WATER, cheb

ALL_5_ARMS = [
    "Fixed_Org_Local",
    "Dynamic_Hypergraph_Local",
    "Fixed_Org_Ledger",
    "Flat_Broadcast_Ledger",
    "Dynamic_Hypergraph_Ledger",
]
GOLD_8_SUITE = [
    "Focused_Late_drone_Contended",
    "Focused_Late_drone_Sufficient",
    "Focused_Late_helicopter_Contended",
    "Combined_Late_drone_Contended",
    "Composite_D0_R1",
    "Composite_D1_R1",
    "NearFire_Hard_Scarce_OrganizerDirect",
    "TransportHandoff_10_Loss",
]

FIG_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/figures")
TERRAIN_RGB = {
    OPEN: (0.93, 0.93, 0.89), FOREST: (0.79, 0.89, 0.75), DENSE_FUEL: (0.56, 0.72, 0.50),
    WATER: (0.35, 0.68, 0.92), RIVER: (0.18, 0.48, 0.84), FIREBREAK: (0.84, 0.74, 0.57),
    SHELTER: (0.14, 0.56, 0.31), STAGING: (0.82, 0.82, 0.88),
}
ROLE_COL = {"DRONE": "#00A8E8", "FIREFIGHTER": "#1D3557", "BULLDOZER": "#E9C46A", "HELICOPTER": "#9B5DE5"}
ROLE_MK = {"DRONE": "^", "FIREFIGHTER": "o", "BULLDOZER": "s", "HELICOPTER": "D"}


def _mean_std(vals: List[float]):
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1) if len(vals) > 1 else 0.0
    return m, math.sqrt(v)


def compute_3step_physical_conversion(ep: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 1F clean self-filtered 3-step physical conversion on external-coord messages."""
    ft = ep["full_trace"]
    msgs = [m for m in ft["message_trace"] if m["ext_coords"]]
    steps_by_t = {s["step"]: s["units"] for s in ft["step_trace"]}
    eval_m = aligned_m = phys_m = 0
    for m in msgs:
        t = m["step"]
        coords = [tuple(c) for c in m["ext_coords"]]
        recips = m["recipients"]
        has_ev = al = ph = False
        for r in recips:
            u_prev = steps_by_t.get(t, {}).get(r)
            u_next = steps_by_t.get(t + 1, {}).get(r)
            if not u_prev or not u_next:
                continue
            has_ev = True
            ap = u_prev["action"]
            an = u_next["action"]
            p_xy = (int(ap.get("x", u_prev["pos"][0])), int(ap.get("y", u_prev["pos"][1])))
            n_xy = (int(an.get("x", u_next["pos"][0])), int(an.get("y", u_next["pos"][1])))
            if min(cheb(p_xy, c) for c in coords) > 5 and min(cheb(n_xy, c) for c in coords) <= 5:
                al = True
                for dt in (1, 2, 3):
                    uf = steps_by_t.get(t + dt, {}).get(r)
                    if uf and uf["ok"] and str(uf["action"].get("type", "")).upper() in ("SPRAY", "CUT_FIREBREAK", "PICKUP_ENTITY", "DELIVER_ENTITY"):
                        fx = int(uf["action"].get("x", uf["pos"][0]))
                        fy = int(uf["action"].get("y", uf["pos"][1]))
                        if min(cheb((fx, fy), c) for c in coords) <= 6:
                            ph = True
                            break
        if has_ev:
            eval_m += 1
            if al:
                aligned_m += 1
            if ph:
                phys_m += 1
    return {
        "eval_ext_msgs": eval_m, "aligned_any1": aligned_m, "phys_conv_3step": phys_m,
        "align_rate": aligned_m / max(1, eval_m), "conv_rate": phys_m / max(1, aligned_m),
    }


def analyze_campaign(main_dir: Path, think_dir: Path = None, export_dir: Path = None) -> Dict[str, Any]:
    eps = [json.loads(p.read_text()) for p in sorted(main_dir.glob("*__nothink.json"))]
    think_eps = []
    if think_dir and think_dir.exists():
        for pat in ("*__orgthink.json", "*__think.json"):
            think_eps.extend(json.loads(p.read_text()) for p in sorted(think_dir.glob(pat)))

    print(f"Loaded {len(eps)} main full-trace episodes + {len(think_eps)} thinking A/B episodes.")

    # 1. 5-Arm Multi-Seed Aggregate + Communication Information Density
    by_arm = defaultdict(list)
    for e in eps:
        by_arm[e["arm"]].append(e)

    arm_summary = {}
    print("\n=== 1. 5-ARM DECOUPLED BENCHMARK & INFORMATION DENSITY (3 SEEDS x GOLD-8) ===")
    print(f"{'Arm':<26} | {'N':>2} | {'Succ%':>5} | {'AUC (mean±sd)':>13} | {'Silent%':>7} | {'Nov%':>5} | {'Deliv':>5} | {'AUC/1kD':>7} | {'PrivCov':>7} | {'SC/Att':>7} | {'ExecEr':>6}")
    for arm in ALL_5_ARMS:
        xs = by_arm[arm]
        if not xs:
            continue
        aucs = [x["overall_progress_auc"] for x in xs]
        m_auc, sd_auc = _mean_std(aucs)
        sr = sum(1 for x in xs if x["evaluation"]["success"]) / len(xs)
        sil = sum(x["silent_step_rate"] for x in xs) / len(xs)
        delivs = [x["topology"]["total_recipient_deliveries"] for x in xs]
        avg_del = sum(delivs) / len(xs)
        tot_msgs = sum(len(x["full_trace"]["message_trace"]) for x in xs)
        nov_msgs = sum(sum(1 for m in x["full_trace"]["message_trace"] if m["is_novel"]) for x in xs)
        nov_rate = nov_msgs / max(1, tot_msgs)
        auc_per_1kd = m_auc / max(1e-6, avg_del / 1000.0)
        priv_cov = sum(sum(et["mean_private_cov"] for et in x["full_trace"]["epistemic_trace"]) / max(1, len(x["full_trace"]["epistemic_trace"])) for x in xs) / len(xs)
        sc = sum(x["topology"]["structure_changes"] for x in xs) / len(xs)
        att = sum(x["topology"].get("attempted_restructures", 0) for x in xs) / len(xs)
        ee = sum(x["exec_error_rate"] for x in xs) / len(xs)
        tok = sum(x["llm_usage"]["total_tokens"] for x in xs) / len(xs)
        pf = sum(x["llm_usage"]["parse_fails"] for x in xs)

        # Aggregate 3-step physical conversion
        conv_eval = conv_al = conv_ph = 0
        for x in xs:
            c3 = compute_3step_physical_conversion(x)
            conv_eval += c3["eval_ext_msgs"]; conv_al += c3["aligned_any1"]; conv_ph += c3["phys_conv_3step"]

        arm_summary[arm] = {
            "n": len(xs), "success_rate": sr, "auc_mean": m_auc, "auc_std": sd_auc,
            "silent_rate": sil, "novelty_rate": nov_rate, "avg_deliveries": avg_del,
            "auc_per_1k_deliv": auc_per_1kd, "mean_private_cov": priv_cov,
            "avg_sc": sc, "avg_attempted_sc": att, "exec_error_rate": ee,
            "avg_tokens": tok, "total_parse_fails": pf,
            "ext_align_rate": conv_al / max(1, conv_eval), "phys_conv_3step": conv_ph / max(1, conv_al),
        }
        print(
            f"{arm:<26} | {len(xs):2d} | {sr*100:4.1f}% | {m_auc:.3f} ± {sd_auc:.3f} | {sil*100:6.1f}% | "
            f"{nov_rate*100:4.1f}% | {avg_del:5.0f} | {auc_per_1kd:7.3f} | {priv_cov*100:6.1f}% | {sc:.2f}/{att:.2f} | {ee*100:5.1f}%"
        )

    # 2. Counterfactual Fork Causal Attribution Distribution
    cf_counts = Counter()
    cf_by_arm = defaultdict(Counter)
    salvageable_cnt = failed_cnt = 0
    fork_lifts = defaultdict(list)
    for e in eps:
        cf = e["counterfactual_attribution"]
        arch = cf["archetype"]
        cf_counts[arch] += 1
        cf_by_arm[e["arm"]][arch] += 1
        if not e["evaluation"]["success"]:
            failed_cnt += 1
            if cf.get("salvageable_at_shock"):
                salvageable_cnt += 1
            for fk in ("all_oracle", "specialist_only", "evac_subgroup", "fire_subgroup"):
                fd = cf.get("forks", {}).get(fk)
                if fd and fd.get("lift") is not None:
                    fork_lifts[fk].append(fd["lift"])

    print(f"\n=== 2. COUNTERFACTUAL FORK CAUSAL ATTRIBUTION ({failed_cnt} FAILED EPISODES, {salvageable_cnt}/{failed_cnt} SALVAGEABLE AT SHOCK!) ===")
    for k, v in cf_counts.most_common():
        print(f"  {k:<36}: {v:3d}/{len(eps)} ({v/len(eps)*100:5.1f}%)")
    print("  Mean Counterfactual AUC Lift by Intervention:")
    for fk, vals in fork_lifts.items():
        print(f"    do({fk:<15}=oracle): +{sum(vals)/len(vals)*100:5.1f}pp AUC lift (n={len(vals)})")

    # 3. Thinking vs Non-Thinking A/B Comparison (matched on exact task x arm x seed=42!)
    think_comp = []
    if think_eps:
        print("\n=== 3. TEST-TIME THINKING (enable_thinking=True vs False) A/B STUDY (Seed 42) ===")
        nt_map = {(e["arm"], e["task_id"], e["seed"]): e for e in eps}
        for te in think_eps:
            key = (te["arm"], te["task_id"], te["seed"])
            ne = nt_map.get(key)
            if not ne:
                continue
            rec = {
                "arm": te["arm"], "task_id": te["task_id"],
                "thinking_mode": te.get("thinking_mode", "all"),
                "nothink_auc": ne["overall_progress_auc"], "think_auc": te["overall_progress_auc"],
                "delta_auc": round(te["overall_progress_auc"] - ne["overall_progress_auc"], 4),
                "nothink_succ": ne["evaluation"]["success"], "think_succ": te["evaluation"]["success"],
                "nothink_tok": ne["llm_usage"]["total_tokens"], "think_tok": te["llm_usage"]["total_tokens"],
                "think_chars": te["llm_usage"]["thinking_chars"],
                "think_pf": te["llm_usage"]["parse_fails"],
                "nothink_sc": ne["topology"]["structure_changes"], "think_sc": te["topology"]["structure_changes"],
            }
            think_comp.append(rec)
            print(f"  [{rec['thinking_mode']:<3}] {rec['arm']:<25} {rec['task_id']:<36} | AUC: {rec['nothink_auc']:.3f}->{rec['think_auc']:.3f} ({rec['delta_auc']:+.3f}) | Tok: {rec['nothink_tok']//1000}k->{rec['think_tok']//1000}k | SC: {rec['nothink_sc']}->{rec['think_sc']} | pf={rec['think_pf']}")
        if think_comp:
            for tm in ("org", "all"):
                sub = [r for r in think_comp if r["thinking_mode"] == tm]
                if not sub:
                    continue
                mean_d = sum(r["delta_auc"] for r in sub) / len(sub)
                tok_ratio = sum(r["think_tok"] for r in sub) / max(1, sum(r["nothink_tok"] for r in sub))
                avg_pf = sum(r["think_pf"] for r in sub) / len(sub)
                print(f"  MODE={tm:<3} (n={len(sub):2d}) OVERALL DELTA: {mean_d*100:+.2f}pp AUC | {tok_ratio:.2f}x Token Cost | Avg ParseFails={avg_pf:.1f}")

    # 4. Export Clean Reusable JSONL Dataset Package
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)
        all_ds = eps + think_eps
        with (export_dir / "episodes.jsonl").open("w") as fe, \
             (export_dir / "messages.jsonl").open("w") as fm, \
             (export_dir / "counterfactuals.jsonl").open("w") as fc, \
             (export_dir / "org_commits.jsonl").open("w") as fo:
            for e in all_ds:
                eid = f"{e['arm']}__{e['task_id']}__s{e['seed']}__{e.get('thinking_mode', 'think' if e.get('enable_thinking') else 'none')}"
                row = {k: v for k, v in e.items() if k != "full_trace"}
                row["episode_id"] = eid
                fe.write(json.dumps(row) + "\n")
                for m in e["full_trace"]["message_trace"]:
                    fm.write(json.dumps({"episode_id": eid, "arm": e["arm"], "task_id": e["task_id"], **m}) + "\n")
                fc.write(json.dumps({"episode_id": eid, "arm": e["arm"], "task_id": e["task_id"], **e["counterfactual_attribution"]}) + "\n")
                for oc in e["full_trace"]["org_commits"]:
                    fo.write(json.dumps({"episode_id": eid, "arm": e["arm"], "task_id": e["task_id"], **oc}) + "\n")
        print(f"\nExported structured JSONL dataset ({len(all_ds)} episodes) to {export_dir}")

    # 5. Render Publication Figures (Fig 11, Fig 12, Fig 13 Deep Case Forensics)
    _render_fig11(arm_summary, eps)
    _render_fig12(cf_counts, fork_lifts, think_comp)
    forensics_text = _render_fig13_forensics(eps)

    full_analysis = {
        "arm_summary": arm_summary,
        "counterfactual_archetypes": dict(cf_counts),
        "salvageable_rate": salvageable_cnt / max(1, failed_cnt),
        "fork_mean_lifts": {k: round(sum(v) / len(v), 4) for k, v in fork_lifts.items()},
        "thinking_ab": think_comp,
        "forensics_cases": forensics_text,
    }
    (main_dir / "full_diagnostic_report.json").write_text(json.dumps(full_analysis, indent=2))
    return full_analysis


def _render_fig11(arm_summary: Dict[str, Any], eps: List[Dict[str, Any]]):
    arms = [a for a in ALL_5_ARMS if a in arm_summary]
    short = {
        "Fixed_Org_Local": "Fixed Org\n(Pure Local)",
        "Dynamic_Hypergraph_Local": "Dyn. Hypergraph\n(Pure Local)",
        "Fixed_Org_Ledger": "Fixed Org\n(+ Ledger)",
        "Flat_Broadcast_Ledger": "Flat Broadcast\n(+ Ledger)",
        "Dynamic_Hypergraph_Ledger": "Dyn. Hypergraph\n(+ Ledger)",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=180)

    # Panel A: 5-Arm Multi-Seed AUC (with error bars) & Private Knowledge Coverage
    xs = np.arange(len(arms))
    aucs = [arm_summary[a]["auc_mean"] * 100 for a in arms]
    sds = [arm_summary[a]["auc_std"] * 100 / math.sqrt(max(1, arm_summary[a]["n"])) for a in arms]
    covs = [arm_summary[a]["mean_private_cov"] * 100 for a in arms]
    ax1.bar(xs - 0.18, aucs, width=0.35, yerr=sds, capsize=4, label="Progress AUC (% ± SE)", color="#2A9D8F", edgecolor="white")
    ax1.bar(xs + 0.18, covs, width=0.35, label="Mean Private Info Coverage (%)", color="#457B9D", edgecolor="white")
    for i in range(len(arms)):
        ax1.text(xs[i] - 0.18, aucs[i] + sds[i] + 1.5, f"{aucs[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax1.text(xs[i] + 0.18, covs[i] + 1.5, f"{covs[i]:.1f}%", ha="center", fontsize=8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([short[a] for a in arms], fontsize=8.3)
    ax1.set_ylabel("Percentage (%)", fontsize=9.5)
    ax1.set_ylim(0, 78)
    ax1.set_title("A. 5-Arm Symmetric Benchmark (3 Seeds × Gold-8, Identical Prompts)\n2×2 Topology × Grounding + Flat Broadcast Control", fontsize=10.2, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Communication Information Density Pareto (Avg Deliveries vs AUC, annotated with Novelty% & Silence%)
    cols = ["#E9C46A", "#F4A261", "#457B9D", "#D62828", "#2A9D8F"]
    offsets = {
        "Dynamic_Hypergraph_Local": (-110, -4.6),
        "Dynamic_Hypergraph_Ledger": (180, -0.4),
        "Fixed_Org_Ledger": (180, 1.0),
        "Fixed_Org_Local": (180, -2.0),
        "Flat_Broadcast_Ledger": (-680, 2.2),
    }
    for a, col in zip(arms, cols):
        d = arm_summary[a]
        ax2.scatter([d["avg_deliveries"]], [d["auc_mean"] * 100], s=220, c=col, edgecolors="black", linewidths=1.2, zorder=5)
        lbl = f"{short[a].replace(chr(10), ' ')}\n(Nov={d['novelty_rate']*100:.1f}%, Sil={d['silent_rate']*100:.0f}%, Density={d['auc_per_1k_deliv']:.2f})"
        ox, oy = offsets.get(a, (50, 1.5))
        ax2.annotate(lbl, (d["avg_deliveries"], d["auc_mean"] * 100), xytext=(d["avg_deliveries"] + ox, d["auc_mean"] * 100 + oy),
                     fontsize=7.5, fontweight="bold", arrowprops=dict(arrowstyle="-", color="#555555", lw=0.9))
    ax2.set_xlim(220, 2240)
    ax2.set_ylim(24.5, 44.2)
    ax2.set_xlabel("Mean Recipient Message Deliveries / Episode (Comms Load)", fontsize=9.5)
    ax2.set_ylabel("Mean Progress AUC (%)", fontsize=9.5)
    ax2.set_title("B. Communication Information Density Frontier\n(Upper-Left = Higher Coordination per Delivered Message)", fontsize=10.2, fontweight="bold")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = FIG_DIR / "fig11_5arm_multiseed_and_density.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def _render_fig12(cf_counts: Counter, fork_lifts: Dict[str, List[float]], think_comp: List[Dict[str, Any]]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=180)

    # Panel A: Counterfactual Causal Failure Archetypes (Simulator Superpower!)
    items = [(k, v) for k, v in cf_counts.most_common() if k != "SUCCESS"]
    if items:
        lbls = [k.replace("_", "\n") for k, _ in items]
        vals = [v for _, v in items]
        cols = plt.cm.Set2(np.linspace(0, 0.85, len(items)))
        bars = ax1.barh(lbls[::-1], vals[::-1], color=cols[::-1], edgecolor="black", linewidth=0.5)
        for b in bars:
            ax1.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Episode Count (Deterministically Verified via Shock-Point Forks)", fontsize=9.2)
    ax1.set_title("A. Counterfactual Fork-and-Replay Failure Taxonomy\n(Objective Causal Labels from Exact Shock State Snapshots)", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    # Panel B: Thinking Regime Comparison (Fast vs Organizer-CoT vs Full-Team-CoT)
    if think_comp:
        org_rows = [r for r in think_comp if r.get("thinking_mode") == "org"]
        all_rows = [r for r in think_comp if r.get("thinking_mode") == "all"]
        arms_t = ["Fixed_Org_Local", "Dynamic_Hypergraph_Local", "Fixed_Org_Ledger", "Dynamic_Hypergraph_Ledger"]
        arms_t = [a for a in arms_t if any(r["arm"] == a for r in org_rows)]
        xs = np.arange(len(arms_t))
        nt_v = [sum(r["nothink_auc"] for r in org_rows if r["arm"] == a) / max(1, sum(1 for r in org_rows if r["arm"] == a)) * 100 for a in arms_t]
        org_v = [sum(r["think_auc"] for r in org_rows if r["arm"] == a) / max(1, sum(1 for r in org_rows if r["arm"] == a)) * 100 for a in arms_t]
        org_tr = [sum(r["think_tok"] for r in org_rows if r["arm"] == a) / max(1, sum(r["nothink_tok"] for r in org_rows if r["arm"] == a)) for a in arms_t]
        all_v = []
        all_tr = []
        for a in arms_t:
            sub = [r for r in all_rows if r["arm"] == a]
            if sub:
                all_v.append(sum(r["think_auc"] for r in sub) / len(sub) * 100)
                all_tr.append(sum(r["think_tok"] for r in sub) / max(1, sum(r["nothink_tok"] for r in sub)))
            else:
                all_v.append(None)
                all_tr.append(None)

        w = 0.26
        ax2.bar(xs - w, nt_v, width=w, label="Fast (no CoT)", color="#457B9D")
        ax2.bar(xs, org_v, width=w, label="Organizer-Only CoT (orgthink)", color="#2A9D8F")
        all_x = [xs[i] + w for i in range(len(arms_t)) if all_v[i] is not None]
        all_y = [all_v[i] for i in range(len(arms_t)) if all_v[i] is not None]
        if all_x:
            ax2.bar(all_x, all_y, width=w, label="Full-Team CoT (budget overflow!)", color="#E76F51")

        for i in range(len(arms_t)):
            ax2.text(xs[i] - w, nt_v[i] + 1.0, f"{nt_v[i]:.1f}%", ha="center", fontsize=7.5)
            ax2.text(xs[i], org_v[i] + 1.0, f"{org_v[i]:.1f}%\n({org_tr[i]:.2f}×)", ha="center", fontsize=7.2, fontweight="bold", color="#1B6B60")
            if all_v[i] is not None:
                ax2.text(xs[i] + w, all_v[i] + 1.0, f"{all_v[i]:.1f}%\n({all_tr[i]:.1f}×)", ha="center", fontsize=7.2, fontweight="bold", color="#B5381A")
        ax2.set_xticks(xs)
        ax2.set_xticklabels([a.replace("_", "\n") for a in arms_t], fontsize=7.8)
        ax2.set_ylabel("Mean Progress AUC (%)", fontsize=9.5)
        ax2.set_ylim(0, max(nt_v + org_v + [45]) + 16)
        ax2.set_title("B. Asymmetric Test-Time Compute (4 Core Dynamic Tasks, Seed 42)\nOrganizer CoT Unlocks Dynamic Hypergraph; Full-Team CoT Overflows Budget", fontsize=9.8, fontweight="bold")
        ax2.legend(fontsize=7.8, loc="upper left")
        ax2.grid(axis="y", alpha=0.3)
    else:
        fks = list(fork_lifts.keys())
        vals = [sum(fork_lifts[k]) / len(fork_lifts[k]) * 100 for k in fks]
        ax2.bar(fks, vals, color="#2A9D8F")
        ax2.set_ylabel("Mean AUC Lift (+pp)")
        ax2.set_title("B. Counterfactual Intervention AUC Lift")

    plt.tight_layout()
    out = FIG_DIR / "fig12_counterfactual_and_thinking.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def _draw_snap(ax, terrain, shelters, history, idx, title):
    h, w = len(terrain), len(terrain[0])
    img = np.zeros((h, w, 3), dtype=float)
    for y in range(h):
        for x in range(w):
            img[y, x] = TERRAIN_RGB.get(terrain[y][x], (0.9, 0.9, 0.9))
    snap = history[min(idx, len(history) - 1)]
    for fx, fy, _ in snap["fires"]:
        img[fy, fx] = (0.96, 0.34, 0.08)
    ax.imshow(img, origin="upper", interpolation="nearest")
    for sid, (sx, sy) in shelters.items():
        ax.scatter([sx], [sy], s=95, marker="H", c="#007F5F", edgecolors="white", linewidths=1.0, zorder=6)
    upto = history[: min(idx, len(history) - 1) + 1]
    for uid, u in snap["units"].items():
        xs = [st["units"][uid]["x"] for st in upto if not st["units"][uid]["disabled"]]
        ys = [st["units"][uid]["y"] for st in upto if not st["units"][uid]["disabled"]]
        if len(xs) >= 2:
            ax.plot(xs, ys, color=ROLE_COL[u["role"]], linewidth=1.2, alpha=0.7, zorder=4)
        ax.scatter([u["x"]], [u["y"]], s=48, marker="X" if u["disabled"] else ROLE_MK[u["role"]],
                   c="#6C757D" if u["disabled"] else ROLE_COL[u["role"]], edgecolors="white", linewidths=0.7, zorder=7)
    for eid, e in snap["entities"].items():
        if e["state"] == "waiting":
            ax.scatter([e["x"]], [e["y"]], s=42, marker="*", c="#FF006E" if e["batch"] != "initial" else "#FFB703", edgecolors="black", linewidths=0.3, zorder=8)
    ax.set_title(title, fontsize=8.5, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])


def _render_fig13_forensics(eps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deep Instance Spatial Forensics: 3 signature cases x 4 key timesteps (t_shock, t_mid, t_late, t_end)."""
    target_cases = [
        ("Dynamic_Hypergraph_Ledger", "Combined_Late_drone_Contended", 42),
        ("Dynamic_Hypergraph_Local", "NearFire_Hard_Scarce_OrganizerDirect", 42),
        ("Dynamic_Hypergraph_Ledger", "TransportHandoff_10_Loss", 42),
    ]
    chosen = []
    for arm, tid, sd in target_cases:
        m = next((e for e in eps if e["arm"] == arm and e["task_id"] == tid and e["seed"] == sd), None)
        if m:
            chosen.append(m)
    if not chosen:
        return []

    fig, axes = plt.subplots(len(chosen), 4, figsize=(16.5, 4.1 * len(chosen)), dpi=180)
    if len(chosen) == 1:
        axes = np.array([axes])

    forensics_out = []
    for row_i, ep in enumerate(chosen):
        ft = ep["full_trace"]
        hist = ft["history"]
        n_h = len(hist) - 1
        t_sh = ep["counterfactual_attribution"].get("shock_step", 3)
        idxs = [min(n_h, t_sh), min(n_h, max(t_sh + 3, n_h // 3)), min(n_h, (2 * n_h) // 3), n_h]
        arm_short = ep["arm"].replace("Dynamic_Hypergraph_", "Dyn-HG-").replace("Fixed_Org_", "Fixed-")
        for col_i, idx in enumerate(idxs):
            st = hist[idx]
            ttl = f"{ep['task_id'][:28]}\n{arm_short} | t={st['step']} (fires={len(st['fires'])})"
            _draw_snap(axes[row_i, col_i], ft["terrain"], ft["shelters"], hist, idx, ttl)

        # Extract rich forensic transcript for deep instance analysis
        novel_msgs = [m for m in ft["message_trace"] if m["is_novel"]][:10]
        all_msgs_sample = ft["message_trace"][:12]
        forensics_out.append({
            "arm": ep["arm"], "task_id": ep["task_id"], "seed": ep["seed"],
            "auc": ep["overall_progress_auc"], "evaluation": ep["evaluation"],
            "topology": ep["topology"],
            "silent_step_rate": ep["silent_step_rate"],
            "exec_error_rate": ep["exec_error_rate"],
            "counterfactual": ep["counterfactual_attribution"],
            "epistemic_curve": [ft["epistemic_trace"][0], ft["epistemic_trace"][len(ft["epistemic_trace"])//3], ft["epistemic_trace"][(2*len(ft["epistemic_trace"]))//3], ft["epistemic_trace"][-1]] if ft["epistemic_trace"] else [],
            "org_commits": ft["org_commits"],
            "novel_messages": novel_msgs,
            "early_messages": all_msgs_sample,
        })

    fig.suptitle("Deep Instance Spatial Forensics: Shock Injection → Multi-Agent Response → Terminal State", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "fig13_deep_case_forensics.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")
    return forensics_out


if __name__ == "__main__":
    main_d = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/v2_fulltrace_5arm_3seed")
    think_d = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/v2_thinking_ab")
    exp_d = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/dataset_export")
    analyze_campaign(main_d, think_d, exp_d)
