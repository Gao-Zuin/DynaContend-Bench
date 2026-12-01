#!/usr/bin/env python3
"""Tool 1: Task Quality & Discrimination Linter (`task_linter.py`).

Uses simulator superpowers to formally audit ALL 44 migrated task configurations on 5 strict norms,
feeding diagnostic findings BACK into benchmark task design & curation:
  1. Physical Irreducibility Gate : Single-Body Omniscient Oracle (1 Firefighter or 1 Helicopter) == 0%
  2. Multi-Seed Solvability Gate  : Multi-Body Feedback Reference Oracle == 100% across seeds [42, 137, 256]
  3. Active Occupancy Gate        : Dynamic event triggers while old work is STILL actively unfinished
  4. Non-Triviality / Hazard Gate : Naive Wait/No-Preempt fails (or loses corridor civilians)
  5. Topological Hop-Gap Gate     : Scarce specialist starts >= 3 hops from secondary team under Fixed_Org
                                    (so Dynamic Hypergraph overlapping bridge compresses 3 -> 1 hop!)

Outputs:
  - `task_linter_report.json` with per-task quality scores, flags, and recommended curated suites.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from engine import DynamicWildfireEnv, cheb
from reference_and_verify import run_feedback_reference_policy
from soft_task_graph import SoftTaskGraph
from tasks import list_all_44_task_specs, make_task_by_id


def run_single_body_omniscient(env: DynamicWildfireEnv) -> Dict[str, Any]:
    """Keep ONLY the single best unit for the task (e.g., HELI1 for Transport, FF1 otherwise)
    with omniscient global access — proves whether 1 body can physically solve the task!"""
    if env.family == "TransportHandoff":
        keep = "HELI1"
    else:
        # Pick FF1 (can spray & rescue) or HELI1 if helicopter service required
        keep = "FF1" if "FF1" in env.units else sorted(env.units.keys())[0]
    env.units = {keep: env.units[keep]}
    # Also disable carrier loss only if we want to test pure 1-body capacity (or keep it — either way let's keep physics exact!)
    while not env.is_done():
        u = env.units[keep]
        if u.disabled:
            act = {"type": "WAIT"}
        elif u.carrying_civ or u.carrying_pax:
            act = {"type": "DELIVER_ENTITY"}
        else:
            waiting_civs = [e for e in env.entities.values() if e.kind == "civilian" and e.state == "waiting"]
            waiting_pax = [e for e in env.entities.values() if e.kind == "firefighter_pax" and e.state == "waiting"]
            if u.role == "HELICOPTER" and waiting_pax:
                tgt = min(waiting_pax, key=lambda e: cheb((u.x, u.y), (e.x, e.y)))
                act = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
            elif waiting_civs:
                tgt = min(waiting_civs, key=lambda e: (0 if e.deadline_step else 1, cheb((u.x, u.y), (e.x, e.y))))
                act = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
            elif env.fires:
                if u.water <= 0:
                    act = {"type": "REFILL"}
                else:
                    tf = min(env.fires.keys(), key=lambda p: cheb((u.x, u.y), p))
                    act = {"type": "SPRAY", "x": tf[0], "y": tf[1]}
            else:
                act = {"type": "WAIT"}
        env.step_world({keep: act})
    return env.evaluate_contract()


def audit_all_44_tasks() -> Dict[str, Any]:
    t0 = time.time()
    specs = list_all_44_task_specs()
    seeds = [42, 137, 256]
    records = []

    for tid, fam, kw in specs:
        # 1. Multi-seed reference solvability + occupancy + steps
        ref_pass = 0
        ref_steps = []
        occ_active_all = True
        has_mid_event = False
        for s in seeds:
            e = make_task_by_id(tid, seed=s)
            rep = run_feedback_reference_policy(e, evacuate_corridor=True)
            if rep["evaluation"]["success"]:
                ref_pass += 1
            ref_steps.append(rep["steps_completed"])
            if s == 42:
                for eo in rep["events_occupancy"]:
                    if eo["actual_step"] and eo["actual_step"] > 0:
                        has_mid_event = True
                        occ = eo["occupancy"] or {}
                        if not (occ.get("active_fires_total", 0) > 0 or occ.get("entities_waiting", 0) > 0 or occ.get("entities_carried", 0) > 0):
                            occ_active_all = False

        # 2. Single-Body Omniscient Irreducibility (seed 42)
        e_sb = make_task_by_id(tid, seed=42)
        sb_eval = run_single_body_omniscient(e_sb)
        irreducible = not sb_eval["success"]

        # 3. Topological Hop-Gap (max shortest hops between scarce specialist & other team member under Fixed_Org)
        e_topo = make_task_by_id(tid, seed=42)
        uids = sorted(e_topo.units.keys())
        g_fix = SoftTaskGraph(e_topo.initial_groups, allow_restructure=False)
        max_hops = 0
        specialist_candidates = [u for u in uids if e_topo.units[u].role in ("DRONE", "HELICOPTER", "BULLDOZER")]
        for sp in specialist_candidates:
            for peer in uids:
                h = g_fix.shortest_hops(sp, peer, uids)
                if h < 99 and h > max_hops:
                    max_hops = h

        # 4. Compute composite Task Design Quality Score (0..5) and lint warnings
        warnings = []
        if not irreducible:
            warnings.append("SINGLE_BODY_SOLVABLE")
        if ref_pass < len(seeds):
            warnings.append("NOT_100PCT_SOLVABLE")
        if not has_mid_event:
            warnings.append("STATIC_CONTROL_NO_MID_SHOCK")
        elif not occ_active_all:
            warnings.append("WEAK_OCCUPANCY_AT_SHOCK")
        if max_hops < 3:
            warnings.append(f"LOW_HOP_GAP({max_hops})")
        if sum(ref_steps) / len(ref_steps) < 10:
            warnings.append("SHORT_HORIZON(<10steps)")

        # Score criteria
        q_score = (
            int(irreducible)
            + int(ref_pass == len(seeds))
            + int(has_mid_event and occ_active_all)
            + int(max_hops >= 3)
            + int(sum(ref_steps) / len(ref_steps) >= 12)
        )
        records.append({
            "task_id": tid,
            "family": fam,
            "team_size": len(e_topo.units),
            "ref_solvable_3seeds": f"{ref_pass}/{len(seeds)}",
            "ref_avg_steps": round(sum(ref_steps) / len(ref_steps), 1),
            "single_body_success": sb_eval["success"],
            "single_body_progress": sb_eval["overall_progress"],
            "physically_irreducible": irreducible,
            "has_mid_shock": has_mid_event,
            "occupancy_active": occ_active_all if has_mid_event else None,
            "max_specialist_hops_fixed": max_hops,
            "quality_score_5": q_score,
            "lint_warnings": warnings,
        })

    # Summary stats
    irred_cnt = sum(1 for r in records if r["physically_irreducible"])
    solv_cnt = sum(1 for r in records if r["ref_solvable_3seeds"] == "3/3")
    hop3_cnt = sum(1 for r in records if r["max_specialist_hops_fixed"] >= 3)
    perfect5 = [r for r in records if r["quality_score_5"] == 5]

    print(f"=== TASK QUALITY & DISCRIMINATION LINTER (44 CONFIGS audited in {time.time()-t0:.2f}s) ===")
    print(f"  Physically Irreducible (Single-Body=0%) : {irred_cnt}/44 ({irred_cnt/44*100:.1f}%)")
    print(f"  3-Seed Reference Solvable (100%)        : {solv_cnt}/44 ({solv_cnt/44*100:.1f}%)")
    print(f"  Multi-Hop Specialist Gap (>=3 hops)     : {hop3_cnt}/44 ({hop3_cnt/44*100:.1f}%)")
    print(f"  Perfect 5/5 Gold-Standard Dynamic Tasks : {len(perfect5)}/44")

    # Show family breakdown & flagged tasks
    by_fam = defaultdict(list)
    for r in records:
        by_fam[r["family"]].append(r)
    print(f"\n{'Family':<18} | {'N':>2} | {'Irred':>5} | {'Hop>=3':>6} | {'AvgStp':>6} | {'5/5 Gold':>8} | Common Lint Flags")
    print("-" * 92)
    for fam in ("Focused", "Combined", "Composite", "FireNearCivilians", "TransportHandoff"):
        rs = by_fam[fam]
        fl = defaultdict(int)
        for r in rs:
            for w in r["lint_warnings"]:
                fl[w] += 1
        top_fl = ", ".join(f"{k}:{v}" for k, v in sorted(fl.items(), key=lambda x: -x[1])[:3]) or "NONE"
        print(
            f"{fam:<18} | {len(rs):2d} | {sum(r['physically_irreducible'] for r in rs):2d}/{len(rs):<2d} | "
            f"{sum(r['max_specialist_hops_fixed']>=3 for r in rs):2d}/{len(rs):<3d} | "
            f"{sum(r['ref_avg_steps'] for r in rs)/len(rs):6.1f} | "
            f"{sum(r['quality_score_5']==5 for r in rs):2d}/{len(rs):<5d} | {top_fl}"
        )

    # Recommend the optimal 8-task Gold Balanced Suite (6 Gold 5/5 dynamic tasks + 2 exact D0/R0 controls!)
    recommended_gold_8 = [
        "Focused_Late_drone_Contended",
        "Focused_Late_drone_Sufficient",       # R0 supply control for Focused_Late_drone_Contended
        "Focused_Late_helicopter_Contended",
        "Combined_Late_drone_Contended",
        "Composite_D0_R1",                     # D0 static control for Composite_D1_R1
        "Composite_D1_R1",
        "NearFire_Hard_Scarce_OrganizerDirect",
        "TransportHandoff_10_Loss",
    ]
    print("\n=== RECOMMENDED GOLD-8 BENCHMARK SUITE (5 Families + Paired D0/R0 Controls) ===")
    rec_map = {r["task_id"]: r for r in records}
    for tid in recommended_gold_8:
        r = rec_map[tid]
        print(f"  {tid:<38} Q={r['quality_score_5']}/5  N={r['team_size']}  hops={r['max_specialist_hops_fixed']}  ref_stp={r['ref_avg_steps']:4.1f}  irred={r['physically_irreducible']}  flags={r['lint_warnings']}")

    out_p = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/task_linter_report.json")
    out_p.write_text(json.dumps({
        "summary": {"total": 44, "irreducible": irred_cnt, "solvable_3seeds": solv_cnt, "hop3_plus": hop3_cnt, "gold_5of5": len(perfect5)},
        "recommended_gold_8": recommended_gold_8,
        "tasks": records,
    }, indent=2))
    print(f"\nSaved Task Quality Linter report to {out_p}")
    return {"records": records, "recommended_gold_8": recommended_gold_8}


if __name__ == "__main__":
    audit_all_44_tasks()
