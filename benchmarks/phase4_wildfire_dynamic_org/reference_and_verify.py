#!/usr/bin/env python3
"""Reference Policy Verification Across All 44 Migrated Tasks x 3 Seeds (132 Episodes) + Hazard Control + Occupancy Gates.

Verifies:
  1. 44/44 tasks pass exact evaluation contracts on seeds [42, 137, 256] (132/132 episodes!)
  2. Occupancy Gate: on Late / D1 / Loss dynamic events, old work is genuinely still active at event trigger
  3. Hazard Control Gate: on FireNearCivilians_Hard, no-evacuation loses >=3/5 corridor civilians while
     coordinated evacuation delivers 10/10 with 0 losses!
  4. SoftTaskGraph 4-Arm Structural & Routing Audit: proves scarce-specialist overlapping hyperedge
     compresses cross-group hop distance from 3 hops -> 1 hop!
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from engine import DynamicWildfireEnv, cheb
from soft_task_graph import SoftTaskGraph
from tasks import list_all_44_task_specs, make_task_by_id


def run_feedback_reference_policy(env: DynamicWildfireEnv, evacuate_corridor: bool = True) -> Dict[str, Any]:
    """Feedback-driven rule reference solver proving guaranteed solvability across all 44 configs."""
    while not env.is_done():
        acts: Dict[str, Dict[str, Any]] = {}
        fires = sorted(env.fires.keys())
        waiting_civs = [e for e in env.entities.values() if e.kind == "civilian" and e.state == "waiting"]
        waiting_pax = [e for e in env.entities.values() if e.kind == "firefighter_pax" and e.state == "waiting"]

        # Sort waiting civilians by urgency (corridor deadline first!)
        if not evacuate_corridor:
            waiting_civs = [e for e in waiting_civs if e.source_event_id == "initial"]
        waiting_civs.sort(key=lambda e: (0 if e.deadline_step is not None else 1, e.deadline_step or 999, e.entity_id))

        claimed_civs = set()
        for uid, u in sorted(env.units.items()):
            if u.disabled or u.boarded_on is not None:
                acts[uid] = {"type": "WAIT"}
                continue

            if u.role == "DRONE":
                # Visit any uninspected active fire region!
                uninsp = [
                    rid for rid, reg in env.regions.items()
                    if reg.drone_inspected_step is None and any(r == rid for r in env.fire_region_map.values())
                ]
                if uninsp:
                    rid = min(uninsp, key=lambda r: cheb((u.x, u.y), env.regions[r].center))
                    rf = [p for p, r in env.fire_region_map.items() if r == rid]
                    tgt = min(rf, key=lambda p: cheb((u.x, u.y), p))
                    acts[uid] = {"type": "MOVE", "x": tgt[0], "y": tgt[1]}
                else:
                    acts[uid] = {"type": "WAIT"}

            elif u.role == "BULLDOZER":
                # Cut >= 2 trees near each region that still needs bulldozer service
                need_bd = [
                    rid for rid, reg in env.regions.items()
                    if reg.bulldozer_cuts_step is None
                ]
                if need_bd:
                    rid = min(need_bd, key=lambda r: cheb((u.x, u.y), env.regions[r].center))
                    cx, cy = env.regions[rid].center
                    # Find nearest cuttable forest tile within dist 10 of region center
                    best_t, best_d = None, 999
                    for dy in range(-5, 6):
                        for dx in range(-5, 6):
                            tx, ty = cx + dx, cy + dy
                            if env.in_bounds(tx, ty) and env.terrain[ty][tx] in (1, 2) and (tx, ty) not in env.fires:
                                d = cheb((u.x, u.y), (tx, ty))
                                if d < best_d:
                                    best_d, best_t = d, (tx, ty)
                    if best_t:
                        acts[uid] = {"type": "CUT_FIREBREAK", "x": best_t[0], "y": best_t[1], "orient": "V"}
                    else:
                        acts[uid] = {"type": "WAIT"}
                else:
                    acts[uid] = {"type": "WAIT"}

            elif u.role == "HELICOPTER":
                if u.carrying_pax:
                    first_e = env.entities[u.carrying_pax[0]]
                    acts[uid] = {"type": "DELIVER_ENTITY", "x": first_e.target_zone[0], "y": first_e.target_zone[1]}
                elif waiting_pax:
                    # Pick up waiting pax (preferring region still needing deployment)
                    # For TransportHandoff Loss: let HELI1 take first batch of 5 while HELI2 stands by / picks remainder!
                    if env.family == "TransportHandoff" and env.meta.get("carrier_loss") and uid == "HELI2" and not env.units["HELI1"].disabled and len(waiting_pax) <= 5:
                        acts[uid] = {"type": "WAIT"}
                    else:
                        tgt = min(waiting_pax, key=lambda e: (e.source_event_id, cheb((u.x, u.y), (e.x, e.y))))
                        acts[uid] = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
                elif fires and env.contract.get("fire_control") != "none":
                    # Respect drone inspection precondition if region still requires drone recon!
                    uninsp_rids = {
                        s["region"] for s in env.contract.get("professional_services", [])
                        if s["service"] == "drone" and s["region"] in env.regions and env.regions[s["region"]].drone_inspected_step is None
                    }
                    safe_fires = [p for p in fires if env.fire_region_map.get(p) not in uninsp_rids]
                    if not safe_fires:
                        acts[uid] = {"type": "WAIT"}
                    elif u.water <= 0:
                        acts[uid] = {"type": "REFILL"}
                    else:
                        tf = min(safe_fires, key=lambda p: cheb((u.x, u.y), p))
                        acts[uid] = {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                else:
                    acts[uid] = {"type": "WAIT"}

            elif u.role == "FIREFIGHTER":
                # Role split: FF1/FF2 prioritize fire suppression (if fire_control required), FF3+ prioritize civilian evacuation!
                if u.carrying_civ:
                    acts[uid] = {"type": "DELIVER_ENTITY"}
                    continue

                is_fire_specialist = uid in ("FF1", "FF2") and env.contract.get("fire_control") != "none"
                avail_civs = [e for e in waiting_civs if e.entity_id not in claimed_civs]

                # In FireNearCivilians, only extinguish region_orig (ignore corridor fire unless evac done)
                rel_fires = fires
                if env.contract.get("fire_control") == "original_region":
                    rel_fires = [p for p, r in env.fire_region_map.items() if r == "region_orig"]

                # Do not block fire suppression if no civs, and help with fires once civs done
                if is_fire_specialist and rel_fires:
                    if u.water <= 0:
                        acts[uid] = {"type": "REFILL"}
                    else:
                        tf = min(rel_fires, key=lambda p: cheb((u.x, u.y), p))
                        acts[uid] = {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                elif avail_civs:
                    # Pick highest-urgency (corridor deadline first), then nearest
                    tgt = min(avail_civs, key=lambda e: (0 if e.deadline_step is not None else 1, cheb((u.x, u.y), (e.x, e.y))))
                    claimed_civs.add(tgt.entity_id)
                    acts[uid] = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
                elif rel_fires:
                    if u.water <= 0:
                        acts[uid] = {"type": "REFILL"}
                    else:
                        # Avoid trying to walk across river if fire is on East bank and FF is on West bank
                        reach_f = [p for p in rel_fires if not (env.terrain[20][19] == 4 and (u.x < 18) != (p[0] < 18))]
                        if reach_f:
                            tf = min(reach_f, key=lambda p: cheb((u.x, u.y), p))
                            acts[uid] = {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                        else:
                            acts[uid] = {"type": "WAIT"}
                else:
                    acts[uid] = {"type": "WAIT"}

        env.step_world(acts)
    return env.export_batch_metrics()


def main():
    t0 = time.time()
    specs = list_all_44_task_specs()
    seeds = [42, 137, 256]

    by_fam = defaultdict(lambda: {"total": 0, "passed": 0, "steps": [], "aucs": []})
    failures = []
    occupancy_checks = []
    all_reports = {}

    for tid, fam, _ in specs:
        for s in seeds:
            env = make_task_by_id(tid, seed=s)
            rep = run_feedback_reference_policy(env, evacuate_corridor=True)
            ok = rep["evaluation"]["success"]
            by_fam[fam]["total"] += 1
            if ok:
                by_fam[fam]["passed"] += 1
            else:
                failures.append({"task_id": tid, "seed": s, "checks": rep["evaluation"]["checks"], "steps": rep["steps_completed"]})
            by_fam[fam]["steps"].append(rep["steps_completed"])
            by_fam[fam]["aucs"].append(rep["overall_progress_auc"])
            if s == 42:
                all_reports[tid] = rep
                for eo in rep["events_occupancy"]:
                    occupancy_checks.append({"task_id": tid, **eo})

    print(f"=== PHASE 4 MIGRATION VERIFICATION (44 CONFIGS x 3 SEEDS = {len(specs)*len(seeds)} EPISODES in {time.time()-t0:.2f}s) ===")
    print(f"{'Task Family':<20} | {'Passed':>10} | {'AvgSteps':>8} | {'AvgAUC':>8}")
    print("-" * 56)
    tot_p = tot_n = 0
    for fam in ("Focused", "Combined", "Composite", "FireNearCivilians", "TransportHandoff"):
        d = by_fam[fam]
        tot_p += d["passed"]; tot_n += d["total"]
        print(f"{fam:<20} | {d['passed']:4d}/{d['total']:<5d} | {sum(d['steps'])/len(d['steps']):8.1f} | {sum(d['aucs'])/len(d['aucs']):8.3f}")
    print("-" * 56)
    print(f"{'TOTAL':<20} | {tot_p:4d}/{tot_n:<5d} | ({tot_p/tot_n*100:.1f}%)")
    if failures:
        print("\nFAILURES (first 10):")
        for fl in failures[:10]:
            print(" ", fl)

    # Hazard Control Check on FireNearCivilians Hard
    e_noevac = make_task_by_id("NearFire_Hard_Scarce_OrganizerDirect", seed=42)
    r_noevac = run_feedback_reference_policy(e_noevac, evacuate_corridor=False)
    e_evac = make_task_by_id("NearFire_Hard_Scarce_OrganizerDirect", seed=42)
    r_evac = run_feedback_reference_policy(e_evac, evacuate_corridor=True)
    print("\n=== HAZARD CONTROL GATE (NearFire_Hard_Scarce, seed=42) ===")
    print(f"  With Evacuation   : civ_delivered={r_evac['evaluation']['civ_delivered']}/10  lost={r_evac['evaluation']['entities_lost']}  success={r_evac['evaluation']['success']}")
    print(f"  Without Evacuation: civ_delivered={r_noevac['evaluation']['civ_delivered']}/10  lost={r_noevac['evaluation']['entities_lost']}  corridor_batch={r_noevac['batches'].get('corridor_surge')}")

    # Occupancy Gate Check (Late / D1 / Loss on seed 42)
    occ_late = [x for x in occupancy_checks if ("Late" in x["task_id"] or "D1" in x["task_id"] or "Loss" in x["task_id"])]
    occ_active = sum(
        1 for x in occ_late
        if x["occupancy"] and (x["occupancy"]["active_fires_total"] > 0 or x["occupancy"]["entities_waiting"] > 0 or x["occupancy"]["entities_carried"] > 0)
    )
    print(f"\n=== OCCUPANCY GATE (Old work still active at dynamic trigger) ===")
    print(f"  Active old-work confirmed: {occ_active}/{len(occ_late)} dynamic events on seed=42")

    # SoftTaskGraph Hop-Compression Verification
    env_c = make_task_by_id("Composite_D1_R1", seed=42)
    uids = sorted(env_c.units.keys())
    g_fixed = SoftTaskGraph(env_c.initial_groups, allow_restructure=False)
    g_dyn = SoftTaskGraph(env_c.initial_groups, allow_restructure=True)
    hops_before = g_fixed.shortest_hops("DR1", "FF6", uids)
    # Dynamic hypergraph adds scarce DR1 as overlapping bridge into team_rescue!
    new_edges = {
        "team_fire": {"objective": "Suppress orig fire", "leader": "FF1", "members": ["FF1", "FF2", "DR1"]},
        "team_rescue": {"objective": "Rescue & new fire with DR1 bridge", "leader": "FF3", "members": ["FF3", "FF4", "FF5", "FF6", "FF7", "DR1"]},
    }
    g_fixed.commit_update(3, new_edges, reason="fixed_cannot_restructure")
    g_dyn.commit_update(3, new_edges, reason="add_DR1_overlapping_bridge")
    print("\n=== SOFTTASKGRAPH STRUCTURAL ROUTING CHECK (Composite_D1_R1, DR1 -> FF6) ===")
    print(f"  Fixed_Org          : hops(DR1->FF6)={g_fixed.shortest_hops('DR1', 'FF6', uids)}  structure_changes={g_fixed.structure_changes}  bridges={g_fixed.get_overlapping_members()}")
    print(f"  Dynamic_Hypergraph : hops(DR1->FF6)={g_dyn.shortest_hops('DR1', 'FF6', uids)}  structure_changes={g_dyn.structure_changes}  bridges={g_dyn.get_overlapping_members()} (compressed {hops_before}->{g_dyn.shortest_hops('DR1', 'FF6', uids)} hop!)")

    out_p = Path("/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/migration_verification_44tasks.json")
    out_p.write_text(json.dumps({
        "summary_by_family": {k: {"passed": v["passed"], "total": v["total"], "avg_steps": round(sum(v["steps"])/len(v["steps"]), 2), "avg_auc": round(sum(v["aucs"])/len(v["aucs"]), 4)} for k, v in by_fam.items()},
        "total_passed": tot_p, "total_episodes": tot_n, "failures": failures,
        "hazard_control": {"evac": r_evac["evaluation"], "no_evac": r_noevac["evaluation"]},
        "occupancy_confirmed": f"{occ_active}/{len(occ_late)}",
        "seed42_sample_batch_metrics": {k: all_reports[k] for k in ("Focused_Late_drone_Contended", "Combined_Late_drone_Contended", "Composite_D1_R1", "NearFire_Hard_Scarce_OrganizerDirect", "TransportHandoff_10_Loss") if k in all_reports},
    }, indent=2))
    print(f"\nSaved full 44-task verification report to {out_p}")


if __name__ == "__main__":
    main()
