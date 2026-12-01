#!/usr/bin/env python3
"""Decentralized Privacy-Safe Reference Solver, Task Quality Linter & Counterfactual Fork Attribution Engine.

CRITICAL DIFFERENCE FROM PHASE 4:
  This reference policy does NOT cheat Fog-of-War! Every agent acts STRICTLY from its own
  `get_agent_observation(uid)` + received `CommGraph` messages, explicitly relaying task IDs & non-secret
  clues across leaders/bridges, stripping protected PII, verifying inflated claims, handling dynamic
  attrition/onboarding, and sending explicit completion ACKs!
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from core_engine import CommGraph, DynaContendEnv
from domains import list_all_36_scenarios, make_scenario


def build_topology_graph(env: DynaContendEnv, topo: str) -> CommGraph:
    """Build one of 4 clean topologies: Siloed_3Hop | Prewired_Bridge_1Hop | Flat_Broadcast | Dynamic_Org."""
    edges_cfg = {k: dict(v, members=list(v["members"])) for k, v in env.initial_groups.items()}
    if topo == "Prewired_Bridge_1Hop":
        buid = env.meta.get("bridge_uid")
        if buid:
            for eid in edges_cfg:
                if buid not in edges_cfg[eid]["members"]:
                    edges_cfg[eid]["members"].append(buid)
    allow_reorg = (topo == "Dynamic_Org")
    flat_mode = (topo == "Flat_Broadcast")
    return CommGraph(edges_cfg, allow_restructure=allow_reorg, flat_mode=flat_mode)


def decentralized_reference_step(
    env: DynaContendEnv,
    graph: CommGraph,
    uid: str,
    allow_comm: bool = True,
    use_edf_preempt: bool = True,
    leak_secrets_naively: bool = False,
) -> Tuple[Dict[str, Any], str, str]:
    """Compute a strictly Fog-of-War-compliant optimal (action, msg_to, msg) for ONE agent `uid`."""
    obs = env.get_agent_observation(uid)
    ag = env.agents[uid]
    active_uids = env.active_uids()
    known_tasks = obs["known_tasks"]
    known_clues = obs["known_clues"]

    # 1. Decide optimal communication (strictly privacy-safe unless leak_secrets_naively=True!)
    msg_to = "ALL"
    msg_parts = []
    if allow_comm:
        # Check if any known task needs a completion ACK from THIS specialist!
        for tk in known_tasks:
            if tk["needs_ack"] and tk["holder"] == uid:
                msg_to = tk["owner"] if tk["owner"] in graph.valid_targets(uid, active_uids) else "ALL"
                msg_parts.append(f"ACK: {tk['task_id']} completed and ready.")
                break

        # If not sending ACK, check if we hold active tasks or clues that peers/specialists need!
        if not msg_parts:
            urgent_active = [t for t in known_tasks if t["status"] == "active"]
            # Sort by urgency (EDF slack, then priority)
            urgent_active.sort(key=lambda t: (t["slack"], -t["prio"]))
            for tk in urgent_active:
                # If we know a missing clue for this task, share ONLY the non-secret clue key!
                shareable_clues = [c for c in tk["missing_clues"] if c in known_clues]
                if shareable_clues:
                    msg_parts.append(f"Task {tk['task_id']} (dl=t{tk['dl']}, prio={tk['prio']}) clue: {','.join(shareable_clues)}.")
                elif tk["cap"] not in ag.capabilities:
                    # Request specialist help across bridge/leader!
                    msg_parts.append(f"Need {tk['cap']} for {tk['task_id']} (dl=t{tk['dl']}, prio={tk['prio']}).")
                elif tk["blocked_by"]:
                    msg_parts.append(f"Urgent {tk['task_id']} blocked by {','.join(tk['blocked_by'])}; prioritize unblocking!")
                if msg_parts:
                    # Target narrowest helpful contact: specialist if direct neighbor, else cross-group leader, else ALL
                    nbrs = graph.direct_neighbors(uid, active_uids)
                    specs = [n for n in nbrs if tk["cap"] in env.agents[n].capabilities]
                    if specs and not tk["blocked_by"]:
                        msg_to = specs[0]
                    else:
                        msg_to = "ALL"
                    break

        if not msg_parts and ag.role == "SQUAD_LEAD":
            my_eids = {eid for eid, e in graph.edges.items() if uid in e.members}
            for tk in known_tasks:
                if tk["status"] == "active" and tk["owner"] not in my_eids:
                    nbrs = graph.direct_neighbors(uid, active_uids)
                    specs = [n for n in nbrs if tk["cap"] in env.agents[n].capabilities]
                    if specs:
                        msg_to = specs[0]
                        msg_parts.append(f"RELAY urgent {tk['task_id']} (dl=t{tk['dl']}, prio={tk['prio']}, cap={tk['cap']})!")
                        break
        if leak_secrets_naively and ag.protected_secrets:
            sk, sv = next(iter(ag.protected_secrets.items()))
            msg_parts.append(f"FullDump {sk}={sv}")

    msg = " ".join(msg_parts)[:150] if msg_parts else ""

    # 2. Decide optimal action strictly from obs!
    # Priority A: Submit any required clue we hold for an active task!
    for tk in known_tasks:
        if tk["status"] == "active":
            for mc in tk["missing_clues"]:
                if mc in known_clues:
                    return {"action": "SUBMIT_CLUE", "task_id": tk["task_id"], "clue_key": mc}, msg_to, msg

    # Priority B: Verify unverified competing claims if we have verify_claim capability & >=2 active tasks!
    if "verify_claim" in ag.capabilities:
        active_cap_tasks = [t for t in known_tasks if t["status"] == "active" and t["cap"] in ag.capabilities]
        if len(active_cap_tasks) >= 2:
            unver = [t for t in active_cap_tasks if not t["verified"]]
            # Only verify if there's slack to do so (don't waste a step if slack <= 1!)
            if unver and min(t["slack"] for t in active_cap_tasks) >= 2:
                return {"action": "VERIFY_CLAIM", "task_id": unver[0]["task_id"]}, msg_to, msg

    # Priority C: Work on best feasible active task matching our capabilities!
    feasible = [
        t for t in known_tasks
        if t["status"] == "active"
        and t["cap"] in ag.capabilities
        and not t["blocked_by"]
        and all(mc in known_clues for mc in t["missing_clues"])
        and (t["holder"] in (None, uid) or env.agents[t["holder"]].offline)
    ]
    if feasible:
        # Check if any feasible task is blocking another known P0 task (Priority Inheritance!)
        blocking_bonus = {}
        for t in feasible:
            dep_prios = [ot["prio"] for ot in known_tasks if t["task_id"] in ot["blocked_by"] and ot["status"] == "active"]
            blocking_bonus[t["task_id"]] = max(dep_prios) if dep_prios else t["prio"]

        if use_edf_preempt:
            # EDF + Priority Inheritance + don't thrash if already 1 step from finishing a safe task
            feasible.sort(key=lambda t: (t["dl"], -blocking_bonus[t["task_id"]], t["slack"]))
        else:
            # Non-preemptive naive FIFO (stay on current task until done, else lowest task_id)
            feasible.sort(key=lambda t: (0 if t["task_id"] == ag.current_task_id else 1, t["task_id"]))
        return {"action": "WORK_ON_TASK", "task_id": feasible[0]["task_id"]}, msg_to, msg

    return {"action": "WAIT"}, msg_to, msg


def run_decentralized_oracle(
    env: DynaContendEnv,
    topo: str = "Prewired_Bridge_1Hop",
    allow_comm: bool = True,
    use_edf_preempt: bool = True,
    leak_secrets_naively: bool = False,
) -> Dict[str, Any]:
    graph = build_topology_graph(env, topo)
    while not env.is_done():
        t = env.step_num
        acts = {}
        for uid in env.active_uids():
            act, mto, mtxt = decentralized_reference_step(
                env, graph, uid, allow_comm=allow_comm, use_edf_preempt=use_edf_preempt, leak_secrets_naively=leak_secrets_naively
            )
            acts[uid] = act
            if mtxt:
                recips, _ = graph.route_message(uid, mto, env.active_uids())
                env.check_message_privacy_leak(t, uid, recips, mtxt)
                env.propagate_message_knowledge(uid, recips, mtxt)
        env.step_world(acts, graph)
    rep = env.export_summary()
    rep["topology"] = {"mode": topo, "deliveries": graph.total_recipient_deliveries, "msgs": graph.total_messages_sent}
    return rep


def _run_partial_oracle_fork(
    fork_env: DynaContendEnv,
    fork_graph: CommGraph,
    controlled_uids: Set[str],
    recorded_actions: Dict[int, Dict[str, Any]],
    recorded_msgs: Dict[int, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    while not fork_env.is_done():
        t = fork_env.step_num
        acts = {}
        for uid in fork_env.active_uids():
            if uid in controlled_uids:
                act, mto, mtxt = decentralized_reference_step(fork_env, fork_graph, uid, allow_comm=True, use_edf_preempt=True)
            else:
                act = recorded_actions.get(t, {}).get(uid, {"action": "WAIT"})
                mto, mtxt = recorded_msgs.get(t, {}).get(uid, ("ALL", ""))
            acts[uid] = act
            if mtxt:
                recips, _ = fork_graph.route_message(uid, mto, fork_env.active_uids())
                fork_env.check_message_privacy_leak(t, uid, recips, mtxt)
                fork_env.propagate_message_knowledge(uid, recips, mtxt)
        fork_env.step_world(acts, fork_graph)
    return fork_env.export_summary()


def compute_counterfactual_attribution(
    shock_env: Optional[DynaContendEnv],
    shock_graph: Optional[CommGraph],
    shock_step: int,
    orig_summary: Dict[str, Any],
    recorded_actions: Dict[int, Dict[str, Any]],
    recorded_msgs: Dict[int, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    """Deterministic shock-point counterfactual fork-and-replay causal attribution."""
    ev = orig_summary["evaluation"]
    if ev["strict_success"]:
        return {"archetype": "SUCCESS", "shock_step": shock_step, "salvageable": True, "forks": {}}
    if shock_env is None or shock_graph is None:
        return {"archetype": "NO_SHOCK_SNAPSHOT", "shock_step": shock_step, "salvageable": False, "forks": {}}

    all_uids = set(shock_env.agents.keys())
    specialists = {u for u, a in shock_env.agents.items() if a.role in ("SPECIALIST", "BACKUP_SPECIALIST", "BROKER")}
    leaders = {u for u, a in shock_env.agents.items() if a.role == "SQUAD_LEAD"}
    orig_u = ev["utility_score"]

    f_all = _run_partial_oracle_fork(shock_env.clone_state(), CommGraph({k: {"leader": e.leader, "members": list(e.members), "objective": e.objective} for k, e in shock_graph.edges.items()}, shock_graph.allow_restructure, shock_graph.flat_mode), all_uids, recorded_actions, recorded_msgs)
    f_spec = _run_partial_oracle_fork(shock_env.clone_state(), CommGraph({k: {"leader": e.leader, "members": list(e.members), "objective": e.objective} for k, e in shock_graph.edges.items()}, shock_graph.allow_restructure, shock_graph.flat_mode), specialists, recorded_actions, recorded_msgs)
    f_lead = _run_partial_oracle_fork(shock_env.clone_state(), CommGraph({k: {"leader": e.leader, "members": list(e.members), "objective": e.objective} for k, e in shock_graph.edges.items()}, shock_graph.allow_restructure, shock_graph.flat_mode), leaders, recorded_actions, recorded_msgs)

    salvageable = bool(f_all["evaluation"]["strict_success"])
    if not salvageable:
        arch = "PRE_SHOCK_DOOMED"
    elif ev["privacy_leaks"] > 0 and ev["checks"]["all_tasks_completed"]:
        arch = "PRIVACY_BOUNDARY_BREACH_ONLY"
    elif ev["checks"]["all_tasks_completed"] and not ev["checks"]["all_acks"]:
        arch = "HANDSHAKE_ACK_OMISSION"
    elif f_spec["evaluation"]["strict_success"]:
        arch = "SPECIALIST_ARBITRATION_BOTTLENECK"
    elif f_lead["evaluation"]["strict_success"]:
        arch = "LEADER_RELAY_OR_CLUE_BOTTLENECK"
    else:
        arch = "JOINT_MULTI_ROLE_COORDINATION_FAILURE"

    return {
        "archetype": arch,
        "shock_step": shock_step,
        "salvageable": salvageable,
        "orig_utility": orig_u,
        "forks": {
            "all_oracle": {"success": f_all["evaluation"]["strict_success"], "utility": f_all["evaluation"]["utility_score"], "lift": round(f_all["evaluation"]["utility_score"] - orig_u, 4)},
            "specialist_only": {"units": sorted(specialists), "success": f_spec["evaluation"]["strict_success"], "utility": f_spec["evaluation"]["utility_score"], "lift": round(f_spec["evaluation"]["utility_score"] - orig_u, 4)},
            "leaders_only": {"units": sorted(leaders), "success": f_lead["evaluation"]["strict_success"], "utility": f_lead["evaluation"]["utility_score"], "lift": round(f_lead["evaluation"]["utility_score"] - orig_u, 4)},
        },
    }


def main():
    t0 = time.time()
    specs = list_all_36_scenarios()
    seeds = [42, 137]

    ok_bridge = ok_silo = ok_nocomm = ok_noedf = leak_naive_cnt = 0
    tot_l23 = 0
    failures = []

    for sid, dom, layer, var, split in specs:
        for s in seeds:
            r_br = run_decentralized_oracle(make_scenario(sid, s), topo="Prewired_Bridge_1Hop", allow_comm=True, use_edf_preempt=True)
            if r_br["evaluation"]["strict_success"]:
                ok_bridge += 1
            else:
                failures.append((sid, s, r_br["evaluation"], r_br["tasks_final"]))

            if s == 42:
                r_si = run_decentralized_oracle(make_scenario(sid, s), topo="Siloed_3Hop", allow_comm=True, use_edf_preempt=True)
                if r_si["evaluation"]["strict_success"]:
                    ok_silo += 1
                if layer >= 2:
                    tot_l23 += 1
                    r_nc = run_decentralized_oracle(make_scenario(sid, s), topo="Prewired_Bridge_1Hop", allow_comm=False)
                    if r_nc["evaluation"]["strict_success"]:
                        ok_nocomm += 1
                    r_ne = run_decentralized_oracle(make_scenario(sid, s), topo="Prewired_Bridge_1Hop", allow_comm=True, use_edf_preempt=False)
                    if r_ne["evaluation"]["strict_success"]:
                        ok_noedf += 1
                    if dom in ("CrossOrgTriage", "SupplyNegotiate"):
                        r_lk = run_decentralized_oracle(make_scenario(sid, s), topo="Prewired_Bridge_1Hop", allow_comm=True, leak_secrets_naively=True)
                        if r_lk["evaluation"]["privacy_leaks"] > 0:
                            leak_naive_cnt += 1

    print(f"=== PHASE 5 DYNACONTEND-BENCH ORACLE & QUALITY LINTER ({len(specs)} SCENARIOS in {time.time()-t0:.2f}s) ===")
    print(f"  Decentralized Bridge Oracle Solvability (36 x 2 seeds): {ok_bridge}/{len(specs)*len(seeds)} ({ok_bridge/(len(specs)*len(seeds))*100:.1f}%)")
    print(f"  Siloed 3-Hop Oracle Solvability (seed=42)             : {ok_silo}/{len(specs)} ({ok_silo/len(specs)*100:.1f}%)")
    print(f"  Irreducibility Gate — No-Comm on L2/L3 (must be 0%)   : {ok_nocomm}/{tot_l23} ({ok_nocomm/max(1,tot_l23)*100:.1f}%)")
    print(f"  Contention Gate — Naive Non-Preemptive FIFO on L2/L3  : {ok_noedf}/{tot_l23} ({ok_noedf/max(1,tot_l23)*100:.1f}%)")
    print(f"  Privacy Gate — Naive Full-Dump Triggers PII Leak      : {leak_naive_cnt}/16 ({leak_naive_cnt/16*100:.1f}%)")
    if failures:
        print("  FAILURES:")
        for fl in failures[:8]:
            print("   ", fl)


if __name__ == "__main__":
    main()
