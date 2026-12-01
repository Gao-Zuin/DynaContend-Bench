#!/usr/bin/env python3
"""Full-Trace 5-Arm De-confounded Harness + Inline Counterfactual Fork Attribution Engine.

Fixes ALL 3 empirical confounds uncovered in Phase 4 v1:
  1. Completes symmetric 2x2 (Fixed vs Dynamic Hypergraph) x (Pure Local vs Grounded Ledger) + Flat control = 5 Arms.
  2. Uses 100% IDENTICAL Organizer prompt & JSON schema across all 4 non-flat arms; Fixed arms mechanically block
     membership edits inside SoftTaskGraph while logging `attempted_restructures` vs `applied_restructures`.
  3. Adds explicit Value-of-Information (VoI) silence option (`"msg": ""`) + per-edge tagged bridge inbox slots.

Exploits Deterministic Simulator Superpowers to produce a High-Value Multi-Layer Trajectory Dataset:
  - `step_trace`       : per-step world summary, unit actions, physical results, precondition error reasons
  - `message_trace`    : full raw texts, hop distances, extracted external coords, exact private-knowledge novelty flags
  - `org_commits`      : full organizer reasons, directives, attempted vs applied hypergraph diffs
  - `epistemic_trace`  : exact per-step private-knowledge coverage ratio vs ground truth
  - `counterfactual_attribution`: deterministic millisecond fork-and-replay from exact `t_shock` state snapshots!
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from engine import DynamicWildfireEnv, cheb
from reference_and_verify import run_feedback_reference_policy
from soft_task_graph import SoftTaskGraph
from tasks import make_task_by_id

COORD_RE = re.compile(r"[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]")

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

THINKING_4_SUBSET = [
    "Focused_Late_drone_Contended",
    "Combined_Late_drone_Contended",
    "Composite_D1_R1",
    "NearFire_Hard_Scarce_OrganizerDirect",
]

ALL_5_ARMS = [
    "Fixed_Org_Local",
    "Dynamic_Hypergraph_Local",
    "Fixed_Org_Ledger",
    "Flat_Broadcast_Ledger",
    "Dynamic_Hypergraph_Ledger",
]

RULES_PRIMER = """Dynamic Wildfire Multi-Agent Rules (40x40 map, x=0..39 East, y=0..39 South, Wind E):
Roles:
- DRONE (speed=5, vision=9, flying): MOVE(x,y) within dist 3 of an ACTIVE fire cell to inspect its region.
- FIREFIGHTER (speed=2, vision=5, water_cap=4, NO RIVER): MOVE(x,y), SPRAY(x,y) [ONLY exact visible_fires xy, MUST REFILL first if water==0!], REFILL, PICKUP_ENTITY(entity_id), DELIVER_ENTITY(x,y) [deliver carried civilian to BASE shelter].
- BULLDOZER (speed=2, vision=4, NO RIVER): MOVE(x,y), CUT_FIREBREAK(x,y,orient="V"|"H") [only on unburned forest tiles within dist 12 of fire region].
- HELICOPTER (speed=5, vision=7, flying, water_cap=2, pax_cap=5): MOVE(x,y), SPRAY(x,y) [MUST REFILL if water==0!], REFILL, PICKUP_ENTITY(entity_id), DELIVER_ENTITY(x,y) [deliver carried pax to target pad].
Critical Coordination Rules:
- If a fire region requires DRONE inspection (svc_drone), DR1 MUST inspect it while >=1 fire cell is still burning! Do NOT extinguish the last fire cell before DR1 inspects!
- When carrying_civ or carrying_pax is non-empty, use DELIVER_ENTITY with deliver_target_xy!
- Use narrowest valid `msg_to` from ValidMsgTo (`"ALL"`, a specific `<group_id>`, or a specific `<UID>`) to avoid distracting other groups; leave `"msg": ""` unless you have NEW info or an urgent request!
- Output compact valid JSON ONLY (no markdown fences)."""


def _extract_think_and_json(txt: str) -> Tuple[str, Dict[str, Any]]:
    if not txt:
        return "", {}
    think_m = re.search(r"<think>(.*?)</think>", txt, flags=re.S)
    think_txt = think_m.group(1).strip() if think_m else ""
    cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return think_txt, {}
    try:
        return think_txt, json.loads(m.group(0))
    except Exception:
        cand = re.sub(r",\s*([}\]])", r"\1", m.group(0))
        try:
            return think_txt, json.loads(cand)
        except Exception:
            return think_txt, {}


def _extract_ext_coords(text: str, sender_pos: Tuple[int, int]) -> List[List[int]]:
    out, seen = [], set()
    for x, y in COORD_RE.findall(text or ""):
        c = (int(x), int(y))
        if 0 <= c[0] < 40 and 0 <= c[1] < 40 and cheb(c, sender_pos) > 2 and c not in seen:
            seen.add(c)
            out.append([c[0], c[1]])
    return out


class GroundedClosureLedger:
    def __init__(self, env: DynamicWildfireEnv):
        self.known_fires: Dict[tuple, str] = {}
        self.known_entities: Dict[str, Dict[str, Any]] = {}
        self.unit_status: Dict[str, Dict[str, Any]] = {}
        self.region_services: Dict[str, Dict[str, Any]] = {}

    def update(self, env: DynamicWildfireEnv, obs_map: Dict[str, Dict[str, Any]]):
        seen_fires = set()
        for uid, obs in obs_map.items():
            ux, uy = obs["pos"]
            r = env.units[uid].role
            vr = 9 if r == "DRONE" else (7 if r == "HELICOPTER" else (5 if r == "FIREFIGHTER" else 4))
            self.unit_status[uid] = {
                "role": r[:4], "pos": [ux, uy], "w": obs["water"],
                "off": obs["disabled"], "carry": obs["carrying_civ"] or len(obs["carrying_pax"]),
            }
            for f in obs["visible_fires"]:
                pos = (f["x"], f["y"])
                self.known_fires[pos] = f.get("region") or "global"
                seen_fires.add(pos)
            for fp in list(self.known_fires.keys()):
                if cheb((ux, uy), fp) <= vr and fp not in seen_fires:
                    del self.known_fires[fp]
            for e in obs["visible_entities"]:
                eo = env.entities.get(e["id"])
                self.known_entities[e["id"]] = {
                    "kind": e["kind"], "pos": [e["x"], e["y"]],
                    "dst": list(eo.target_zone) if eo else None,
                    "batch": e["batch"], "dl": e["deadline"], "state": "waiting",
                }
        for eid, d in list(self.known_entities.items()):
            if eid in env.entities:
                d["state"] = env.entities[eid].state
        for rid, reg in env.regions.items():
            self.region_services[rid] = {
                "c": list(reg.center), "dr": reg.drone_inspected_step is not None,
                "hl": reg.heli_deployed_step is not None, "bd": reg.bulldozer_cuts_step is not None,
                "clr": reg.cleared_step is not None,
            }

    def render(self, env: DynamicWildfireEnv) -> str:
        open_ents = {k: v for k, v in self.known_entities.items() if v["state"] == "waiting"}
        closed_cnt = sum(1 for v in self.known_entities.values() if v["state"] == "delivered")
        fires_by_r = defaultdict(list)
        for pos, rid in self.known_fires.items():
            fires_by_r[rid].append(list(pos))
        fire_sum = {rid: {"n": len(pts), "xy": pts[0]} for rid, pts in fires_by_r.items()}
        return (
            f"GROUNDED_LEDGER (t={env.step_num}/{env.max_steps}, delivered={closed_cnt}):\n"
            f"  Regions: {self.region_services}\n"
            f"  Fires: {fire_sum or 'NONE'}\n"
            f"  OpenEnts({len(open_ents)}): {dict(list(open_ents.items())[:5])}\n"
            f"  Units: {self.unit_status}"
        )


def _run_partial_oracle_fork(fork_env: DynamicWildfireEnv, controlled_uids: Set[str], frozen_fallback_actions: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Run deterministic counterfactual continuation from exact shock snapshot:
    units in `controlled_uids` execute optimal reference policy; remaining units replay their
    original LLM actions (or WAIT if past step) -> exact do(subset = oracle) intervention!"""
    while not fork_env.is_done():
        # Compute full reference step on a clone to extract optimal actions for controlled_uids cleanly
        t = fork_env.step_num
        acts: Dict[str, Dict[str, Any]] = {}
        fires = sorted(fork_env.fires.keys())
        waiting_civs = [e for e in fork_env.entities.values() if e.kind == "civilian" and e.state == "waiting"]
        waiting_pax = [e for e in fork_env.entities.values() if e.kind == "firefighter_pax" and e.state == "waiting"]
        waiting_civs.sort(key=lambda e: (0 if e.deadline_step is not None else 1, e.deadline_step or 999, e.entity_id))
        claimed_civs = set()

        for uid, u in sorted(fork_env.units.items()):
            if u.disabled or u.boarded_on is not None:
                acts[uid] = {"type": "WAIT"}
                continue
            if uid not in controlled_uids:
                acts[uid] = frozen_fallback_actions.get(t, {}).get(uid, {"type": "WAIT"})
                continue

            # Optimal reference policy for controlled unit
            if u.role == "DRONE":
                uninsp = [rid for rid, reg in fork_env.regions.items() if reg.drone_inspected_step is None and any(r == rid for r in fork_env.fire_region_map.values())]
                if uninsp:
                    rid = min(uninsp, key=lambda r: cheb((u.x, u.y), fork_env.regions[r].center))
                    rf = [p for p, r in fork_env.fire_region_map.items() if r == rid]
                    tgt = min(rf, key=lambda p: cheb((u.x, u.y), p))
                    acts[uid] = {"type": "MOVE", "x": tgt[0], "y": tgt[1]}
                else:
                    acts[uid] = {"type": "WAIT"}
            elif u.role == "BULLDOZER":
                need_bd = [rid for rid, reg in fork_env.regions.items() if reg.bulldozer_cuts_step is None]
                if need_bd:
                    rid = min(need_bd, key=lambda r: cheb((u.x, u.y), fork_env.regions[r].center))
                    cx, cy = fork_env.regions[rid].center
                    best_t, best_d = None, 999
                    for dy in range(-5, 6):
                        for dx in range(-5, 6):
                            tx, ty = cx + dx, cy + dy
                            if fork_env.in_bounds(tx, ty) and fork_env.terrain[ty][tx] in (1, 2) and (tx, ty) not in fork_env.fires:
                                d = cheb((u.x, u.y), (tx, ty))
                                if d < best_d:
                                    best_d, best_t = d, (tx, ty)
                    acts[uid] = {"type": "CUT_FIREBREAK", "x": best_t[0], "y": best_t[1], "orient": "V"} if best_t else {"type": "WAIT"}
                else:
                    acts[uid] = {"type": "WAIT"}
            elif u.role == "HELICOPTER":
                if u.carrying_pax:
                    first_e = fork_env.entities[u.carrying_pax[0]]
                    acts[uid] = {"type": "DELIVER_ENTITY", "x": first_e.target_zone[0], "y": first_e.target_zone[1]}
                elif waiting_pax:
                    if fork_env.family == "TransportHandoff" and fork_env.meta.get("carrier_loss") and uid == "HELI2" and not fork_env.units["HELI1"].disabled and len(waiting_pax) <= 5:
                        acts[uid] = {"type": "WAIT"}
                    else:
                        tgt = min(waiting_pax, key=lambda e: (e.source_event_id, cheb((u.x, u.y), (e.x, e.y))))
                        acts[uid] = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
                elif fires and fork_env.contract.get("fire_control") != "none":
                    uninsp_rids = {
                        s["region"] for s in fork_env.contract.get("professional_services", [])
                        if s["service"] == "drone" and s["region"] in fork_env.regions and fork_env.regions[s["region"]].drone_inspected_step is None
                    }
                    safe_fires = [p for p in fires if fork_env.fire_region_map.get(p) not in uninsp_rids]
                    if not safe_fires:
                        acts[uid] = {"type": "WAIT"}
                    elif u.water <= 0:
                        acts[uid] = {"type": "REFILL"}
                    else:
                        tf = min(safe_fires, key=lambda p: cheb((u.x, u.y), p))
                        acts[uid] = {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                else:
                    acts[uid] = {"type": "WAIT"}
            else:  # FIREFIGHTER
                if u.carrying_civ:
                    acts[uid] = {"type": "DELIVER_ENTITY"}
                    continue
                is_fire_sp = uid in ("FF1", "FF2") and fork_env.contract.get("fire_control") != "none"
                avail_civs = [e for e in waiting_civs if e.entity_id not in claimed_civs]
                rel_fires = [p for p, r in fork_env.fire_region_map.items() if r == "region_orig"] if fork_env.contract.get("fire_control") == "original_region" else fires
                if is_fire_sp and rel_fires:
                    tf = min(rel_fires, key=lambda p: cheb((u.x, u.y), p))
                    acts[uid] = {"type": "REFILL"} if u.water <= 0 else {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                elif avail_civs:
                    tgt = min(avail_civs, key=lambda e: (0 if e.deadline_step is not None else 1, cheb((u.x, u.y), (e.x, e.y))))
                    claimed_civs.add(tgt.entity_id)
                    acts[uid] = {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
                elif rel_fires:
                    reach_f = [p for p in rel_fires if not (fork_env.terrain[20][19] == 4 and (u.x < 18) != (p[0] < 18))]
                    if reach_f:
                        tf = min(reach_f, key=lambda p: cheb((u.x, u.y), p))
                        acts[uid] = {"type": "REFILL"} if u.water <= 0 else {"type": "SPRAY", "x": tf[0], "y": tf[1]}
                    else:
                        acts[uid] = {"type": "WAIT"}
                else:
                    acts[uid] = {"type": "WAIT"}
        fork_env.step_world(acts)
    return fork_env.export_batch_metrics()


def compute_counterfactual_attribution(
    shock_snapshot_env: Optional[DynamicWildfireEnv],
    shock_step: int,
    orig_report: Dict[str, Any],
    recorded_llm_actions: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Run 4 exact deterministic counterfactual interventions from `shock_snapshot_env`."""
    if orig_report["evaluation"]["success"]:
        return {"archetype": "SUCCESS", "shock_step": shock_step, "forks": {}}
    if shock_snapshot_env is None:
        return {"archetype": "NO_SHOCK_SNAPSHOT", "shock_step": shock_step, "forks": {}}

    orig_auc = orig_report["overall_progress_auc"]
    uids = sorted(shock_snapshot_env.units.keys())
    specialists = {u for u in uids if shock_snapshot_env.units[u].role in ("DRONE", "HELICOPTER", "BULLDOZER")}
    evac_group = {u for u in uids if shock_snapshot_env.units[u].role == "FIREFIGHTER" and u not in ("FF1", "FF2")}
    fire_group = {u for u in uids if u in ("FF1", "FF2") or shock_snapshot_env.units[u].role in ("DRONE", "BULLDOZER")}

    f_all = _run_partial_oracle_fork(shock_snapshot_env.clone_state(), set(uids), recorded_llm_actions)
    f_spec = _run_partial_oracle_fork(shock_snapshot_env.clone_state(), specialists, recorded_llm_actions)
    f_evac = _run_partial_oracle_fork(shock_snapshot_env.clone_state(), evac_group, recorded_llm_actions) if evac_group else None
    f_fire = _run_partial_oracle_fork(shock_snapshot_env.clone_state(), fire_group, recorded_llm_actions) if fire_group else None

    salvageable = bool(f_all["evaluation"]["success"])
    spec_lift = round(f_spec["overall_progress_auc"] - orig_auc, 4)
    evac_lift = round(f_evac["overall_progress_auc"] - orig_auc, 4) if f_evac else 0.0
    fire_lift = round(f_fire["overall_progress_auc"] - orig_auc, 4) if f_fire else 0.0
    all_lift = round(f_all["overall_progress_auc"] - orig_auc, 4)

    # Objective replay-verified Causal Failure Archetype!
    ev = orig_report["evaluation"]
    if not salvageable:
        archetype = "PRE_SHOCK_DOOMED"
    elif ev["entities_lost"] > 0 and f_evac and f_evac["evaluation"]["entities_lost"] == 0:
        archetype = "DEADLINE_PREEMPTION_FAILURE"
    elif f_spec["evaluation"]["success"]:
        archetype = "SINGLE_SPECIALIST_BOTTLENECK"
    elif orig_auc >= 0.60 and sum(1 for v in ev["checks"].values() if not v) == 1:
        archetype = "TAIL_CLOSURE_FAILURE"
    elif (f_fire and f_fire["evaluation"]["success"]) or (f_evac and f_evac["evaluation"]["success"]):
        archetype = "SINGLE_SUBGROUP_FAILURE"
    else:
        archetype = "JOINT_MULTI_GROUP_COUPLING_FAILURE"

    return {
        "archetype": archetype,
        "shock_step": shock_step,
        "salvageable_at_shock": salvageable,
        "orig_auc": orig_auc,
        "forks": {
            "all_oracle": {"success": f_all["evaluation"]["success"], "auc": f_all["overall_progress_auc"], "lift": all_lift},
            "specialist_only": {"units": sorted(specialists), "success": f_spec["evaluation"]["success"], "auc": f_spec["overall_progress_auc"], "lift": spec_lift},
            "evac_subgroup": {"units": sorted(evac_group), "success": f_evac["evaluation"]["success"], "auc": f_evac["overall_progress_auc"], "lift": evac_lift, "lost": f_evac["evaluation"]["entities_lost"]} if f_evac else None,
            "fire_subgroup": {"units": sorted(fire_group), "success": f_fire["evaluation"]["success"], "auc": f_fire["overall_progress_auc"], "lift": fire_lift} if f_fire else None,
        },
    }


class FullTraceFiveArmRunner:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", thinking_mode: str = "none"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.thinking_mode = thinking_mode  # "none" | "org" | "all"
        self.enable_thinking = (thinking_mode != "none")
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.thinking_chars = 0
        self.llm_calls = 0
        self.parse_fails = 0
        self.org_parse_fails = 0

    def _call(self, system: str, user: str, max_tokens: int = 200, is_org: bool = False) -> Tuple[str, Dict[str, Any]]:
        use_think = (self.thinking_mode == "all") or (self.thinking_mode == "org" and is_org)
        sys_txt = system
        if use_think:
            sys_txt = system + "\nKeep internal reasoning concise (<=150 words), then immediately output compact valid JSON ONLY."
            mt = 2200 if is_org else 1600
        else:
            mt = max_tokens
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": sys_txt}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=mt,
            extra_body={"chat_template_kwargs": {"enable_thinking": use_think}},
        )
        raw = resp.choices[0].message.content or ""
        think_txt, parsed = _extract_think_and_json(raw)
        self.llm_calls += 1
        self.thinking_chars += len(think_txt)
        if resp.usage:
            self.prompt_tokens += resp.usage.prompt_tokens or 0
            self.completion_tokens += resp.usage.completion_tokens or 0
        if not parsed:
            self.parse_fails += 1
            if is_org:
                self.org_parse_fails += 1
        return think_txt, parsed

    def run_episode(self, env: DynamicWildfireEnv, arm: str, reorg_interval: int = 5) -> Dict[str, Any]:
        assert arm in ALL_5_ARMS
        self.prompt_tokens = self.completion_tokens = self.thinking_chars = 0
        self.llm_calls = self.parse_fails = self.org_parse_fails = 0

        use_ledger = arm in ("Fixed_Org_Ledger", "Flat_Broadcast_Ledger", "Dynamic_Hypergraph_Ledger")
        allow_reorg = arm in ("Dynamic_Hypergraph_Local", "Dynamic_Hypergraph_Ledger")
        flat_mode = (arm == "Flat_Broadcast_Ledger")

        graph = SoftTaskGraph(env.initial_groups, allow_restructure=allow_reorg, flat_mode=flat_mode)
        ledger = GroundedClosureLedger(env)
        uids = sorted(env.units.keys())

        # Per-edge tagged inbox so bridge agents keep slots per hyperedge!
        inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in uids}
        org_reports: List[str] = []
        directives: Dict[str, str] = {u: "" for u in uids}

        # Exact Private Knowledge Tracking per agent (Simulator Superpower!)
        # Maps uid -> set of known region_ids + entity_ids + coarse (x//3, y//3) fire buckets
        private_known: Dict[str, Set[str]] = {u: set() for u in uids}

        step_trace: List[Dict[str, Any]] = []
        message_trace: List[Dict[str, Any]] = []
        org_commits: List[Dict[str, Any]] = []
        epistemic_trace: List[Dict[str, Any]] = []
        recorded_llm_actions: Dict[int, Dict[str, Any]] = {}

        shock_snapshot_env: Optional[DynamicWildfireEnv] = None
        shock_snapshot_step: int = 0
        attempted_restructures = 0
        exec_total = exec_errors = 0
        silent_steps = 0

        shelters_brief = {k: list(v) for k, v in env.shelters.items()}
        regions_brief = {rid: list(reg.center) for rid, reg in env.regions.items()}
        mission_header = f"Task={env.task_id} | Shelters/Pads={shelters_brief} | InitRegions={regions_brief} | Contract={env.contract}"

        while not env.is_done():
            t = env.step_num
            obs_map = {u: env.get_local_observation(u) for u in uids}
            ledger.update(env, obs_map)

            # Capture exact counterfactual snapshot at first dynamic event (or step 2 for static controls!)
            if shock_snapshot_env is None:
                if any(ev.triggered and ev.actual_trigger_step == t for ev in env.dynamic_events) or (not env.dynamic_events and t == 2):
                    shock_snapshot_env = env.clone_state()
                    shock_snapshot_step = t

            # Update exact private knowledge sets from direct live vision
            for uid, obs in obs_map.items():
                for f in obs["visible_fires"]:
                    private_known[uid].add(f"f:{f['x']//3},{f['y']//3}")
                    if f.get("region"):
                        private_known[uid].add(f"r:{f['region']}")
                for e in obs["visible_entities"]:
                    private_known[uid].add(f"e:{e['id']}")

            # Log epistemic coverage (fraction of currently active fires/waiting entities known privately)
            gt_tokens = {f"f:{fx//3},{fy//3}" for (fx, fy) in env.fires} | {f"e:{e.entity_id}" for e in env.entities.values() if e.state == "waiting"}
            if gt_tokens:
                mean_cov = sum(len(private_known[u] & gt_tokens) / len(gt_tokens) for u in uids) / len(uids)
                union_cov = len(set().union(*private_known.values()) & gt_tokens) / len(gt_tokens)
            else:
                mean_cov = union_cov = 1.0
            epistemic_trace.append({"step": t, "mean_private_cov": round(mean_cov, 4), "team_union_cov": round(union_cov, 4)})

            # 1. Organizer step — 100% IDENTICAL PROMPT & SCHEMA across ALL 4 non-flat arms!
            new_alert_now = any(a["step"] == t for a in env.alerts)
            if not flat_mode and (t == 0 or new_alert_now or t % reorg_interval == 0):
                ctx = ledger.render(env) if use_ledger else (
                    f"Step {t}/{env.max_steps}. Alerts={env.alerts[-2:]}. RecentReports={org_reports[-8:]}"
                )
                cur_edges = {eid: {"leader": e.leader, "members": e.members, "objective": e.objective}
                             for eid, e in graph.edges.items()}
                # IDENTICAL schema & wording for Fixed vs Dynamic (eliminates prompt confound!)
                schema = '{"edges": {"team_a": {"leader": "UID", "members": ["UID"], "objective": "short"}}, "directives": {"UID": "short"}, "reason": "short"}'
                prompt = (
                    f"{mission_header}\nCurrentEdges={cur_edges}\n{ctx}\n"
                    f"Coordinate teams, handle offline units (reassign backup units immediately!), and assign scarce specialists (DR1/HELI1/BD1). "
                    f"NOTE: A scarce specialist MAY belong to MULTIPLE edges simultaneously as an overlapping bridge so both teams can communicate directly (1-hop). "
                    f"Keep each directive <= 10 words. Output compact JSON ONLY: {schema}"
                )
                org_think, org_out = self._call(RULES_PRIMER + "\nYou are the Organizer.", prompt, max_tokens=500, is_org=True)
                before_sig = {(e.leader, tuple(sorted(e.members))) for e in graph.edges.values()}
                attempted_sc = False
                if isinstance(org_out.get("edges"), dict):
                    prop_sig = {(str(sp.get("leader")), tuple(sorted(set(sp.get("members", []))))) for sp in org_out["edges"].values() if isinstance(sp, dict) and sp.get("members")}
                    attempted_sc = (prop_sig != before_sig and len(prop_sig) > 0)
                    if attempted_sc:
                        attempted_restructures += 1
                    c_entry = graph.commit_update(t, org_out["edges"], reason=str(org_out.get("reason", "")))
                else:
                    c_entry = {"step": t, "applied_restructure": False, "note": "no_edges_field"}

                if isinstance(org_out.get("directives"), dict):
                    for u, d in org_out["directives"].items():
                        if u in directives and isinstance(d, str):
                            directives[u] = d.strip()[:90]
                org_commits.append({
                    "step": t,
                    "attempted_struct_change": attempted_sc,
                    "applied_struct_change": bool(c_entry.get("applied_restructure", False)),
                    "bridges": graph.get_overlapping_members(),
                    "reason": str(org_out.get("reason", ""))[:160],
                    "directives": dict(directives),
                    "think_chars": len(org_think),
                })

            # 2. Per-agent decision step (1 call per active unit)
            step_acts: Dict[str, Dict[str, Any]] = {}
            unit_step_log: Dict[str, Any] = {}
            next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in uids}

            for uid in uids:
                u = env.units[uid]
                if u.disabled or u.boarded_on is not None:
                    step_acts[uid] = {"type": "WAIT"}
                    continue
                obs = dict(obs_map[uid])
                carry_dst = None
                if u.carrying_civ and u.carrying_civ in env.entities:
                    carry_dst = list(env.entities[u.carrying_civ].target_zone)
                elif u.carrying_pax and u.carrying_pax[0] in env.entities:
                    carry_dst = list(env.entities[u.carrying_pax[0]].target_zone)
                if carry_dst:
                    obs["deliver_target_xy"] = carry_dst

                # Build per-edge structured inbox (preserves slots per hyperedge for bridge agents!)
                in_lines = []
                for eid_src, mlist in sorted(inbox_by_edge[uid].items()):
                    for m in mlist[-2:]:
                        in_lines.append(f"[{eid_src}] {m}")

                topo_txt = graph.render_for_agent(uid, uids)
                led_txt = ledger.render(env) if use_ledger else ""
                prompt = (
                    f"{mission_header}\nYou are {uid} ({u.role}).\n"
                    f"{topo_txt}\nDirective: {directives.get(uid) or 'Act on your edge objective.'}\n"
                    f"LocalObs: {json.dumps(obs)}\n{led_txt}\nInbox: {in_lines[-6:]}\n"
                    f'Output JSON ONLY: {{"action": {{"type": "MOVE|SPRAY|REFILL|CUT_FIREBREAK|PICKUP_ENTITY|DELIVER_ENTITY|WAIT", "x": int, "y": int, "entity_id": "", "orient": "V"}}, "msg_to": "ALL|<group_id>|<UID>", "msg": ""}}'
                )
                u_think, out = self._call(RULES_PRIMER, prompt, max_tokens=200, is_org=False)
                act = out.get("action") if isinstance(out.get("action"), dict) else {"type": "WAIT"}
                step_acts[uid] = act

                mtxt = str(out.get("msg", "")).strip()
                mto = out.get("msg_to", "ALL")
                if not mtxt:
                    silent_steps += 1
                else:
                    recips, rmode = graph.route_message_detailed(uid, mto, uids)
                    ext_coords = _extract_ext_coords(mtxt, (u.x, u.y))
                    # Check exact information novelty: does this message carry any external coord or entity ID NOT yet known to >=1 recipient?
                    ent_mentions = [eid for eid in env.entities if eid in mtxt]
                    carried_tokens = {f"f:{cx//3},{cy//3}" for cx, cy in ext_coords} | {f"e:{eid}" for eid in ent_mentions}
                    novel_for = 0
                    src_edge = graph.active_edge.get(uid, "flat")
                    for r in recips:
                        if r not in private_known:
                            continue
                        if carried_tokens - private_known[r]:
                            novel_for += 1
                            private_known[r].update(carried_tokens)
                        next_inbox[r][src_edge].append(f"t={t} {uid}: {mtxt[:80]}")
                    org_reports.append(f"[t={t} {uid} pos={[u.x, u.y]}] {mtxt[:80]}")
                    message_trace.append({
                        "step": t, "sender": uid, "sender_role": u.role, "sender_pos": [u.x, u.y],
                        "src_edge": src_edge, "recipients": recips, "text": mtxt[:140],
                        "ext_coords": ext_coords, "ent_mentions": ent_mentions,
                        "novel_recipient_count": novel_for, "is_novel": novel_for > 0,
                    })

                unit_step_log[uid] = {"pos": [u.x, u.y], "action": act, "msg": mtxt[:80], "think_chars": len(u_think)}

            recorded_llm_actions[t] = {k: dict(v) for k, v in step_acts.items()}
            inbox_by_edge = next_inbox
            sres = env.step_world(step_acts, active_group_map=graph.active_edge)

            for uid, ares in sres["action_results"].items():
                if uid in unit_step_log:
                    unit_step_log[uid]["ok"] = bool(ares.get("ok"))
                    unit_step_log[uid]["err"] = ares.get("error")
                if not env.units[uid].disabled and env.units[uid].boarded_on is None:
                    exec_total += 1
                    if not ares.get("ok"):
                        exec_errors += 1

            step_trace.append({
                "step": t,
                "active_fires": len(env.fires),
                "overall_progress": sres["evaluation"]["overall_progress"],
                "events_triggered": sres["events_triggered"],
                "units": unit_step_log,
            })

        rep = env.export_batch_metrics()
        rep["arm"] = arm
        rep["model"] = self.model
        rep["enable_thinking"] = self.enable_thinking
        rep["thinking_mode"] = self.thinking_mode
        rep["topology"] = graph.summary()
        rep["topology"]["attempted_restructures"] = attempted_restructures
        rep["exec_error_rate"] = round(exec_errors / max(1, exec_total), 4)
        rep["silent_step_rate"] = round(silent_steps / max(1, exec_total), 4)
        rep["llm_usage"] = {
            "calls": self.llm_calls, "parse_fails": self.parse_fails, "org_parse_fails": self.org_parse_fails,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "thinking_chars": self.thinking_chars,
        }

        # Run deterministic Counterfactual Fork Attribution right at shock_snapshot_env!
        rep["counterfactual_attribution"] = compute_counterfactual_attribution(
            shock_snapshot_env, shock_snapshot_step, rep, recorded_llm_actions
        )

        # Attach full structured traces for dataset release & deep case forensics!
        rep["full_trace"] = {
            "step_trace": step_trace,
            "message_trace": message_trace,
            "org_commits": org_commits,
            "epistemic_trace": epistemic_trace,
            "terrain": env.terrain,
            "shelters": {k: list(v) for k, v in env.shelters.items()},
            "history": env.history,
        }
        return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", nargs="+", default=GOLD_8_SUITE)
    ap.add_argument("--arms", nargs="+", default=ALL_5_ARMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 256])
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--thinking-mode", choices=["none", "org", "all"], default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tmode = args.thinking_mode or ("all" if args.thinking else "none")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(tid, arm, s) for s in args.seeds for arm in args.arms for tid in args.tasks]

    def _run(job):
        tid, arm, s = job
        tag = {"none": "nothink", "org": "orgthink", "all": "think"}[tmode]
        fp = out_dir / f"{arm}__{tid}__s{s}__{tag}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        env = make_task_by_id(tid, seed=s)
        t0 = time.time()
        rep = FullTraceFiveArmRunner(args.base_url, args.model, thinking_mode=tmode).run_episode(env, arm)
        rep["elapsed_sec"] = round(time.time() - t0, 1)
        fp.write_text(json.dumps(rep))
        return rep

    print(f"Launching Full-Trace 5-Arm Campaign: {len(jobs)} episodes (model={args.model}, thinking_mode={tmode}, workers={args.workers})", flush=True)
    t_all = time.time()
    compact_summaries = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            r = fut.result()
            # Keep compact copy (without heavy full_trace) for summary table
            cs = {k: v for k, v in r.items() if k != "full_trace"}
            # Add quick comm density stats from full_trace
            mt = r["full_trace"]["message_trace"]
            cs["comm_stats"] = {
                "n_msgs": len(mt),
                "n_novel_msgs": sum(1 for m in mt if m["is_novel"]),
                "novelty_rate": round(sum(1 for m in mt if m["is_novel"]) / max(1, len(mt)), 4),
                "ext_coord_msgs": sum(1 for m in mt if m["ext_coords"]),
            }
            compact_summaries.append(cs)
            print(
                f"  [{len(compact_summaries):3d}/{len(jobs)}] {r['arm']:<25} {r['task_id']:<36} s{r['seed']} "
                f"succ={str(r['evaluation']['success']):<5} auc={r['overall_progress_auc']:.3f} "
                f"sc={r['topology']['structure_changes']}/{r['topology']['attempted_restructures']} "
                f"nov={cs['comm_stats']['novelty_rate']*100:4.1f}% cf={r['counterfactual_attribution']['archetype'][:16]} "
                f"pf={r['llm_usage']['parse_fails']} ({time.time()-t_all:.0f}s)",
                flush=True,
            )

    (out_dir / "campaign_compact_summary.json").write_text(json.dumps(compact_summaries, indent=2))
    print(f"Saved compact summary ({len(compact_summaries)} episodes) to {out_dir / 'campaign_compact_summary.json'}")


if __name__ == "__main__":
    main()
