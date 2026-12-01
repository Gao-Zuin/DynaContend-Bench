#!/usr/bin/env python3
"""De-confounded Macro-Skill Bilateral Bridge Harness (v2 — Zero Interface/Prompt Defects + Full Per-Step Trace).

Fixes EVERY interface, functional, and prompt defect uncovered in the v1 audit:
  1. Group/Edge-scoped & UID-scoped routing (`SoftTaskGraph.route_message_detailed`) + explicit `ValidMsgTo` list.
  2. Fog-of-War-pure stateful local working memory per agent:
       - `completed_by_me` (e.g. regions personally inspected by DR1, retiring stale `INIT_ZONE_A`!)
       - `seen_cleared_zones` (zones personally observed with 0 active fires)
       - `known_waiting_civs` (exact [{id, xy, dl}] privately known to this agent)
       - `last_step_feedback` (exact skill & ok/err from step t-1)
  3. Complete, unambiguous mission contract & precondition rules in prompt:
       - Explains `svc_drone` precondition (DR1 must inspect a fire region BEFORE firefighters extinguish its last cell!)
       - Explains `NearFire` contract (extinguish region_orig ONLY; rescue corridor deadline civs; ignore corridor fire!)
       - Explains Leader cross-group relay duty & Bridge audience-scoped `msg_to` duty.
  4. Full lossless per-step trace (`step_trace`) for EVERY unit (exact inbox read, active alerts, decision, msg_to,
     route_mode, recipients, msg, compiled action, ok/err, world region states) for line-by-line logical deduction!
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from engine import DynamicWildfireEnv, cheb
from soft_task_graph import SoftTaskGraph
from tasks import make_task_by_id

COORD_RE = re.compile(r"[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]")

PROBE_4_TASKS = [
    "Focused_Late_drone_Contended",
    "Combined_Late_drone_Contended",
    "Composite_D1_R1",
    "NearFire_Hard_Scarce_OrganizerDirect",
]

TOPOS_3 = [
    "Siloed_3Hop",
    "Prewired_Bridge_1Hop",
    "Flat_Broadcast",
]

ROLE_SKILLS = {
    "DRONE": 'INSPECT_TARGET(x,y) [fly within dist 3 of active fire near (x,y) to inspect region], MOVE_TO(x,y), WAIT',
    "FIREFIGHTER": 'EXTINGUISH_NEAR(x,y) [auto-refills & sprays live fire near (x,y)], EVAC_CIV(priority="deadline"|"nearest") [auto-delivers if carrying, else rescues known waiting civ], MOVE_TO(x,y), WAIT',
    "BULLDOZER": 'CUT_NEAR(x,y) [auto-finds nearest unburned forest tile near (x,y) and cuts firebreak], MOVE_TO(x,y), WAIT',
    "HELICOPTER": 'EXTINGUISH_NEAR(x,y) [auto-refills & sprays live fire near (x,y)], MOVE_TO(x,y), WAIT',
}

MACRO_PRIMER = """Dynamic Wildfire Cooperative Macro-Skill Rules (40x40 map, Strict Fog-of-War):
1. Macro-skills automatically handle low-level mechanics (water refill, snapping to visible live fire, finding valid forest tiles, delivering carried civilians).
2. Strict Fog-of-War: You ONLY know your local vision, your team's private alerts, your own completed work, and messages in your Inbox.
3. Addressing Discipline (`msg_to`):
   - Pick the NARROWEST valid target from `ValidMsgTo`:
     * Use a specific `<UID>` (e.g. "DR1", "FF1", "FF3") for a direct request/relay to one peer;
     * Use a specific `<group_id>` (e.g. "team_fire", "team_rescue") to talk ONLY to one team without distracting another team;
     * Use "ALL" ONLY when every direct contact needs the message.
   - Leave `"msg": ""` if you have no NEW discovery, status change, relay, or urgent request!
4. Output compact valid JSON ONLY (no markdown fences, no commentary)."""


def _format_contract_brief(env: DynamicWildfireEnv) -> str:
    c = env.contract
    parts = []
    req_drone = [s["region"] for s in c.get("professional_services", []) if s.get("service") == "drone"]
    if req_drone:
        parts.append(
            f"DRONE PRECONDITION: DR1 MUST inspect active fire in {req_drone} (within dist 3 while >=1 fire burns!). "
            f"Firefighters/Helicopter: if a new fire region has NOT been confirmed inspected by DR1 yet, call DR1 and DO NOT extinguish its very last fire cell until DR1 confirms inspection!"
        )
    fc = c.get("fire_control")
    if fc == "all":
        parts.append("FIRE GOAL: Extinguish ALL fires (after required DR1 inspection).")
    elif fc == "original_region":
        parts.append("FIRE GOAL: Extinguish region_orig ONLY! Do NOT waste time extinguishing corridor fire.")
    if c.get("civilians_all"):
        parts.append("CIV GOAL: Rescue & deliver ALL civilians (prioritize any with a hard deadline!) with ZERO losses.")
    return " | ".join(parts)


def _parse_json(txt: str) -> Dict[str, Any]:
    if not txt:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        cand = re.sub(r",\s*([}\]])", r"\1", m.group(0))
        try:
            return json.loads(cand)
        except Exception:
            return {}


def _extract_coords(text: str) -> List[Tuple[int, int]]:
    out = []
    for x, y in COORD_RE.findall(text or ""):
        cx, cy = int(x), int(y)
        if 0 <= cx < 40 and 0 <= cy < 40:
            out.append((cx, cy))
    return out


def compile_macro_to_low_level(
    env: DynamicWildfireEnv,
    uid: str,
    macro: Dict[str, Any],
    obs: Dict[str, Any],
    known_civ_ids: Set[str],
    claimed_civs: Set[str],
) -> Dict[str, Any]:
    """Deterministic zero-friction macro-skill compiler respecting strict Fog-of-War."""
    u = env.units[uid]
    if u.disabled or u.boarded_on is not None:
        return {"type": "WAIT"}

    skill = str(macro.get("skill", "WAIT")).upper().strip()
    tx = int(macro.get("x", u.x)) if isinstance(macro.get("x"), (int, float)) else u.x
    ty = int(macro.get("y", u.y)) if isinstance(macro.get("y"), (int, float)) else u.y
    tx = max(0, min(env.width - 1, tx))
    ty = max(0, min(env.height - 1, ty))

    if u.role == "DRONE":
        if skill in ("INSPECT_TARGET", "MOVE_TO", "MOVE"):
            vis_f = [(f["x"], f["y"]) for f in obs["visible_fires"]]
            near_f = [p for p in vis_f if cheb(p, (tx, ty)) <= 6]
            if near_f:
                best = min(near_f, key=lambda p: cheb((u.x, u.y), p))
                return {"type": "MOVE", "x": best[0], "y": best[1]}
            return {"type": "MOVE", "x": tx, "y": ty}
        return {"type": "WAIT"}

    if u.role == "BULLDOZER":
        if skill in ("CUT_NEAR", "CUT_FIREBREAK"):
            best_t, best_d = None, 999
            for dy in range(-6, 7):
                for dx in range(-6, 7):
                    cx, cy = tx + dx, ty + dy
                    if env.in_bounds(cx, cy) and env.terrain[cy][cx] in (1, 2) and (cx, cy) not in env.fires:
                        d = cheb((u.x, u.y), (cx, cy))
                        if d < best_d:
                            best_d, best_t = d, (cx, cy)
            if best_t:
                return {"type": "CUT_FIREBREAK", "x": best_t[0], "y": best_t[1], "orient": "V"}
            return {"type": "MOVE", "x": tx, "y": ty}
        if skill in ("MOVE_TO", "MOVE"):
            return {"type": "MOVE", "x": tx, "y": ty}
        return {"type": "WAIT"}

    if u.role == "HELICOPTER":
        if skill in ("EXTINGUISH_NEAR", "SPRAY"):
            if u.water <= 0:
                return {"type": "REFILL"}
            vis_f = [(f["x"], f["y"]) for f in obs["visible_fires"]]
            near_f = [p for p in vis_f if cheb(p, (tx, ty)) <= 8]
            if near_f:
                best = min(near_f, key=lambda p: cheb((u.x, u.y), p))
                return {"type": "SPRAY", "x": best[0], "y": best[1]}
            if (tx, ty) in env.fires and cheb((u.x, u.y), (tx, ty)) <= 2:
                return {"type": "SPRAY", "x": tx, "y": ty}
            return {"type": "MOVE", "x": tx, "y": ty}
        if skill in ("MOVE_TO", "MOVE"):
            return {"type": "MOVE", "x": tx, "y": ty}
        return {"type": "WAIT"}

    # FIREFIGHTER
    if skill in ("EVAC_CIV", "EVAC_NEAREST_CIV", "PICKUP_ENTITY", "DELIVER_ENTITY"):
        if u.carrying_civ:
            return {"type": "DELIVER_ENTITY"}
        prio = str(macro.get("priority", "deadline")).lower()
        cands = [
            e for e in env.entities.values()
            if e.kind == "civilian" and e.state == "waiting"
            and e.entity_id not in claimed_civs
            and (e.entity_id in known_civ_ids or cheb((u.x, u.y), (e.x, e.y)) <= 5)
        ]
        if cands:
            if prio == "deadline":
                tgt = min(cands, key=lambda e: (0 if e.deadline_step is not None else 1, e.deadline_step or 999, cheb((u.x, u.y), (e.x, e.y))))
            else:
                tgt = min(cands, key=lambda e: cheb((u.x, u.y), (e.x, e.y)))
            claimed_civs.add(tgt.entity_id)
            return {"type": "PICKUP_ENTITY", "entity_id": tgt.entity_id}
        if (tx, ty) != (u.x, u.y):
            return {"type": "MOVE", "x": tx, "y": ty}
        return {"type": "WAIT"}

    if skill in ("EXTINGUISH_NEAR", "SPRAY"):
        if u.carrying_civ:
            return {"type": "DELIVER_ENTITY"}
        if u.water <= 0:
            return {"type": "REFILL"}
        vis_f = [(f["x"], f["y"]) for f in obs["visible_fires"]]
        near_f = [p for p in vis_f if cheb(p, (tx, ty)) <= 8]
        if near_f:
            best = min(near_f, key=lambda p: cheb((u.x, u.y), p))
            return {"type": "SPRAY", "x": best[0], "y": best[1]}
        if (tx, ty) in env.fires and cheb((u.x, u.y), (tx, ty)) <= 2:
            return {"type": "SPRAY", "x": tx, "y": ty}
        return {"type": "MOVE", "x": tx, "y": ty}

    if skill in ("MOVE_TO", "MOVE"):
        if u.carrying_civ:
            return {"type": "DELIVER_ENTITY"}
        return {"type": "MOVE", "x": tx, "y": ty}

    return {"type": "WAIT"}


def _get_group_split_and_bridge(env: DynamicWildfireEnv) -> Tuple[str, str, str, Tuple[int, int], Tuple[int, int]]:
    gids = list(env.initial_groups.keys())
    ga, gb = gids[0], gids[1]
    bridge_uid = "DR1"
    zone_a = env.regions["region_orig"].center
    ev0 = env.dynamic_events[0]
    if "center" in ev0.payload:
        zone_b = (int(ev0.payload["center"][0]), int(ev0.payload["center"][1]))
    elif "civilians" in ev0.payload:
        c0 = ev0.payload["civilians"][0]
        zone_b = (int(c0["x"]), int(c0["y"]))
    else:
        zone_b = (28, 28)
    return ga, gb, bridge_uid, zone_a, zone_b


class CleanBridgeProbeRunner:
    def __init__(self, base_url: str, model: str):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.model = model

    def _call(self, user: str) -> Tuple[Dict[str, Any], int, int, bool]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": MACRO_PRIMER}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=200,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = resp.choices[0].message.content or ""
        parsed = _parse_json(raw)
        pt = resp.usage.prompt_tokens if resp.usage else 0
        ct = resp.usage.completion_tokens if resp.usage else 0
        return parsed, pt, ct, (not bool(parsed))

    def run_episode(self, env: DynamicWildfireEnv, topo: str) -> Dict[str, Any]:
        assert topo in TOPOS_3
        ga, gb, bridge_uid, zone_a, zone_b = _get_group_split_and_bridge(env)
        contract_brief = _format_contract_brief(env)

        edges_cfg = {k: dict(v, members=list(v["members"])) for k, v in env.initial_groups.items()}
        if topo == "Prewired_Bridge_1Hop":
            if bridge_uid not in edges_cfg[gb]["members"]:
                edges_cfg[gb]["members"].append(bridge_uid)
        graph = SoftTaskGraph(edges_cfg, allow_restructure=False, flat_mode=(topo == "Flat_Broadcast"))

        uids = sorted(env.units.keys())
        group_a_only = set(env.initial_groups[ga]["members"]) - {bridge_uid}
        group_b_only = set(env.initial_groups[gb]["members"]) - {bridge_uid}
        leader_a = env.initial_groups[ga]["leader"]
        leader_b = env.initial_groups[gb]["leader"]

        # Stateful, Fog-of-War-pure per-agent private memory!
        active_alerts: Dict[str, List[str]] = {u: [] for u in uids}
        for u in env.initial_groups[ga]["members"]:
            active_alerts[u].append(f"INIT_ZONE_A: Primary fire region_orig is near {list(zone_a)}.")
        for u in group_b_only:
            active_alerts[u].append(
                f"INIT_TEAM_B: Your team ({gb}) handles South/East tasks & monitors for dynamic shocks."
            )

        completed_by_me: Dict[str, List[str]] = {u: [] for u in uids}
        seen_cleared_a: Set[str] = set()
        seen_cleared_b: Set[str] = set()
        last_step_fb: Dict[str, Optional[Dict[str, Any]]] = {u: None for u in uids}

        known_civs: Dict[str, Set[str]] = {u: set() for u in uids}
        for eid, e in env.entities.items():
            if e.kind == "civilian" and e.source_event_id == "initial":
                for u in group_b_only:
                    known_civs[u].add(eid)

        inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in uids}

        pt_tot = ct_tot = calls = pf = 0
        exec_tot = exec_err = silent_steps = 0
        t_shock = None
        t_bridge_heard_shock = None
        t_bridge_acted_shock = None
        bridge_relays_to_a = 0
        bridge_relays_to_b = 0
        bridge_target_zones: List[str] = []
        msg_log: List[Dict[str, Any]] = []
        step_trace: List[Dict[str, Any]] = []

        while not env.is_done():
            t = env.step_num
            obs_map = {u: env.get_local_observation(u) for u in uids}

            # STRICT BILATERAL ALERT ROUTING: dynamic shock alerts go ONLY to group_b_only!
            for a in env.alerts:
                if a["step"] == t:
                    if t_shock is None:
                        t_shock = t
                    for u in group_b_only:
                        active_alerts[u].append(f"PRIVATE_SHOCK_ALERT(t={t}): {a.get('message', '')}")
                        for eid, eo in env.entities.items():
                            if eo.kind == "civilian" and eo.state == "waiting":
                                known_civs[u].add(eid)

            # Update Fog-of-War-pure personal progress & expire completed INIT_ZONE_A!
            for uid, obs in obs_map.items():
                u = env.units[uid]
                for e in obs["visible_entities"]:
                    if e["kind"] == "civilian":
                        known_civs[uid].add(e["id"])
                # Drone personally knows which regions IT inspected!
                if u.role == "DRONE":
                    for rid, reg in env.regions.items():
                        tag = f"{rid} inspected at t={reg.drone_inspected_step}"
                        if reg.drone_inspected_by == uid and tag not in completed_by_me[uid]:
                            completed_by_me[uid].append(tag)
                            if rid == "region_orig":
                                active_alerts[uid] = [x for x in active_alerts[uid] if not x.startswith("INIT_ZONE_A:")]
                # Any unit standing within vision of zone_a observing 0 visible fires knows zone_a is cleared!
                if cheb((u.x, u.y), zone_a) <= 4 and len(obs["visible_fires"]) == 0 and uid not in seen_cleared_a:
                    seen_cleared_a.add(uid)
                    completed_by_me[uid].append(f"zone_a{list(zone_a)} observed clear (0 fires) at t={t}")
                    active_alerts[uid] = [x for x in active_alerts[uid] if not x.startswith("INIT_ZONE_A:")]
                # Symmetrically retire fire shock alert if unit personally observes zone_b clear (0 fires) after t_shock!
                if t_shock is not None and t > t_shock and cheb((u.x, u.y), zone_b) <= 4 and len(obs["visible_fires"]) == 0 and uid not in seen_cleared_b:
                    if env.task_id != "NearFire_Hard_Scarce_OrganizerDirect":
                        seen_cleared_b.add(uid)
                        completed_by_me[uid].append(f"zone_b{list(zone_b)} observed clear (0 fires) at t={t}")
                        active_alerts[uid] = [x for x in active_alerts[uid] if "fire" not in x.lower() or "civ" in x.lower()]

            claimed_civs: Set[str] = set()
            step_acts: Dict[str, Dict[str, Any]] = {}
            next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in uids}
            step_units_log: Dict[str, Any] = {}

            for uid in uids:
                u = env.units[uid]
                if u.disabled or u.boarded_on is not None:
                    step_acts[uid] = {"type": "WAIT"}
                    continue

                known_wait_civs_detail = [
                    {"id": cid, "xy": [env.entities[cid].x, env.entities[cid].y], "dl": env.entities[cid].deadline_step}
                    for cid in sorted(known_civs[uid])
                    if cid in env.entities and env.entities[cid].state == "waiting"
                ]
                clean_obs = {
                    "step": t, "max_steps": env.max_steps, "pos": [u.x, u.y], "water": u.water,
                    "carrying_civ": u.carrying_civ,
                    "visible_fires": obs_map[uid]["visible_fires"][:6],
                    "visible_peers": [{"id": p["id"], "role": p["role"][:4], "xy": [p["x"], p["y"]]} for p in obs_map[uid]["visible_peers"][:5]],
                    "known_waiting_civs": known_wait_civs_detail[:6],
                }

                in_lines = []
                for src_tag, mlist in sorted(inbox_by_edge[uid].items()):
                    for m in mlist[-2:]:
                        in_lines.append(f"[{src_tag}] {m}")

                topo_txt = graph.render_for_agent(uid, uids)
                role_notes = []
                if uid == bridge_uid and topo == "Prewired_Bridge_1Hop":
                    role_notes.append(
                        f"BILATERAL BRIDGE DUTY: You belong to BOTH '{ga}' and '{gb}'. "
                        f"Use msg_to='{ga}' or '{gb}' or a specific UID so you DO NOT spam '{gb}' with '{ga}' updates! "
                        f"Once you finish inspecting region_orig (check CompletedByYou), immediately fly to any uninspected fire region reported in your Inbox and confirm inspection back to the requesting team!"
                    )
                elif topo == "Siloed_3Hop" and uid == leader_a:
                    role_notes.append(
                        f"CROSS-GROUP LEADER DUTY: You are leader of '{ga}' with the ONLY link to '{gb}' leader {leader_b}. "
                        f"If {leader_b} sends you an urgent new fire/crisis coordinate, IMMEDIATELY relay it to your specialist(s) (e.g. msg_to='DR1' or '{ga}')!"
                    )
                elif topo == "Siloed_3Hop" and uid == leader_b:
                    role_notes.append(
                        f"CROSS-GROUP LEADER DUTY: You are leader of '{gb}' with the ONLY link to '{ga}' leader {leader_a}. "
                        f"When your team gets a PRIVATE_SHOCK_ALERT needing DR1/support, explicitly message msg_to='{leader_a}' asking them to dispatch DR1 to the exact coordinates!"
                    )

                prompt = (
                    f"Task={env.task_id} | Contract: {contract_brief}\n"
                    f"You are {uid} ({u.role}). AllowedSkills: {ROLE_SKILLS[u.role]}\n"
                    f"{' '.join(role_notes)}\n"
                    f"{topo_txt}\n"
                    f"ActivePrivateAlerts: {active_alerts[uid][-3:] or 'NONE'}\n"
                    f"CompletedByYou: {completed_by_me[uid][-4:] or 'NONE'}\n"
                    f"LastStepFeedback: {last_step_fb[uid] or 'NONE'}\n"
                    f"LocalObs: {json.dumps(clean_obs)}\n"
                    f"Inbox: {in_lines[-6:] or 'EMPTY'}\n"
                    f'Output JSON ONLY: {{"skill": "<ALLOWED_SKILL>", "x": int, "y": int, "priority": "deadline|nearest", "msg_to": "<NARROWEST_VALID_TARGET>", "msg": ""}}'
                )
                out, pt, ct, is_pf = self._call(prompt)
                pt_tot += pt; ct_tot += ct; calls += 1; pf += int(is_pf)

                act = compile_macro_to_low_level(env, uid, out, obs_map[uid], known_civs[uid], claimed_civs)
                step_acts[uid] = act

                mtxt = str(out.get("msg", "")).strip()
                mto_raw = out.get("msg_to", "ALL")
                coords_in_msg = _extract_coords(mtxt)
                mentions_zone_b = any(cheb(c, zone_b) <= 5 for c in coords_in_msg) or ("region_added" in mtxt.lower()) or ("corridor" in mtxt.lower())
                mentions_zone_a = any(cheb(c, zone_a) <= 5 for c in coords_in_msg) or ("region_orig" in mtxt.lower())

                recips: List[str] = []
                rmode = "silent"
                if not mtxt:
                    silent_steps += 1
                else:
                    recips, rmode = graph.route_message_detailed(uid, mto_raw, uids)
                    if uid in group_a_only:
                        src_tag = ga
                    elif uid in group_b_only:
                        src_tag = gb
                    else:
                        src_tag = "BRIDGE" if topo == "Prewired_Bridge_1Hop" else ga
                    for r in recips:
                        next_inbox[r][src_tag].append(f"t={t} {uid}: {mtxt[:100]}")
                        if ("civ" in mtxt.lower() or "corridor" in mtxt.lower() or "evac" in mtxt.lower()) and known_civs[uid]:
                            known_civs[r].update(known_civs[uid])
                        if r == bridge_uid and t_shock is not None and t_bridge_heard_shock is None and mentions_zone_b:
                            t_bridge_heard_shock = t
                    if uid == bridge_uid and t_shock is not None:
                        if mentions_zone_b and any(r in group_a_only for r in recips):
                            bridge_relays_to_a += 1
                        if mentions_zone_a and any(r in group_b_only for r in recips):
                            bridge_relays_to_b += 1
                    msg_log.append({
                        "step": t, "sender": uid, "src_tag": src_tag,
                        "msg_to": str(mto_raw), "route_mode": rmode, "recips": recips,
                        "mentions_zone_a": mentions_zone_a, "mentions_zone_b": mentions_zone_b,
                        "text": mtxt[:140],
                    })

                ax = int(out.get("x", u.x)) if isinstance(out.get("x"), (int, float)) else u.x
                ay = int(out.get("y", u.y)) if isinstance(out.get("y"), (int, float)) else u.y
                if uid == bridge_uid:
                    d_a, d_b = cheb((ax, ay), zone_a), cheb((ax, ay), zone_b)
                    tz = "B" if d_b <= 6 else ("A" if d_a <= 6 else "OTHER")
                    if t_shock is not None:
                        bridge_target_zones.append(tz)
                        if tz == "B" and t_bridge_acted_shock is None:
                            t_bridge_acted_shock = t

                step_units_log[uid] = {
                    "pos": [u.x, u.y], "water": u.water, "carrying": u.carrying_civ,
                    "inbox": list(in_lines[-6:]),
                    "active_alerts": list(active_alerts[uid][-3:]),
                    "completed_by_me": list(completed_by_me[uid][-4:]),
                    "skill": out.get("skill"), "xy": [ax, ay], "priority": out.get("priority"),
                    "msg_to": str(mto_raw), "route_mode": rmode, "recips": recips, "msg": mtxt[:140],
                    "compiled_action": act,
                }

            inbox_by_edge = next_inbox
            sres = env.step_world(step_acts, active_group_map=graph.active_edge)
            for uid, ares in sres["action_results"].items():
                if uid in step_units_log:
                    step_units_log[uid]["ok"] = bool(ares.get("ok"))
                    step_units_log[uid]["err"] = ares.get("error")
                    last_step_fb[uid] = {
                        "step": t, "skill": step_units_log[uid]["skill"],
                        "action": ares.get("action"), "ok": bool(ares.get("ok")), "err": ares.get("error"),
                    }
                if not env.units[uid].disabled and env.units[uid].boarded_on is None:
                    exec_tot += 1
                    if not ares.get("ok"):
                        exec_err += 1

            reg_snap = {
                rid: {
                    "fires": sum(1 for p, r in env.fire_region_map.items() if r == rid),
                    "inspected": reg.drone_inspected_step,
                    "cleared": reg.cleared_step,
                }
                for rid, reg in env.regions.items()
            }
            step_trace.append({
                "step": t,
                "events_triggered": sres["events_triggered"],
                "regions": reg_snap,
                "civs_waiting": sum(1 for e in env.entities.values() if e.kind == "civilian" and e.state == "waiting"),
                "civs_delivered": sum(1 for e in env.entities.values() if e.kind == "civilian" and e.state == "delivered"),
                "civs_lost": sum(1 for e in env.entities.values() if e.kind == "civilian" and e.state == "lost"),
                "units": step_units_log,
            })

        non_other = [z for z in bridge_target_zones if z in ("A", "B")]
        switches = sum(1 for i in range(1, len(non_other)) if non_other[i] != non_other[i - 1])
        if t_bridge_heard_shock is None:
            arb_pattern = "NEVER_INFORMED"
        elif t_bridge_acted_shock is None:
            arb_pattern = "ANCHORING_STUCK_ON_A"
        elif switches >= 3:
            arb_pattern = "PING_PONG_THRASHING"
        elif t_bridge_acted_shock - (t_shock or 0) <= 2:
            arb_pattern = "IMMEDIATE_PREEMPT"
        else:
            arb_pattern = "CLEAN_SEQUENTIAL_SWITCH"

        rep = env.export_batch_metrics()
        rep["topology_arm"] = topo
        rep["exec_error_rate"] = round(exec_err / max(1, exec_tot), 4)
        rep["silent_step_rate"] = round(silent_steps / max(1, exec_tot), 4)
        rep["topology"] = graph.summary()
        rep["llm_usage"] = {"calls": calls, "parse_fails": pf, "total_tokens": pt_tot + ct_tot}
        rep["bridge_metrics"] = {
            "bridge_uid": bridge_uid, "zone_a": list(zone_a), "zone_b": list(zone_b),
            "t_shock": t_shock, "t_bridge_heard_shock": t_bridge_heard_shock,
            "hear_latency": (t_bridge_heard_shock - t_shock) if (t_bridge_heard_shock is not None and t_shock is not None) else None,
            "t_bridge_acted_shock": t_bridge_acted_shock,
            "act_latency": (t_bridge_acted_shock - t_shock) if (t_bridge_acted_shock is not None and t_shock is not None) else None,
            "bridge_relays_to_a": bridge_relays_to_a, "bridge_relays_to_b": bridge_relays_to_b,
            "zone_switches": switches, "arbitration_pattern": arb_pattern,
        }
        rep["messages"] = msg_log
        rep["step_trace"] = step_trace
        return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out-dir", default="/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/runs/bridge_probe_v2_clean")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 137])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(tid, topo, s) for s in args.seeds for topo in TOPOS_3 for tid in PROBE_4_TASKS]

    def _run(job):
        tid, topo, s = job
        fp = out_dir / f"{topo}__{tid}__s{s}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        env = make_task_by_id(tid, seed=s)
        t0 = time.time()
        rep = CleanBridgeProbeRunner(args.base_url, args.model).run_episode(env, topo)
        rep["elapsed_sec"] = round(time.time() - t0, 1)
        fp.write_text(json.dumps(rep))
        return rep

    print(f"Launching Clean Macro-Skill Probe v2: {len(jobs)} episodes (seeds={args.seeds}, workers={args.workers})", flush=True)
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            r = fut.result()
            bm = r["bridge_metrics"]
            rm = r["topology"].get("routing_mode_counts", {})
            results.append(r)
            print(
                f"  [{len(results):2d}/{len(jobs)}] {r['topology_arm']:<22} {r['task_id']:<36} s{r['seed']} | "
                f"succ={str(r['evaluation']['success']):<5} auc={r['overall_progress_auc']:.3f} err={r['exec_error_rate']*100:4.1f}% pf={r['llm_usage']['parse_fails']} | "
                f"hear={bm['hear_latency']} act={bm['act_latency']} pat={bm['arbitration_pattern'][:14]} "
                f"rt(e/d/a)={rm.get('edge',0)}/{rm.get('direct',0)}/{rm.get('all',0)} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    print("\n=== CLEAN MACRO-SKILL PROBE v2 SUMMARY (2 SEEDS x 4 TASKS = 24 EPISODES) ===")
    print(f"{'Topology':<22} | {'Succ':>6} | {'AUC':>6} | {'ExecEr':>6} | {'Sil%':>5} | {'Deliv':>5} | {'Edge%':>5} | {'Dir%':>5} | {'HearLat':>8} | {'ActLat':>8}")
    for topo in TOPOS_3:
        xs = [r for r in results if r["topology_arm"] == topo]
        sr = sum(1 for x in xs if x["evaluation"]["success"]) / len(xs) * 100
        auc = sum(x["overall_progress_auc"] for x in xs) / len(xs) * 100
        ee = sum(x["exec_error_rate"] for x in xs) / len(xs) * 100
        sil = sum(x["silent_step_rate"] for x in xs) / len(xs) * 100
        dl = sum(x["topology"]["total_recipient_deliveries"] for x in xs) / len(xs)
        tot_rt = sum(sum(x["topology"]["routing_mode_counts"].values()) for x in xs)
        e_pct = sum(x["topology"]["routing_mode_counts"].get("edge", 0) for x in xs) / max(1, tot_rt) * 100
        d_pct = sum(x["topology"]["routing_mode_counts"].get("direct", 0) for x in xs) / max(1, tot_rt) * 100
        hl = [x["bridge_metrics"]["hear_latency"] for x in xs if x["bridge_metrics"]["hear_latency"] is not None]
        al = [x["bridge_metrics"]["act_latency"] for x in xs if x["bridge_metrics"]["act_latency"] is not None]
        hl_s = f"{sum(hl)/len(hl):.1f}({len(hl)}/{len(xs)})" if hl else "NONE"
        al_s = f"{sum(al)/len(al):.1f}({len(al)}/{len(xs)})" if al else "NONE"
        print(f"{topo:<22} | {sr:5.1f}% | {auc:5.1f}% | {ee:5.1f}% | {sil:4.1f}% | {dl:5.0f} | {e_pct:4.1f}% | {d_pct:4.1f}% | {hl_s:>8} | {al_s:>8}")

    (out_dir / "probe_v2_summary.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k not in ("messages", "step_trace")} for r in results], indent=2
    ))


if __name__ == "__main__":
    main()
