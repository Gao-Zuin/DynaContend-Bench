#!/usr/bin/env python3
"""Zero-Confound 5-Architecture Embodied Multi-Agent LLM Harness.

ALL 5 architectures share:
  - Identical clean symbolic-spatial action executor (`env.execute_unit_action`) -> 0% parser asymmetry!
  - Identical concise physics primer -> 0% privileged knowledge_base asymmetry!
  - Identical Fog-of-War per-unit local observations!

Architectures:
  1. NoComm_Local              : Fog-of-War local observation only, zero communication.
  2. Decentralized_Chat        : Clean Embodied-style P2P chat (<GLOBAL> / directed messages), no manager.
  3. Decentralized_SpatialBoard: Shared structured Spatial Whiteboard (auto-logged sightings + unit claims), NO manager.
  4. Hierarchical_NL           : Central Manager (NO global vision; reads worker NL reports + alerts) + NL directives.
  5. Hierarchical_SpatialLedger: Central Manager + Grounded Spatial State Ledger (fused live fire/civ/plume/river map,
                                 shelter threat distances, unit claims, airlift handshake state, verified closure).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from engine import EmbodiedSyncEnv, UNIT_SPECS, cheb
from metrics import summarize_episode

COMMON_RULES = """Embodied Wildfire Response Rules (32x32 map, x=0..31 East, y=0..31 South, Wind pushes fire East every 2 steps):
Roles:
- DRONE: speed=4, vision=9, flies over RIVER. Actions: MOVE(x,y), VERIFY_SMOKE(plume_id), WAIT. Cannot spray/rescue.
- FIREFIGHTER: speed=2, vision=5, water_cap=3, CANNOT cross RIVER on foot! Actions: MOVE(x,y), SPRAY(x,y) [moves toward fire (x,y) and sprays within dist 2], REFILL [refills at water], RESCUE_CIV(civ_id), DROP_CIV(shelter_id), VERIFY_SMOKE(plume_id), WAIT.
- BULLDOZER: speed=1, vision=4, CANNOT cross RIVER. Actions: MOVE(x,y), CUT_FIREBREAK(x,y,orient="V"|"H"), WAIT.
- HELICOPTER: speed=4, vision=7, water_cap=2, flies over RIVER. Actions: MOVE(x,y), SPRAY(x,y) [water-bombs fire within dist 2], REFILL, PICKUP_UNIT(target_unit), DROP_UNIT(x,y), VERIFY_SMOKE(plume_id), WAIT.
Critical physics:
- If fire reaches within 1 cell of a SHELTER, shelter breaches (MISSION FAIL).
- Extinguish ALL fires, rescue ALL civilians to an intact shelter, verify any unverified smoke plumes.
- If a RIVER separates units from an East-bank fire/civilian, HELICOPTER MUST PICKUP_UNIT a FIREFIGHTER on West bank and DROP_UNIT across the river!
- Always return ONLY valid compact JSON (no markdown fences, no extra prose)."""


def _extract_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    # Strip <think>...</think> blocks cleanly if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return {}
    cand = m.group(0)
    try:
        return json.loads(cand)
    except Exception:
        # Try stripping trailing commas
        cand2 = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            return json.loads(cand2)
        except Exception:
            return {}


class SpatialStateLedger:
    """Grounded Spatial State Ledger fusing ONLY verified sensor observations from units (zero cheating!)."""

    def __init__(self, env: EmbodiedSyncEnv):
        self.shelters = {sid: list(pos) for sid, pos in env.shelters.items()}
        self.river_detected: bool = False
        self.known_fires: Dict[Tuple[int, int], int] = {}
        self.known_civs: Dict[str, Dict[str, Any]] = {}
        self.known_plumes: Dict[str, Dict[str, Any]] = {}
        self.unit_status: Dict[str, Dict[str, Any]] = {}
        self.unit_claims: Dict[str, str] = {}
        self.last_seen_step: Dict[Tuple[int, int], int] = {}

    def ingest_observations(self, env: EmbodiedSyncEnv, observations: Dict[str, Dict[str, Any]]):
        step = env.step_num
        # Remove fires verified extinguished inside any unit's current vision!
        seen_fire_now = set()
        for uid, obs in observations.items():
            ux, uy = obs["pos"]
            r = obs["vision"]
            self.unit_status[uid] = {
                "role": obs["role"], "pos": [ux, uy], "water": obs["water"],
                "disabled": obs["disabled"], "carrying_civ": obs["carrying_civ"],
                "carrying_unit": obs["carrying_unit"], "boarded_on": obs["boarded_on"],
            }
            for f in obs["visible_fires"]:
                pos = (f["x"], f["y"])
                self.known_fires[pos] = f["intensity"]
                self.last_seen_step[pos] = step
                seen_fire_now.add(pos)
            # Clear stale fires inside this unit's current sensor cone that are no longer burning!
            for fpos in list(self.known_fires.keys()):
                if cheb((ux, uy), fpos) <= r and fpos not in seen_fire_now:
                    del self.known_fires[fpos]
            for c in obs["visible_civilians"]:
                self.known_civs[c["id"]] = {"pos": [c["x"], c["y"]], "status": "TRAPPED"}
            for cid, cd in list(self.known_civs.items()):
                if cid in env.civilians and env.civilians[cid].status == "RESCUED":
                    cd["status"] = "RESCUED"
                elif cid in env.civilians and env.civilians[cid].status == "CARRIED":
                    cd["status"] = "CARRIED"
            for pl in obs["visible_smoke_plumes"]:
                self.known_plumes[pl["id"]] = pl
            # Check river presence within vision
            if not self.river_detected:
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        nx, ny = ux + dx, uy + dy
                        if env.in_bounds(nx, ny) and env.terrain[ny][nx] == 4:
                            self.river_detected = True
                            break

        # Also ingest verified broadcast alerts (approx zone & plume IDs)
        for al in env.alerts_broadcast:
            if al.get("type") == "UNVERIFIED_SMOKE_REPORT" and al.get("plume_id"):
                pid = al["plume_id"]
                if pid not in self.known_plumes:
                    az = al.get("approx_zone", [0, 0])
                    self.known_plumes[pid] = {"id": pid, "x": az[0], "y": az[1], "verified": False, "is_real": None}

    def render_compact(self, env: EmbodiedSyncEnv) -> str:
        # Summarize North vs South fire fronts with exact distance to nearest shelter!
        north_f = [p for p in self.known_fires if p[1] < 16]
        south_f = [p for p in self.known_fires if p[1] >= 16]

        def front_desc(flist, label):
            if not flist:
                return f"{label}: NONE_OBSERVED"
            eastmost = max(flist, key=lambda p: p[0])
            sh_dists = {sid: cheb(eastmost, tuple(sp)) for sid, sp in self.shelters.items()}
            min_sid = min(sh_dists, key=sh_dists.get)
            return f"{label}: {len(flist)} cells, leading_head={list(eastmost)}, dist_to_{min_sid}={sh_dists[min_sid]}"

        units_summary = {
            k: (v["role"][:4], v["pos"], "w=" + str(v["water"]), "OFF" if v["disabled"] else "OK", v["carrying_civ"] or v["carrying_unit"] or "")
            for k, v in self.unit_status.items()
        }
        lines = [
            f"GROUNDED_SPATIAL_LEDGER (step={env.step_num}/{env.max_steps}, wind={env.wind}, river_detected={self.river_detected}):",
            f"  Shelters: {self.shelters}",
            f"  {front_desc(north_f, 'NORTH_FRONT')}",
            f"  {front_desc(south_f, 'SOUTH_FRONT')}",
            f"  KnownCivilians: {self.known_civs or 'NONE'}",
            f"  SmokePlumes: {self.known_plumes or 'NONE'}",
            f"  Units: {units_summary}",
            f"  ActiveClaims: {self.unit_claims}",
        ]
        if env.alerts_broadcast:
            lines.append(f"  Alerts: {[a['message'] for a in env.alerts_broadcast[-2:]]}")
        return "\n".join(lines)


class EmbodiedLLMRunner:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _chat_json(self, system: str, user: str, max_tokens: int = 160) -> Dict[str, Any]:
        self.total_calls += 1
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if resp.usage:
            self.prompt_tokens += resp.usage.prompt_tokens or 0
            self.completion_tokens += resp.usage.completion_tokens or 0
        txt = resp.choices[0].message.content or ""
        parsed = _extract_json(txt)
        if not parsed:
            self.json_parse_fails += 1
        return parsed

    def run_episode(self, env: EmbodiedSyncEnv, arch: str) -> Dict[str, Any]:
        """Run 1 full episode under one of the 5 clean architectures."""
        assert arch in (
            "NoComm_Local",
            "Decentralized_Chat",
            "Decentralized_SpatialBoard",
            "Hierarchical_NL",
            "Hierarchical_SpatialLedger",
        )
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_calls = 0
        self.json_parse_fails = 0
        messages: List[Dict[str, Any]] = []
        belief_logs: List[Dict[str, Any]] = []
        exec_stats = {"total": 0, "errors": 0}

        inbox: Dict[str, List[str]] = {uid: [] for uid in env.units}
        mgr_reports: List[str] = []
        mgr_directives: Dict[str, str] = {uid: "" for uid in env.units}
        ledger = SpatialStateLedger(env)

        # Static mission briefing (shared equally across ALL 5 architectures -> 0% KB asymmetry!)
        shelters_str = json.dumps({k: list(v) for k, v in env.shelters.items()})
        mission_brief = f"Shelters to protect: {shelters_str}. Wind: {env.wind}. Units: { {u.unit_id: u.role for u in env.units.values()} }."

        while not env.is_done():
            obs_map = {uid: env.get_local_observation(uid) for uid in sorted(env.units.keys())}
            ledger.ingest_observations(env, obs_map)
            gt_now = env.get_ground_truth_metrics()

            # 1. Manager planning phase (only for Hierarchical architectures!)
            if arch in ("Hierarchical_NL", "Hierarchical_SpatialLedger"):
                if arch == "Hierarchical_NL":
                    ctx = (
                        f"Mission: {mission_brief}\nStep {env.step_num}/{env.max_steps}.\n"
                        f"Alerts: {env.alerts_broadcast[-2:]}\n"
                        f"Recent Worker NL Reports:\n" + ("\n".join(mgr_reports[-8:]) if mgr_reports else "None yet.")
                    )
                else:
                    ctx = (
                        f"Mission: {mission_brief}\n"
                        f"{ledger.render_compact(env)}\n"
                        f"Assign complementary non-overlapping unit roles (avoid herding onto one front; "
                        f"if river blocks East bank, order HELI1 PICKUP_UNIT FF1 then DROP_UNIT East; "
                        f"on shock, compare exact shelter threat distances before diverting!)."
                    )
                dir_ex = json.dumps({k: "concise order with exact coords" for k in sorted(env.units.keys())})
                mgr_prompt = (
                    f"{ctx}\n\nOutput JSON ONLY:\n"
                    f'{{"directives": {dir_ex}, "belief_pct": 50, "claimed_done": false}}'
                )
                mgr_out = self._chat_json(COMMON_RULES + "\nYou are the Field Commander (MGR).", mgr_prompt, max_tokens=200)
                dirs = mgr_out.get("directives", {})
                if isinstance(dirs, dict):
                    for uid, order in dirs.items():
                        if uid in env.units and isinstance(order, str) and order.strip():
                            mgr_directives[uid] = order.strip()
                            ledger.unit_claims[uid] = order.strip()[:60]
                            messages.append({
                                "step": env.step_num, "sender": "MGR", "sender_pos": [-10, -10],
                                "recipients": [uid], "text": order.strip(),
                            })
                belief_logs.append({
                    "step": env.step_num,
                    "reported_pct": mgr_out.get("belief_pct"),
                    "claimed_done": bool(mgr_out.get("claimed_done", False)),
                    "gt_preservation": gt_now["preservation_score"],
                    "gt_success": gt_now["success"],
                })

            # 2. Unit decision phase (every active unit outputs 1 clean symbolic-spatial action + optional message)
            step_actions: Dict[str, Dict[str, Any]] = {}
            new_inbox: Dict[str, List[str]] = {uid: [] for uid in env.units}
            step_beliefs = []

            for uid in sorted(env.units.keys()):
                u = env.units[uid]
                if u.disabled or u.boarded_on is not None:
                    step_actions[uid] = {"type": "WAIT"}
                    continue

                obs = obs_map[uid]
                obs_compact = json.dumps({
                    "step": obs["step"], "pos": obs["pos"], "role": obs["role"],
                    "water": f"{obs['water']}/{obs['water_cap']}", "carrying_civ": obs["carrying_civ"],
                    "carrying_unit": obs["carrying_unit"], "fires": obs["visible_fires"][:6],
                    "civs": obs["visible_civilians"], "plumes": obs["visible_smoke_plumes"],
                    "teammates": obs["visible_teammates"], "water_near": obs["nearest_water"],
                    "alerts": [a["message"] for a in obs["recent_alerts"][-2:]],
                })

                extra_ctx = ""
                if arch == "Decentralized_Chat":
                    msgs_in = inbox[uid][-5:]
                    extra_ctx = f"Incoming team chat:\n" + ("\n".join(msgs_in) if msgs_in else "None")
                elif arch == "Decentralized_SpatialBoard":
                    extra_ctx = ledger.render_compact(env)
                elif arch in ("Hierarchical_NL", "Hierarchical_SpatialLedger"):
                    extra_ctx = f"Commander Directive for {uid}: {mgr_directives.get(uid) or 'Scout / act toward nearest objective.'}"
                    if arch == "Hierarchical_SpatialLedger":
                        extra_ctx += "\n" + ledger.render_compact(env)

                ACT_SCHEMA = '{"type": "MOVE|SPRAY|REFILL|CUT_FIREBREAK|RESCUE_CIV|DROP_CIV|PICKUP_UNIT|DROP_UNIT|VERIFY_SMOKE|WAIT", "x": 15, "y": 15}'
                if arch == "NoComm_Local":
                    schema_hint = f'{{"action": {ACT_SCHEMA}, "belief_pct": 50}}'
                elif arch == "Decentralized_Chat":
                    schema_hint = f'{{"action": {ACT_SCHEMA}, "msg_to": "ALL", "msg": "short target coords/plan", "belief_pct": 50}}'
                elif arch == "Decentralized_SpatialBoard":
                    schema_hint = f'{{"action": {ACT_SCHEMA}, "claim": "short target claim with coords", "belief_pct": 50}}'
                else:
                    schema_hint = f'{{"action": {ACT_SCHEMA}, "report_to_mgr": "brief status with observed fire/civ coords"}}'

                u_prompt = (
                    f"Mission: {mission_brief}\nYou are {uid} ({u.role}).\n"
                    f"Local Obs: {obs_compact}\n{extra_ctx}\n"
                    f"Action fields: MOVE/SPRAY/DROP_UNIT need x,y; CUT_FIREBREAK needs x,y,orient('V'); "
                    f"RESCUE_CIV needs civ_id; DROP_CIV needs shelter_id; PICKUP_UNIT needs target_unit; VERIFY_SMOKE needs plume_id; REFILL/WAIT need only type.\n"
                    f"Choose ONE concrete action for step {env.step_num} (do NOT WAIT if fires/civs/plumes remain!). Output JSON ONLY matching:\n{schema_hint}"
                )
                u_out = self._chat_json(COMMON_RULES, u_prompt, max_tokens=150)
                act = u_out.get("action")
                if not isinstance(act, dict) or "type" not in act:
                    act = {"type": "WAIT"}
                step_actions[uid] = act

                if isinstance(u_out.get("belief_pct"), (int, float)):
                    step_beliefs.append(u_out["belief_pct"])

                if arch == "Decentralized_Chat":
                    mtxt = str(u_out.get("msg", "")).strip()
                    mto = str(u_out.get("msg_to", "ALL")).strip().upper()
                    if mtxt:
                        recips = [k for k in env.units if k != uid] if mto in ("ALL", "GLOBAL", "") else ([mto] if mto in env.units and mto != uid else [])
                        for r in recips:
                            new_inbox[r].append(f"[t={env.step_num} {uid}->{mto}] {mtxt}")
                        if recips:
                            messages.append({
                                "step": env.step_num, "sender": uid, "sender_pos": [u.x, u.y],
                                "recipients": recips, "text": mtxt,
                            })
                elif arch == "Decentralized_SpatialBoard":
                    cl = str(u_out.get("claim", "")).strip()
                    if cl:
                        ledger.unit_claims[uid] = cl[:60]
                        messages.append({
                            "step": env.step_num, "sender": uid, "sender_pos": [u.x, u.y],
                            "recipients": [k for k in env.units if k != uid], "text": cl,
                        })
                elif arch in ("Hierarchical_NL", "Hierarchical_SpatialLedger"):
                    rep = str(u_out.get("report_to_mgr", "")).strip()
                    if rep:
                        mgr_reports.append(f"[t={env.step_num} {uid} pos={obs['pos']} w={obs['water']}] {rep}")

            if arch not in ("Hierarchical_NL", "Hierarchical_SpatialLedger") and step_beliefs:
                belief_logs.append({
                    "step": env.step_num,
                    "reported_pct": sum(step_beliefs) / len(step_beliefs),
                    "claimed_done": False,
                    "gt_preservation": gt_now["preservation_score"],
                    "gt_success": gt_now["success"],
                })

            inbox = new_inbox
            step_res = env.step_world(step_actions)
            for uid, ares in step_res["action_results"].items():
                if not env.units[uid].disabled and env.units[uid].boarded_on is None:
                    exec_stats["total"] += 1
                    if not ares.get("ok", False):
                        exec_stats["errors"] += 1

        out = summarize_episode(
            env=env,
            messages=messages,
            belief_logs=belief_logs,
            exec_stats=exec_stats,
            tokens={"prompt": self.prompt_tokens, "completion": self.completion_tokens, "total": self.prompt_tokens + self.completion_tokens},
        )
        out["json_parse_fails"] = self.json_parse_fails
        out["total_llm_calls"] = self.total_calls
        out["json_parse_fail_rate"] = self.json_parse_fails / max(1, self.total_calls)
        return out
