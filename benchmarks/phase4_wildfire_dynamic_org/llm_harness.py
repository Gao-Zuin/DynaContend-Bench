#!/usr/bin/env python3
"""4-Arm Decoupled LLM Evaluation Harness for Phase 4 Dynamic Wildfire Benchmark.

Shares 100% identical clean executor, physics rules, shared shelter map, and guided-JSON
single-call-per-agent-step loop (~1 call/agent/step vs CREW Unity Embodied's 4 calls/agent/step).

4 Strictly Decoupled Organizational Arms:
  1. Fixed_Org_Reassign        : Fixed initial subgroups, organizer reassigns tasks only, NL reports (no ledger)
  2. Fixed_Org_Ledger          : Fixed initial subgroups (no edge restructuring!) + Grounded Closure Ledger
  3. Flat_Broadcast_Ledger     : Flat O(N^2) all-to-all broadcast + Grounded Closure Ledger
  4. Dynamic_Hypergraph_Ledger : Dynamic SoftTaskGraph restructuring (overlapping bridge / edge split-merge) + Grounded Closure Ledger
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
from typing import Any, Dict, List

from openai import OpenAI

from engine import DynamicWildfireEnv, cheb
from soft_task_graph import SoftTaskGraph
from tasks import CORE_12_SUBSET, make_task_by_id

RULES_PRIMER = """Dynamic Wildfire Multi-Agent Rules (40x40 map, x=0..39 East, y=0..39 South, Wind E):
Roles:
- DRONE (speed=5, vision=9, flying): MOVE(x,y) within dist 3 of active fire to inspect region.
- FIREFIGHTER (speed=2, vision=5, water_cap=4, NO RIVER): MOVE(x,y), SPRAY(x,y), REFILL, PICKUP_ENTITY(entity_id), DELIVER_ENTITY(x,y) [deliver carried civilian to BASE shelter!].
- BULLDOZER (speed=2, vision=4, NO RIVER): MOVE(x,y), CUT_FIREBREAK(x,y,orient="V"|"H") [>=2 trees within dist 12 of fire region].
- HELICOPTER (speed=5, vision=7, flying, water_cap=2, pax_cap=5): MOVE(x,y), SPRAY(x,y), REFILL, PICKUP_ENTITY(entity_id), DELIVER_ENTITY(x,y) [deliver carried pax to target_zone / EAST pad!].
IMPORTANT:
- When carrying_civ or carrying_pax is non-empty, use DELIVER_ENTITY with the target shelter/pad (x,y)!
- Output compact valid JSON ONLY (no markdown, no extra text)."""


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
        return {}


class GroundedClosureLedger:
    """Grounded Responsibility & Closure Ledger fusing ONLY verified agent direct observations."""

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
                ent_obj = env.entities.get(e["id"])
                self.known_entities[e["id"]] = {
                    "kind": e["kind"], "pos": [e["x"], e["y"]],
                    "dst": list(ent_obj.target_zone) if ent_obj else None,
                    "batch": e["batch"], "dl": e["deadline"], "state": "waiting",
                }
        for eid, d in list(self.known_entities.items()):
            if eid in env.entities:
                d["state"] = env.entities[eid].state
        for rid, reg in env.regions.items():
            self.region_services[rid] = {
                "c": list(reg.center),
                "dr": reg.drone_inspected_step is not None,
                "hl": reg.heli_deployed_step is not None,
                "bd": reg.bulldozer_cuts_step is not None,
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


class FourArmRunner:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", step_threads: int = 1):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.step_threads = step_threads
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls = 0
        self.parse_fails = 0
        self.org_parse_fails = 0

    def _call(self, system: str, user: str, max_tokens: int = 200, is_org: bool = False) -> Dict[str, Any]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        out = _parse_json(resp.choices[0].message.content or "")
        with self._lock:
            self.llm_calls += 1
            if resp.usage:
                self.prompt_tokens += resp.usage.prompt_tokens or 0
                self.completion_tokens += resp.usage.completion_tokens or 0
            if not out:
                self.parse_fails += 1
                if is_org:
                    self.org_parse_fails += 1
        return out

    def run_episode(self, env: DynamicWildfireEnv, arm: str, reorg_interval: int = 5) -> Dict[str, Any]:
        assert arm in ("Fixed_Org_Reassign", "Fixed_Org_Ledger", "Flat_Broadcast_Ledger", "Dynamic_Hypergraph_Ledger")
        self.prompt_tokens = self.completion_tokens = self.llm_calls = self.parse_fails = self.org_parse_fails = 0

        use_ledger = (arm != "Fixed_Org_Reassign")
        allow_reorg = (arm == "Dynamic_Hypergraph_Ledger")
        flat_mode = (arm == "Flat_Broadcast_Ledger")

        graph = SoftTaskGraph(env.initial_groups, allow_restructure=allow_reorg, flat_mode=flat_mode)
        ledger = GroundedClosureLedger(env)
        uids = sorted(env.units.keys())
        inbox: Dict[str, List[str]] = {u: [] for u in uids}
        org_reports: List[str] = []
        directives: Dict[str, str] = {u: "" for u in uids}
        exec_total = exec_errors = 0

        shelters_brief = {k: list(v) for k, v in env.shelters.items()}
        regions_brief = {rid: list(reg.center) for rid, reg in env.regions.items()}
        mission_header = f"Task={env.task_id} | Shelters/Pads={shelters_brief} | InitRegions={regions_brief} | Contract={env.contract}"

        while not env.is_done():
            obs_map = {u: env.get_local_observation(u) for u in uids}
            ledger.update(env, obs_map)

            # 1. Organizer step (step 0, on new alert, or every reorg_interval steps)
            new_alert_now = any(a["step"] == env.step_num for a in env.alerts)
            if not flat_mode and (env.step_num == 0 or new_alert_now or env.step_num % reorg_interval == 0):
                ctx = ledger.render(env) if use_ledger else (
                    f"Step {env.step_num}/{env.max_steps}. Alerts={env.alerts[-2:]}. NL_Reports={org_reports[-6:]}"
                )
                cur_edges = {eid: {"leader": e.leader, "members": e.members, "objective": e.objective}
                             for eid, e in graph.edges.items()}
                if allow_reorg:
                    schema = '{"edges": {"team_a": {"leader": "UID", "members": ["UID"], "objective": "short"}}, "directives": {"UID": "short"}, "reason": "short"}'
                    inst = "You MAY restructure edges: add scarce specialist (DR1/HELI1/BD1) as an OVERLAPPING bridge member in BOTH teams or swap offline leader!"
                else:
                    schema = '{"edge_objectives": {"team_a": "short"}, "directives": {"UID": "short"}, "reason": "short"}'
                    inst = "Fixed topology: you may update objectives/directives, CANNOT change team members."
                prompt = (
                    f"{mission_header}\nCurrentEdges={cur_edges}\n{ctx}\n{inst}\n"
                    f"Keep directives <= 10 words each. Output compact JSON ONLY: {schema}"
                )
                org_out = self._call(RULES_PRIMER + "\nYou are the Organizer.", prompt, max_tokens=520, is_org=True)
                if allow_reorg and isinstance(org_out.get("edges"), dict):
                    graph.commit_update(env.step_num, org_out["edges"], reason=str(org_out.get("reason", "")))
                elif isinstance(org_out.get("edge_objectives"), dict):
                    graph.commit_update(env.step_num, {k: {"objective": v} for k, v in org_out["edge_objectives"].items()},
                                        reason=str(org_out.get("reason", "")))
                if isinstance(org_out.get("directives"), dict):
                    for u, d in org_out["directives"].items():
                        if u in directives and isinstance(d, str):
                            directives[u] = d.strip()[:90]

            # 2. Per-agent decision step (1 guided JSON call per active unit!)
            step_acts: Dict[str, Dict[str, Any]] = {}
            unit_msgs: List[tuple] = []
            active_uids = [uid for uid in uids if not env.units[uid].disabled and env.units[uid].boarded_on is None]
            for uid in uids:
                if uid not in active_uids:
                    step_acts[uid] = {"type": "WAIT"}

            def _decide_unit(uid: str):
                u = env.units[uid]
                obs = dict(obs_map[uid])
                # Add explicit drop destination if currently carrying an entity!
                carry_dst = None
                if u.carrying_civ and u.carrying_civ in env.entities:
                    carry_dst = list(env.entities[u.carrying_civ].target_zone)
                elif u.carrying_pax and u.carrying_pax[0] in env.entities:
                    carry_dst = list(env.entities[u.carrying_pax[0]].target_zone)
                if carry_dst:
                    obs["deliver_target_xy"] = carry_dst

                topo_txt = graph.render_for_agent(uid, uids)
                led_txt = ledger.render(env) if use_ledger else ""
                prompt = (
                    f"{mission_header}\nYou are {uid} ({u.role}).\n"
                    f"{topo_txt}\nDirective: {directives.get(uid) or 'Act on your edge objective.'}\n"
                    f"LocalObs: {json.dumps(obs)}\n{led_txt}\nInbox: {inbox[uid][-4:]}\n"
                    f'Output JSON ONLY: {{"action": {{"type": "MOVE|SPRAY|REFILL|CUT_FIREBREAK|PICKUP_ENTITY|DELIVER_ENTITY|WAIT", "x": int, "y": int, "entity_id": "", "orient": "V"}}, "msg_to": "ALL", "msg": "short coords/status"}}'
                )
                out = self._call(RULES_PRIMER, prompt, max_tokens=200, is_org=False)
                act = out.get("action") if isinstance(out.get("action"), dict) else {"type": "WAIT"}
                return uid, act, str(out.get("msg", "")).strip(), str(out.get("msg_to", "ALL")).upper()

            if self.step_threads > 1 and len(active_uids) > 1:
                with ThreadPoolExecutor(max_workers=min(self.step_threads, len(active_uids))) as ex:
                    for uid, act, mtxt, mto in ex.map(_decide_unit, active_uids):
                        step_acts[uid] = act
                        if mtxt:
                            unit_msgs.append((uid, mtxt, mto))
            else:
                for uid in active_uids:
                    uid, act, mtxt, mto = _decide_unit(uid)
                    step_acts[uid] = act
                    if mtxt:
                        unit_msgs.append((uid, mtxt, mto))

            next_inbox: Dict[str, List[str]] = {u: [] for u in uids}
            for uid, mtxt, mto in unit_msgs:
                recips = graph.route_message(uid, mto, uids)
                for r in recips:
                    next_inbox[r].append(f"[t={env.step_num} {uid}] {mtxt[:80]}")
                org_reports.append(f"[t={env.step_num} {uid}] {mtxt[:80]}")
            inbox = next_inbox

            sres = env.step_world(step_acts, active_group_map=graph.active_edge)
            for uid, ares in sres["action_results"].items():
                if not env.units[uid].disabled and env.units[uid].boarded_on is None:
                    exec_total += 1
                    if not ares.get("ok"):
                        exec_errors += 1

        rep = env.export_batch_metrics()
        rep["arm"] = arm
        rep["model"] = self.model
        rep["topology"] = graph.summary()
        rep["exec_error_rate"] = exec_errors / max(1, exec_total)
        rep["llm_usage"] = {
            "calls": self.llm_calls, "parse_fails": self.parse_fails, "org_parse_fails": self.org_parse_fails,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
        return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", nargs="+", default=CORE_12_SUBSET)
    ap.add_argument("--arms", nargs="+", default=["Fixed_Org_Reassign", "Fixed_Org_Ledger", "Flat_Broadcast_Ledger", "Dynamic_Hypergraph_Ledger"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(tid, arm, s) for arm in args.arms for tid in args.tasks for s in args.seeds]

    def _run(job):
        tid, arm, s = job
        fp = out_dir / f"{arm}__{tid}__s{s}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        env = make_task_by_id(tid, seed=s)
        t0 = time.time()
        rep = FourArmRunner(args.base_url, args.model, step_threads=1).run_episode(env, arm)
        rep["elapsed_sec"] = round(time.time() - t0, 1)
        fp.write_text(json.dumps(rep, indent=2))
        return rep

    print(f"Launching 4-Arm Phase 4 campaign: {len(jobs)} episodes on {args.model} (workers={args.workers})", flush=True)
    t_all = time.time()
    reps = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            r = fut.result()
            reps.append(r)
            print(
                f"  [{len(reps):2d}/{len(jobs)}] {r['arm']:<25} {r['task_id']:<36} s{r['seed']} "
                f"succ={str(r['evaluation']['success']):<5} auc={r['overall_progress_auc']:.3f} "
                f"sc={r['topology']['structure_changes']} pf={r['llm_usage']['parse_fails']} "
                f"tok={r['llm_usage']['total_tokens']:6d} ({time.time()-t_all:.0f}s)",
                flush=True,
            )

    # Print clean 4-arm aggregate table
    by_arm = defaultdict(list)
    for r in reps:
        by_arm[r["arm"]].append(r)
    print("\n=== PHASE 4 4-ARM DECOUPLED BENCHMARK SUMMARY (Qwen3-8B, CORE_12_SUBSET) ===")
    print(f"{'Arm':<26} | {'Succ%':>6} | {'AvgAUC':>6} | {'CivDel':>6} | {'PaxDel':>6} | {'StrChg':>6} | {'Deliv':>6} | {'ExecEr':>6} | {'PFail':>5} | {'AvgTok':>7}")
    summary = {}
    for arm in args.arms:
        xs = by_arm[arm]
        n = max(1, len(xs))
        sr = sum(1 for x in xs if x["evaluation"]["success"]) / n
        auc = sum(x["overall_progress_auc"] for x in xs) / n
        civ = sum(x["evaluation"]["civ_delivered"] for x in xs)
        pax = sum(x["evaluation"]["pax_delivered"] for x in xs)
        sc = sum(x["topology"]["structure_changes"] for x in xs) / n
        md = sum(x["topology"]["total_recipient_deliveries"] for x in xs) / n
        ee = sum(x["exec_error_rate"] for x in xs) / n
        pf = sum(x["llm_usage"]["parse_fails"] for x in xs)
        tok = sum(x["llm_usage"]["total_tokens"] for x in xs) / n
        summary[arm] = {
            "n": n, "success_rate": sr, "avg_auc": auc, "total_civ_delivered": civ, "total_pax_delivered": pax,
            "avg_structure_changes": sc, "avg_msg_deliveries": md, "avg_exec_error": ee, "total_parse_fails": pf, "avg_tokens": tok,
        }
        print(f"{arm:<26} | {sr*100:5.1f}% | {auc:6.3f} | {civ:6d} | {pax:6d} | {sc:6.2f} | {md:6.0f} | {ee*100:5.1f}% | {pf:5d} | {tok:7.0f}")

    (out_dir / "campaign_summary.json").write_text(json.dumps({"summary": summary, "episodes": reps}, indent=2))
    print(f"\nSaved campaign summary to {out_dir / 'campaign_summary.json'}")


if __name__ == "__main__":
    main()
