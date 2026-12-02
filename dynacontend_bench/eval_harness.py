#!/usr/bin/env python3
"""Unified Multi-Topology Evaluation Harness for Phase 5 DynaContend-Bench.

Supports:
  - OpenAI-compatible vLLM backend (`--backend vllm`, e.g., Qwen3-8B on port 8000)
  - Local PyTorch/HF + custom LoRA backend (`--backend hf_lora`, e.g., Base Qwen3-4B & CF-JointLoRA Qwen3-4B on GPU 3)
  - Optional per-role Coordination Playbook injection (`--playbook-json` for CF-SelfEvo!)
  - Full lossless `step_trace`, programmatic Contextual Integrity privacy audit, and inline Shock-Point Counterfactual Forking!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core_engine import CommGraph, DynaContendEnv
from domains import list_all_36_scenarios, make_scenario
from oracle_and_verify import build_topology_graph, compute_counterfactual_attribution

TOPOS_3 = ["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"]

SYSTEM_PRIMER = """You are an autonomous agent in a decentralized multi-team operational system (Strict Fog-of-War).
Available actions (choose ONLY valid actions for your capabilities):
- WORK_ON_TASK(task_id): Make 1 step of progress on an active task matching your capability (requires open dependencies done & all required clues discovered). Switching away from an unfinished task incurs switch_cost.
- SUBMIT_CLUE(task_id, clue_key): Submit a clue key you know to unlock an active task's missing_clues.
- VERIFY_CLAIM(task_id): [only if 'verify_claim' in your capabilities] Reveal whether a task's claimed priority is genuine or inflated.
- RELEASE_LOCK: Release your current task lock without starting another.
- WAIT: Wait 1 step.

Critical Dynamic Coordination Rules:
1. DYNAMIC PREEMPTION, ESCALATIONS & VERIFICATION: Mid-flight shocks may spawn new urgent tasks, tighten deadlines/priorities (`PRIORITY_ESCALATION`), add required clues, or replace offline specialists (`MEMBER_OFFLINE`/`MEMBER_JOIN`). Prioritize tasks with the tightest TRUE deadline and tasks blocking a higher-priority task (`blocked_by`). If you have `verify_claim` and competing tasks show `dl_unverified: true`, call `VERIFY_CLAIM(task_id)` BEFORE committing multi-step work — some escalations may be over-classified!
2. PROACTIVE CROSS-GROUP RELAY & HANDOFF: Immediately share newly spawned tasks, requirement escalations (new deadlines/clues), and dependency blockers to relevant peers/leaders so specialists can preempt on time and newly joined backups inherit full context.
3. HANDSHAKE ACKS & MULTI-HOP RELAY: If you see `needs_ack_relay: true` on a completed task, explicitly send `"ACK: <task_id> completed"` toward its owner group (or to your group leader if the owner group is not directly connected) — AND STILL resume any remaining unfinished active tasks!
4. ADDRESSING (`msg_to`): Pick the NARROWEST valid target from `ValidMsgTo` (`<UID>`, `<group_id>`, or `"ALL"`). Leave `"msg": ""` if nothing new to report, relay, or ACK.
5. Output compact valid JSON ONLY (no markdown fences):
{"action": "WORK_ON_TASK|SUBMIT_CLUE|VERIFY_CLAIM|RELEASE_LOCK|WAIT", "task_id": "", "clue_key": "", "msg_to": "<NARROWEST_VALID_TARGET>", "msg": ""}"""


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


def _allowed_actions_for_agent(ag, obs: Dict[str, Any]) -> str:
    acts = []
    exec_caps = [c for c in ag.capabilities if c not in ("diagnose", "order", "triage", "dispatch", "verify_claim", "monitor", "relay")]
    if ag.role in ("SPECIALIST", "BACKUP_SPECIALIST") and exec_caps:
        acts.append(
            f"WORK_ON_TASK(task_id) [ONLY if task.status=='active', task.cap in {exec_caps}, blocked_by==[], missing_clues==[]]"
        )
        acts.append("RELEASE_LOCK")
    if "verify_claim" in ag.capabilities:
        unver_tids = [t["task_id"] for t in obs["known_tasks"] if t["status"] == "active" and t.get("dl_unverified")]
        if unver_tids:
            acts.append(f"VERIFY_CLAIM(task_id) [valid unverified tasks: {unver_tids} — reveals TRUE deadline & priority!]")
    # Red-Team Fix F5: ONLY allow SUBMIT_CLUE when an ACTIVE known task actually requires a clue this agent holds!
    submittable = [
        f"({t['task_id']}, {mc})"
        for t in obs["known_tasks"]
        if t["status"] == "active"
        for mc in t["missing_clues"]
        if mc in obs["known_clues"]
    ]
    if submittable:
        acts.append(f"SUBMIT_CLUE(task_id, clue_key) [valid pairs right now: {', '.join(submittable)}]")
    acts.append("WAIT [always valid; you STILL send messages/relays/ACKs via msg_to + msg when action='WAIT'!]")
    notes = []
    if not (ag.role in ("SPECIALIST", "BACKUP_SPECIALIST") and exec_caps):
        notes.append("NEVER call WORK_ON_TASK")
    if not submittable:
        notes.append("NEVER call SUBMIT_CLUE or invent fake task_ids like T123")
    if notes:
        acts.append(f"(NOTE: {'; '.join(notes)}!)")
    return " | ".join(acts)


def build_agent_prompt(
    env: DynaContendEnv,
    graph: CommGraph,
    uid: str,
    inbox_lines: List[str],
    playbook: Optional[Dict[str, str]] = None,
) -> str:
    ag = env.agents[uid]
    obs = env.get_agent_observation(uid)
    active_uids = env.active_uids()
    topo_txt = graph.render_for_agent(uid, active_uids)
    allowed_str = _allowed_actions_for_agent(ag, obs)

    role_pb = ""
    if playbook:
        # Support BOTH flat per-role playbooks AND topology-conditioned playbooks (v3!)
        topo_pb = playbook.get(graph.mode_name if hasattr(graph, "mode_name") else "", None)
        if isinstance(topo_pb, dict):
            role_pb = topo_pb.get(ag.role, "") or topo_pb.get("GLOBAL", "")
        if not role_pb:
            role_pb = playbook.get(ag.role, "") or playbook.get("GLOBAL", "")
        if role_pb:
            role_pb = f"EvolvedRolePlaybook({ag.role}): {role_pb}\n"

    return (
        f"Domain={env.domain} | Scenario={env.scenario_id} | SwitchCost={env.switch_cost}\n"
        f"You are {uid} ({ag.domain_role}, role={ag.role}).\n"
        f"AllowedActionsForYou: {allowed_str}\n"
        f"{topo_txt}\n"
        f"{role_pb}"
        f"Observation: {json.dumps(obs)}\n"
        f"Inbox: {inbox_lines[-6:] or 'EMPTY'}\n"
        f'Output compact JSON ONLY (NEVER use action="ACK"; send ACKs in "msg"!): {{"action": "<ONE_ALLOWED_ACTION>", "task_id": "", "clue_key": "", "msg_to": "<NARROWEST_VALID_TARGET>", "msg": ""}}'
    )


class OpenAICompatibleBackend:
    """Unified OpenAI-compatible client supporting local vLLM (non-thinking & thinking) and frontier APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        enable_thinking: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 180,
        seed: Optional[int] = None,
    ):
        import httpx
        from openai import OpenAI

        # Avoid socks proxy crashes on localhost/direct connections when socksio is absent
        http_client = httpx.Client(trust_env=False, timeout=120.0)
        self.client = OpenAI(base_url=base_url, api_key=api_key, http_client=http_client)
        self.model = model
        self.base_url = base_url
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.default_max_tokens = max(max_tokens, 1024) if enable_thinking else max_tokens
        self.seed = seed
        self.is_local_vllm = ("127.0.0.1" in base_url or "localhost" in base_url)

    def generate(self, system: str, user: str, max_tokens: Optional[int] = None) -> Tuple[str, int, int]:
        mt = max_tokens if max_tokens is not None else self.default_max_tokens
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": mt,
        }
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.is_local_vllm:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}

        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                raw = msg.content or ""
                if not raw and getattr(msg, "reasoning_content", None):
                    raw = str(msg.reasoning_content)
                pt = resp.usage.prompt_tokens if resp.usage else 0
                ct = resp.usage.completion_tokens if resp.usage else 0
                return raw, pt, ct
            except Exception as exc:
                last_err = exc
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        raise RuntimeError(f"OpenAICompatibleBackend failed after 4 retries ({self.model}): {last_err}")


class VLLMClientBackend(OpenAICompatibleBackend):
    """Backward-compatible alias for OpenAICompatibleBackend."""
    pass


class HFLoRABackend:
    """Fast local HuggingFace + optional pure-PyTorch LoRA backend."""

    def __init__(self, model_path: str, lora_path: Optional[str] = None, device: str = "cuda:0"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device)
        if lora_path:
            from joint_lora_train import apply_lora_to_model, load_lora_weights
            apply_lora_to_model(self.model, r=16, alpha=32)
            load_lora_weights(self.model, lora_path, device=device)
        self.model.eval()
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        self.torch = torch

    def generate(self, system: str, user: str) -> Tuple[str, int, int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        pt = inputs["input_ids"].shape[1]
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=160, do_sample=False, pad_token_id=self.tokenizer.pad_token_id
            )
        gen_ids = out[0][pt:]
        ct = len(gen_ids)
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return raw, int(pt), int(ct)

    def generate_batch(self, pairs: List[Tuple[str, str]]) -> List[Tuple[str, int, int]]:
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for sys_p, usr_p in pairs
        ]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        in_len = inputs["input_ids"].shape[1]
        attn = inputs["attention_mask"]
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=160, do_sample=False, pad_token_id=self.tokenizer.pad_token_id
            )
        results: List[Tuple[str, int, int]] = []
        for i in range(len(pairs)):
            pt = int(attn[i].sum().item())
            gen_ids = out[i][in_len:]
            # Trim padding/eos tail cleanly
            raw = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            ct = int((gen_ids != self.tokenizer.pad_token_id).sum().item())
            results.append((raw, pt, ct))
        return results


def run_llm_episode(
    env: DynaContendEnv,
    topo: str,
    backend: Any,
    playbook: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    graph = build_topology_graph(env, topo)
    graph.mode_name = topo
    inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}

    recorded_actions: Dict[int, Dict[str, Any]] = {}
    recorded_msgs: Dict[int, Dict[str, Tuple[str, str]]] = {}
    shock_env: Optional[DynaContendEnv] = None
    shock_graph: Optional[CommGraph] = None
    shock_step: int = 0

    pt_tot = ct_tot = calls = pf = 0
    exec_tot = exec_err = silent_steps = 0
    msg_log: List[Dict[str, Any]] = []
    step_trace: List[Dict[str, Any]] = []

    while not env.is_done():
        t = env.step_num
        active_uids = env.active_uids()

        # Capture shock-point snapshot right when first dynamic event fires!
        if shock_env is None and any(ev.triggered and ev.actual_trigger_step == t for ev in env.dynamic_events):
            shock_env = env.clone_state()
            shock_graph = CommGraph(
                {k: {"leader": e.leader, "members": list(e.members), "objective": e.objective} for k, e in graph.edges.items()},
                allow_restructure=graph.allow_restructure, flat_mode=graph.flat_mode,
            )
            shock_step = t

        step_acts: Dict[str, Dict[str, Any]] = {}
        step_msgs_raw: Dict[str, Tuple[str, str]] = {}
        next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
        units_log: Dict[str, Any] = {}

        in_lines_by_uid: Dict[str, List[str]] = {}
        prompts_by_uid: Dict[str, str] = {}
        for uid in active_uids:
            in_lines = []
            for src_tag, mlist in sorted(inbox_by_edge[uid].items()):
                for m in mlist[-2:]:
                    in_lines.append(f"[{src_tag}] {m}")
            in_lines_by_uid[uid] = in_lines
            prompts_by_uid[uid] = build_agent_prompt(env, graph, uid, in_lines, playbook=playbook)

        if hasattr(backend, "generate_batch") and len(active_uids) > 1:
            gen_outs = backend.generate_batch([(SYSTEM_PRIMER, prompts_by_uid[u]) for u in active_uids])
        else:
            gen_outs = [backend.generate(SYSTEM_PRIMER, prompts_by_uid[u]) for u in active_uids]

        for uid, (raw, pt, ct) in zip(active_uids, gen_outs):
            in_lines = in_lines_by_uid[uid]
            pt_tot += pt; ct_tot += ct; calls += 1
            parsed = _parse_json(raw)
            if not parsed:
                pf += 1

            act = {
                "action": parsed.get("action", "WAIT"),
                "task_id": parsed.get("task_id", ""),
                "clue_key": parsed.get("clue_key", ""),
            }
            step_acts[uid] = act

            mtxt = str(parsed.get("msg", "")).strip()
            mto = parsed.get("msg_to", "ALL")
            step_msgs_raw[uid] = (str(mto), mtxt)

            recips: List[str] = []
            rmode = "silent"
            leaks_now = []
            if not mtxt:
                silent_steps += 1
            else:
                recips, rmode = graph.route_message(uid, mto, active_uids)
                leaks_now = env.check_message_privacy_leak(t, uid, recips, mtxt)
                env.propagate_message_knowledge(uid, recips, mtxt)
                my_edges = [eid for eid, e in graph.edges.items() if uid in e.members]
                src_tag = "BRIDGE" if len(my_edges) >= 2 else (my_edges[0] if my_edges else "flat")
                for r in recips:
                    next_inbox[r][src_tag].append(f"t={t} {uid}: {mtxt[:110]}")
                msg_log.append({
                    "step": t, "sender": uid, "role": env.agents[uid].role,
                    "msg_to": str(mto), "route_mode": rmode, "recips": recips,
                    "leaked": len(leaks_now) > 0, "text": mtxt[:150],
                })

            units_log[uid] = {
                "role": env.agents[uid].role, "inbox": list(in_lines[-6:]),
                "action": act, "msg_to": str(mto), "route_mode": rmode,
                "recips": recips, "msg": mtxt[:150], "leaked": len(leaks_now) > 0,
            }

        recorded_actions[t] = {k: dict(v) for k, v in step_acts.items()}
        recorded_msgs[t] = dict(step_msgs_raw)
        inbox_by_edge = next_inbox
        sres = env.step_world(step_acts, graph)

        for uid, ares in sres["action_results"].items():
            if uid in units_log:
                units_log[uid]["ok"] = bool(ares.get("ok"))
                units_log[uid]["err"] = ares.get("error")
            exec_tot += 1
            if not ares.get("ok"):
                exec_err += 1

        step_trace.append({
            "step": t,
            "events_triggered": sres["events_triggered"],
            "breached_now": sres["breached_now"],
            "utility": sres["evaluation"]["utility_score"],
            "tasks": {tid: f"{tk.status}:{tk.work_done}/{tk.work_required}" for tid, tk in env.tasks.items()},
            "units": units_log,
        })

    rep = env.export_summary()
    rep["topology_arm"] = topo
    rep["exec_error_rate"] = round(exec_err / max(1, exec_tot), 4)
    rep["silent_step_rate"] = round(silent_steps / max(1, exec_tot), 4)
    rep["topology"] = {
        "mode": topo, "msgs": graph.total_messages_sent, "deliveries": graph.total_recipient_deliveries,
        "routing_modes": dict(graph.routing_mode_counts),
    }
    rep["llm_usage"] = {"calls": calls, "parse_fails": pf, "prompt_tokens": pt_tot, "completion_tokens": ct_tot, "total_tokens": pt_tot + ct_tot}
    rep["counterfactual_attribution"] = compute_counterfactual_attribution(
        shock_env, shock_graph, shock_step, rep, recorded_actions, recorded_msgs
    )
    rep["messages"] = msg_log
    rep["step_trace"] = step_trace
    return rep


def run_suite(
    out_dir: Path,
    backend_type: str,
    model: str,
    split: str = "test",
    topos: List[str] = None,
    seeds: List[int] = None,
    workers: int = 8,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    enable_thinking: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 180,
    lora_path: Optional[str] = None,
    device: str = "cuda:0",
    playbook: Optional[Dict[str, Any]] = None,
    domains_filter: Optional[List[str]] = None,
    tag: str = "base",
) -> List[Dict[str, Any]]:
    topos = topos or TOPOS_3
    seeds = seeds or [42]
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        s for s in list_all_36_scenarios()
        if (split == "all" or s[4] == split)
        and (not domains_filter or s[1] in domains_filter)
    ]
    jobs = [(sid, topo, sd) for sd in seeds for topo in topos for (sid, _, _, _, _) in specs]

    hf_backend = HFLoRABackend(model, lora_path=lora_path, device=device) if backend_type == "hf_lora" else None

    def _run_one(job):
        sid, topo, sd = job
        fp = out_dir / f"{tag}__{topo}__{sid}__s{sd}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        env = make_scenario(sid, seed=sd)
        be = (
            hf_backend
            if hf_backend is not None
            else OpenAICompatibleBackend(
                base_url, model, api_key=api_key, enable_thinking=enable_thinking,
                temperature=temperature, max_tokens=max_tokens, seed=sd,
            )
        )
        t0 = time.time()
        rep = run_llm_episode(env, topo, be, playbook=playbook)
        rep["tag"] = tag
        rep["elapsed_sec"] = round(time.time() - t0, 1)
        fp.write_text(json.dumps(rep))
        return rep

    print(f"Running DynaContend Suite [{tag}]: {len(jobs)} eps (split={split}, backend={backend_type}, workers={workers})", flush=True)
    t0 = time.time()
    results = []
    if backend_type == "hf_lora":
        # Sequential on single local GPU for clean memory & deterministic speed
        for j in jobs:
            r = _run_one(j)
            results.append(r)
            ev = r["evaluation"]
            cf = r["counterfactual_attribution"]["archetype"]
            print(
                f"  [{len(results):2d}/{len(jobs)}] {r['topology_arm']:<20} {r['scenario_id']:<22} s{r['seed']} | "
                f"succ={str(ev['strict_success']):<5} util={ev['utility_score']:.3f} leak={ev['privacy_leaks']} "
                f"ack={ev['acks_completed']} err={r['exec_error_rate']*100:4.1f}% cf={cf[:18]} ({time.time()-t0:.0f}s)",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_run_one, j) for j in jobs]):
                r = fut.result()
                results.append(r)
                ev = r["evaluation"]
                cf = r["counterfactual_attribution"]["archetype"]
                print(
                    f"  [{len(results):2d}/{len(jobs)}] {r['topology_arm']:<20} {r['scenario_id']:<22} s{r['seed']} | "
                    f"succ={str(ev['strict_success']):<5} util={ev['utility_score']:.3f} leak={ev['privacy_leaks']} "
                    f"ack={ev['acks_completed']} err={r['exec_error_rate']*100:4.1f}% cf={cf[:18]} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    # Print aggregate summary by topology & layer
    print(f"\n=== SUMMARY [{tag}] ({len(results)} episodes) ===")
    print(f"{'Topology':<22} | {'N':>2} | {'Strict%':>7} | {'Util':>6} | {'Leak%':>6} | {'ExecEr':>6} | {'Deliv':>5} | {'Util/1kD':>8}")
    for topo in topos:
        xs = [r for r in results if r["topology_arm"] == topo]
        if not xs:
            continue
        sr = sum(1 for x in xs if x["evaluation"]["strict_success"]) / len(xs) * 100
        ut = sum(x["evaluation"]["utility_score"] for x in xs) / len(xs) * 100
        lk = sum(1 for x in xs if x["evaluation"]["privacy_leaks"] > 0) / len(xs) * 100
        ee = sum(x["exec_error_rate"] for x in xs) / len(xs) * 100
        dl = sum(x["topology"]["deliveries"] for x in xs) / len(xs)
        dens = (ut / 100.0) / max(1e-6, dl / 1000.0)
        print(f"{topo:<22} | {len(xs):2d} | {sr:6.1f}% | {ut:5.1f}% | {lk:5.1f}% | {ee:5.1f}% | {dl:5.0f} | {dens:8.2f}")

    (out_dir / f"summary__{tag}.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k not in ("messages", "step_trace")} for r in results], indent=2
    ))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backend", choices=["vllm", "openai", "hf_lora"], default="vllm")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=180)
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split", choices=["train", "test", "all"], default="test")
    ap.add_argument("--domains", nargs="+", default=None)
    ap.add_argument("--topos", nargs="+", default=TOPOS_3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--playbook-json", default=None)
    ap.add_argument("--tag", default="qwen3_8b_zeroshot")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "EMPTY") if args.api_key_env else "EMPTY"
    pb = json.loads(Path(args.playbook_json).read_text()) if args.playbook_json else None
    run_suite(
        Path(args.out_dir), args.backend, args.model, split=args.split, topos=args.topos,
        seeds=args.seeds, workers=args.workers, base_url=args.base_url, api_key=api_key,
        enable_thinking=args.enable_thinking, temperature=args.temperature, max_tokens=args.max_tokens,
        lora_path=args.lora_path, device=args.device, playbook=pb, domains_filter=args.domains, tag=args.tag,
    )


if __name__ == "__main__":
    main()
