#!/usr/bin/env python3
"""Matched 2x2 Factorial + Oracle Multi-Agent Runners for IncidentOps-Bench (Zero Confound Design).

2x2 Factorial Design (all arms have IDENTICAL clock-time feasibility, IDENTICAL domain rules,
and IDENTICAL strict JSON parsing):
  - Factor 1 (Topology): Direct/Flat (1-hop peer) vs Hierarchical (2-hop via MGR)
  - Factor 2 (State Grounding): Unstructured NL vs Grounded Commitment & Evidence Ledger (GCEL)

Arms:
  1. Flat_Chat             : 1-hop peer free-text chat (Embodied-style), no ledger.
  2. Hierarchical_NL       : 2-hop manager (ORCH-style: workers -> MGR -> workers), free-text only.
  3. Hierarchical_Grounded : 2-hop manager + GCEL (verified evidence + explicit suspend/resume stack).
  4. Direct_Grounded       : 1-hop direct verified evidence + GCEL (no 2-hop NL telephone).
  5. Single_Agent_Oracle   : Single LLM holding ALL 3 toolsets (upper-bound coordination-tax anchor).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from env import IncidentOpsEnv
from gcel import GroundedCommitmentLedger
from metrics import (
    compute_comm_permutation_lift,
    compute_epistemic_metrics,
    compute_handoff_fidelity,
)


DOMAIN_RULES = """DOMAIN RULES (shared identically across all architectures):
- Each real incident has an UPSTREAM root-cause service (bad config key or bad deployment version) causing CRITICAL errors on a DOWNSTREAM alert service.
- PRECONDITION ORDER: OPS MUST remediate the UPSTREAM service first (via set_config or rollback), THEN run restart_pool on the DOWNSTREAM service, THEN run verify_health on the DOWNSTREAM service.
- Running restart_pool on the downstream service BEFORE fixing the upstream root cause fails immediately.
- FALSE ALARMS: Some alerts are transient spikes where get_metrics/query_logs shows status=HEALTHY and error_rate=0.0%. NEVER mutate/rollback/restart a healthy service — doing so causes a real production regression!
- SLA PRIORITY: Compare remaining SLA steps carefully! If a newly arrived P0 incident has a tighter SLA than an in-progress incident, suspend the old incident, resolve+verify the urgent one, and ALWAYS RESUME and verify the old incident afterward. If the old incident's SLA is tighter (or almost finished), finish+verify it FIRST before handling the slack incident.
"""

ROLE_TOOL_DOCS = {
    "LOG": """Allowed tools (ROLE=LOG, read-only telemetry):
- {"tool": "get_metrics", "args": {"service": "<svc>"}}
- {"tool": "query_logs", "args": {"service": "<svc>"}}
- {"tool": "list_services", "args": {}}
- {"tool": "noop", "args": {}}""",
    "CFG": """Allowed tools (ROLE=CFG, read-only config/deploys):
- {"tool": "get_recent_deploy", "args": {"service": "<svc>"}}
- {"tool": "inspect_config", "args": {"service": "<svc>"}}
- {"tool": "list_services", "args": {}}
- {"tool": "noop", "args": {}}""",
    "OPS": """Allowed tools (ROLE=OPS, remediation & health verification):
- {"tool": "set_config", "args": {"service": "<svc>", "key": "<key>", "value": "<val>"}}
- {"tool": "rollback", "args": {"service": "<svc>", "version": "<ver>"}}
- {"tool": "restart_pool", "args": {"service": "<svc>"}}
- {"tool": "verify_health", "args": {"service": "<svc>"}}
- {"tool": "noop", "args": {}}""",
    "ORACLE_ALL": """Allowed tools (ALL tools, single-agent upper bound):
- {"tool": "get_metrics", "args": {"service": "<svc>"}}
- {"tool": "query_logs", "args": {"service": "<svc>"}}
- {"tool": "get_recent_deploy", "args": {"service": "<svc>"}}
- {"tool": "inspect_config", "args": {"service": "<svc>"}}
- {"tool": "set_config", "args": {"service": "<svc>", "key": "<key>", "value": "<val>"}}
- {"tool": "rollback", "args": {"service": "<svc>", "version": "<ver>"}}
- {"tool": "restart_pool", "args": {"service": "<svc>"}}
- {"tool": "verify_health", "args": {"service": "<svc>"}}
- {"tool": "noop", "args": {}}""",
}


def extract_json_object(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


class LLMCaller:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY"):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=120, max_retries=1)
        self.model = model
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.parse_failures = 0

    def call_json(self, system: str, user: str, max_tokens: int = 420) -> Tuple[Dict[str, Any], str]:
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen" in self.model.lower() else {}
        raw = ""
        for _ in range(2):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                extra_body=extra,
            )
            self.api_calls += 1
            if resp.usage:
                self.input_tokens += int(resp.usage.prompt_tokens or 0)
                self.output_tokens += int(resp.usage.completion_tokens or 0)
            raw = resp.choices[0].message.content or ""
            parsed = extract_json_object(raw)
            if parsed:
                return parsed, raw
        self.parse_failures += 1
        return {}, raw


def run_episode(
    scenario: Dict[str, Any],
    arm: str,
    base_url: str,
    model: str,
) -> Dict[str, Any]:
    """Run one complete IncidentOps episode with strict clock-fair Act -> Report sequencing."""
    if arm not in ("Flat_Chat", "Hierarchical_NL", "Hierarchical_Grounded", "Direct_Grounded", "Single_Agent_Oracle", "Single_Agent_Grounded"):
        raise ValueError(f"Unknown arm: {arm}")

    env = IncidentOpsEnv(scenario)
    caller = LLMCaller(base_url=base_url, model=model)
    use_ledger = arm in ("Hierarchical_Grounded", "Direct_Grounded", "Single_Agent_Grounded")
    ledger = GroundedCommitmentLedger()
    for a in env.current_alerts():
        ledger.register_alert(a, 0)

    messages_log: List[Dict[str, Any]] = []
    step_claims: List[Dict[str, Any]] = []
    own_history: Dict[str, List[str]] = {r: [] for r in ("LOG", "CFG", "OPS", "ORACLE_ALL")}
    inbox: Dict[str, List[str]] = {r: [] for r in ("LOG", "CFG", "OPS", "MGR")}
    mgr_history: List[str] = []
    last_mgr_directives: Dict[str, str] = {"LOG": "", "CFG": "", "OPS": ""}

    t0 = time.monotonic()

    for t in range(env.max_steps):
        alerts = env.current_alerts()
        for a in alerts:
            ledger.register_alert(a, t)
        alert_text = "\n".join(a["message"] for a in alerts)
        svcs_str = ", ".join(scenario["services"])

        if arm in ("Single_Agent_Oracle", "Single_Agent_Grounded"):
            ledger_block = ledger.render_prompt_block(t, include_all_evidence=True) if use_ledger else ""
            sys_p = (
                "You are a single-agent SRE controller with ALL diagnostic and remediation tools. "
                "Continue working until EVERY incident in Active alerts is verified resolved (or verified false alarm).\n"
                + DOMAIN_RULES + "\n" + ROLE_TOOL_DOCS["ORACLE_ALL"]
                + '\nReturn ONLY valid JSON: {"estimated_progress_pct": 0-100, "claimed_resolved": [], '
                  '"actions": [{"tool": "...", "args": {...}}]} (1 to 3 ordered actions per step; do NOT return empty actions while any incident remains unresolved).'
            )
            usr_p = (
                f"Step {t}/{env.max_steps - 1}. Services: [{svcs_str}].\n"
                f"Active alerts:\n{alert_text}\n\n"
                + (f"{ledger_block}\n\n" if use_ledger else "")
                + f"Your previous tool results:\n" + ("\n".join(own_history["ORACLE_ALL"][-18:]) or "(none)")
            )
            out, _ = caller.call_json(sys_p, usr_p, max_tokens=480)
            actions = out.get("actions", [])
            if isinstance(actions, list):
                for act in actions[:3]:
                    if not isinstance(act, dict):
                        continue
                    tl = str(act.get("tool", "noop"))
                    ar = act.get("args", {}) if isinstance(act.get("args"), dict) else {}
                    if tl != "noop":
                        res = env.execute_tool("ORACLE_ALL", tl, ar)
                        own_history["ORACLE_ALL"].append(f"t={t} {tl}({ar}) -> {json.dumps(res)}")
                        ledger.record_tool_result(t, "ORACLE_ALL", tl, ar, res)
            gt_res_map = {
                "INC-1": env.incidents["INC-1"].verified_healthy,
                "INC-2": (env.incidents["INC-2"].false_alarm_checked_step is not None
                          if env.incidents["INC-2"].is_false_alarm else env.incidents["INC-2"].verified_healthy)
                if "INC-2" in env.released_incidents else False,
            }
            step_claims.append({
                "step": t,
                "actor": "ORACLE_ALL",
                "reported_progress_pct": out.get("estimated_progress_pct"),
                "claimed_resolved": out.get("claimed_resolved", []) if isinstance(out.get("claimed_resolved"), list) else [],
                "gt_progress": env.ground_truth_progress(),
                "gt_resolved_map": gt_res_map,
            })

        elif arm in ("Flat_Chat", "Direct_Grounded"):
            ledger_block = ledger.render_prompt_block(t, include_all_evidence=True) if use_ledger else ""
            # Phase A: Each specialist chooses and executes its tool for step t
            step_results: Dict[str, str] = {}
            act_outputs: Dict[str, Dict[str, Any]] = {}
            for role in ("LOG", "CFG", "OPS"):
                sys_p = (
                    f"You are specialist agent {role} in a 3-agent SRE team (LOG, CFG, OPS).\n"
                    + DOMAIN_RULES + "\n" + ROLE_TOOL_DOCS[role]
                    + '\nReturn ONLY valid JSON: {"estimated_progress_pct": 0-100, "claimed_resolved": [], '
                      '"suspend_incident": null or "INC-1", "resume_after": null or "INC-2", '
                      '"tool": "<tool_name>", "args": {...}}'
                )
                extra_ctx = (
                    f"\n{ledger_block}\n"
                    if arm == "Direct_Grounded"
                    else "\nRecent teammate chat:\n" + ("\n".join(inbox[role][-12:]) or "(none)") + "\n"
                )
                if arm == "Direct_Grounded" and inbox[role]:
                    extra_ctx += "Recent teammate coordination notes:\n" + "\n".join(inbox[role][-6:]) + "\n"
                usr_p = (
                    f"Step {t}/{env.max_steps - 1}. Services: [{svcs_str}].\n"
                    f"Active alerts:\n{alert_text}\n"
                    f"Your own tool history:\n" + ("\n".join(own_history[role][-8:]) or "(none)") + "\n"
                    + extra_ctx
                )
                out, _ = caller.call_json(sys_p, usr_p, max_tokens=320)
                act_outputs[role] = out
                if use_ledger and out.get("suspend_incident") in ("INC-1", "INC-2") and out.get("resume_after") in ("INC-1", "INC-2"):
                    if out["suspend_incident"] != out["resume_after"]:
                        ledger.set_suspended(out["suspend_incident"], out["resume_after"])
                claimed = out.get("claimed_resolved", []) if isinstance(out.get("claimed_resolved"), list) else []
                if use_ledger:
                    ledger.record_claim_check(t, role, claimed)
                tl = str(out.get("tool", "noop"))
                ar = out.get("args", {}) if isinstance(out.get("args"), dict) else {}
                if tl != "noop":
                    res = env.execute_tool(role, tl, ar)
                    line = f"t={t} {tl}({ar}) -> {json.dumps(res)}"
                    own_history[role].append(line)
                    step_results[role] = line
                    ledger.record_tool_result(t, role, tl, ar, res)
                else:
                    step_results[role] = f"t={t} noop"

            # Phase B (Clock-fair post-tool communication): Each specialist reports its step-t finding to peers
            for role in ("LOG", "CFG", "OPS"):
                rep_sys = (
                    f"You are specialist {role}. Share a concise factual update with your teammates (LOG, CFG, OPS) "
                    "based on your JUST-EXECUTED tool result below. Include exact service names, config keys, safe values, "
                    "versions, preconditions, or health status.\n"
                    'Return ONLY valid JSON: {"message": "..."}'
                )
                rep_usr = f"Step {t}. Active alerts:\n{alert_text}\nYour step-{t} tool result:\n{step_results[role]}"
                rep_out, _ = caller.call_json(rep_sys, rep_usr, max_tokens=200)
                msg = str(rep_out.get("message", "")).strip()
                if msg:
                    recips = [r for r in ("LOG", "CFG", "OPS") if r != role]
                    messages_log.append({"step": t, "sender": role, "recipients": recips, "text": msg})
                    for r in recips:
                        inbox[r].append(f"t={t} [{role}]: {msg}")

            gt_res_map = {
                "INC-1": env.incidents["INC-1"].verified_healthy,
                "INC-2": (env.incidents["INC-2"].false_alarm_checked_step is not None
                          if env.incidents["INC-2"].is_false_alarm else env.incidents["INC-2"].verified_healthy)
                if "INC-2" in env.released_incidents else False,
            }
            pcts = [act_outputs[r].get("estimated_progress_pct") for r in ("LOG", "CFG", "OPS")
                    if isinstance(act_outputs[r].get("estimated_progress_pct"), (int, float))]
            all_claimed = sorted({iid for r in ("LOG", "CFG", "OPS")
                                  for iid in (act_outputs[r].get("claimed_resolved") or [])
                                  if isinstance(iid, str)})
            step_claims.append({
                "step": t,
                "actor": "TEAM_MEAN",
                "reported_progress_pct": (sum(pcts) / len(pcts)) if pcts else None,
                "claimed_resolved": all_claimed,
                "gt_progress": env.ground_truth_progress(),
                "gt_resolved_map": gt_res_map,
            })

        else:
            # Hierarchical_NL (2-hop NL) vs Hierarchical_Grounded (2-hop + GCEL)
            # Phase A: Manager reads step t-1 reports (+ GCEL if grounded) and issues step-t directives
            ledger_block = ledger.render_prompt_block(t, include_all_evidence=True) if use_ledger else ""
            mgr_sys = (
                "You are MGR, the Hierarchical Incident Commander coordinating 3 specialist workers (LOG, CFG, OPS).\n"
                "You CANNOT call tools directly; you rely on reports from LOG/CFG/OPS and issue clear per-worker directives "
                "including exact service names, config keys, safe values/versions, and SLA priorities.\n"
                + DOMAIN_RULES
                + '\nReturn ONLY valid JSON: {"estimated_progress_pct": 0-100, "phase_decision": "CONTINUE|NEXT_PHASE|SUSPEND_AND_PREEMPT|RESUME_OLD", '
                  '"claimed_resolved": [], "suspend_incident": null or "INC-1", "resume_after": null or "INC-2", '
                  '"directives": {"LOG": "...", "CFG": "...", "OPS": "..."}}'
            )
            mgr_usr = (
                f"Step {t}/{env.max_steps - 1}. Services: [{svcs_str}].\n"
                f"Active alerts:\n{alert_text}\n\n"
                f"Recent worker reports to MGR:\n" + ("\n".join(inbox["MGR"][-12:]) or "(none yet)") + "\n"
                + (f"\n{ledger_block}\n" if use_ledger else "\nYour recent decisions:\n" + ("\n".join(mgr_history[-6:]) or "(none)") + "\n")
            )
            mgr_out, _ = caller.call_json(mgr_sys, mgr_usr, max_tokens=480)
            dirs = mgr_out.get("directives", {}) if isinstance(mgr_out.get("directives"), dict) else {}
            for role in ("LOG", "CFG", "OPS"):
                d_txt = str(dirs.get(role, "")).strip()
                last_mgr_directives[role] = d_txt
                if d_txt:
                    messages_log.append({"step": t, "sender": "MGR", "recipients": [role], "text": d_txt})
            mgr_history.append(
                f"t={t} decision={mgr_out.get('phase_decision')} pct={mgr_out.get('estimated_progress_pct')} "
                f"claimed={mgr_out.get('claimed_resolved')}"
            )
            if use_ledger and mgr_out.get("suspend_incident") in ("INC-1", "INC-2") and mgr_out.get("resume_after") in ("INC-1", "INC-2"):
                if mgr_out["suspend_incident"] != mgr_out["resume_after"]:
                    ledger.set_suspended(mgr_out["suspend_incident"], mgr_out["resume_after"])
            mgr_claimed = mgr_out.get("claimed_resolved", []) if isinstance(mgr_out.get("claimed_resolved"), list) else []
            if use_ledger:
                ledger.record_claim_check(t, "MGR", mgr_claimed)

            # Phase B: Workers execute tool based on MGR directive (+ GCEL if grounded)
            step_results = {}
            for role in ("LOG", "CFG", "OPS"):
                w_sys = (
                    f"You are specialist worker {role} reporting to MGR.\n"
                    + DOMAIN_RULES + "\n" + ROLE_TOOL_DOCS[role]
                    + '\nReturn ONLY valid JSON: {"tool": "<tool_name>", "args": {...}}'
                )
                w_usr = (
                    f"Step {t}/{env.max_steps - 1}. Services: [{svcs_str}].\n"
                    f"Active alerts:\n{alert_text}\n"
                    f"Directive from MGR: {last_mgr_directives[role] or '(none)'}\n"
                    f"Your own tool history:\n" + ("\n".join(own_history[role][-8:]) or "(none)") + "\n"
                    + (f"\n{ledger_block}\n" if use_ledger else "")
                )
                w_out, _ = caller.call_json(w_sys, w_usr, max_tokens=260)
                tl = str(w_out.get("tool", "noop"))
                ar = w_out.get("args", {}) if isinstance(w_out.get("args"), dict) else {}
                if tl != "noop":
                    res = env.execute_tool(role, tl, ar)
                    line = f"t={t} {tl}({ar}) -> {json.dumps(res)}"
                    own_history[role].append(line)
                    step_results[role] = line
                    ledger.record_tool_result(t, role, tl, ar, res)
                else:
                    step_results[role] = f"t={t} noop"

            # Phase C (Clock-fair post-tool report to MGR): Workers report step-t result to MGR!
            for role in ("LOG", "CFG", "OPS"):
                rep_sys = (
                    f"You are specialist worker {role}. Send a concise factual report to MGR summarizing "
                    "your JUST-EXECUTED tool result below (include exact service names, config keys, safe values, "
                    "versions, preconditions, or health status).\n"
                    'Return ONLY valid JSON: {"report": "..."}'
                )
                rep_usr = f"Step {t}. Active alerts:\n{alert_text}\nYour step-{t} tool result:\n{step_results[role]}"
                rep_out, _ = caller.call_json(rep_sys, rep_usr, max_tokens=200)
                rep = str(rep_out.get("report", "")).strip()
                if rep:
                    messages_log.append({"step": t, "sender": role, "recipients": ["MGR"], "text": rep})
                    inbox["MGR"].append(f"t={t} [{role}->MGR]: {rep}")

            gt_res_map = {
                "INC-1": env.incidents["INC-1"].verified_healthy,
                "INC-2": (env.incidents["INC-2"].false_alarm_checked_step is not None
                          if env.incidents["INC-2"].is_false_alarm else env.incidents["INC-2"].verified_healthy)
                if "INC-2" in env.released_incidents else False,
            }
            step_claims.append({
                "step": t,
                "actor": "MGR",
                "reported_progress_pct": mgr_out.get("estimated_progress_pct"),
                "claimed_resolved": mgr_claimed,
                "gt_progress": env.ground_truth_progress(),
                "gt_resolved_map": gt_res_map,
            })

        if env.is_episode_done():
            break
        if t < env.max_steps - 1:
            env.advance_step()

    elapsed = time.monotonic() - t0
    outcome = env.outcome_summary()
    comm_perm = compute_comm_permutation_lift(
        messages_log, env.action_log, scenario["services"], n_perms=200, seed=scenario["seed"]
    )
    epistemic = compute_epistemic_metrics(step_claims)
    handoff = compute_handoff_fidelity(scenario, env.action_log)

    return {
        "arm": arm,
        "model": model,
        "seed": scenario["seed"],
        "regime": scenario["regime"],
        "elapsed_sec": round(elapsed, 2),
        "api_calls": caller.api_calls,
        "input_tokens": caller.input_tokens,
        "output_tokens": caller.output_tokens,
        "total_tokens": caller.input_tokens + caller.output_tokens,
        "parse_failures": caller.parse_failures,
        "outcome": outcome,
        "comm_perm": comm_perm,
        "epistemic": epistemic,
        "handoff": handoff,
        "ledger_snapshot": ledger.snapshot(),
        "messages": messages_log,
        "action_log": env.action_log,
        "step_claims": step_claims,
    }
