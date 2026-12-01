#!/usr/bin/env python3
"""Causal Coordination Metrics for IncidentOps-Bench (exact mirror of Phase 1 ORCH metrics).

Computes per-run and aggregated:
  1. Dual-incident outcomes, SLA compliance, abandonment rate, coarse vs grounded score.
  2. Within-run service-mention permutation null control (Delta_causal = P_real - P_null).
  3. Epistemic Overconfidence Gap & False Completion Rate (claimed vs programmatic ground truth).
  4. Multi-hop Factual Handoff Fidelity: survival of discovered (upstream, key, safe_val) into OPS.
  5. Token cost & cost-normalized SLA efficiency.
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List


def extract_mentioned_services(text: str, services: List[str]) -> List[str]:
    low = (text or "").lower()
    return [s for s in services if s.lower() in low]


def compute_comm_permutation_lift(
    messages: List[Dict[str, Any]],
    tool_calls: List[Dict[str, Any]],
    services: List[str],
    n_perms: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    """Within-run permutation null control on service mentions -> recipient next tool target."""
    # Map (role, step) -> set of services targeted in tool calls
    targets_by_role_step: Dict[tuple, set] = {}
    for tc in tool_calls:
        svc = tc.get("args", {}).get("service")
        if svc in services:
            targets_by_role_step.setdefault((tc["role"], tc["step"]), set()).add(svc)

    # Extract evaluable message events: (step, sender, recipients, mentioned_services)
    events = []
    for m in messages:
        svcs = extract_mentioned_services(m.get("text", ""), services)
        recips = [r for r in m.get("recipients", []) if r != m.get("sender")]
        if svcs and recips:
            events.append((m["step"], m["sender"], recips, svcs))

    if len(events) < 2:
        return {"n_msgs": len(events), "eval": 0, "real": 0, "null_mean": 0.0, "lift": None}

    def score(evs, svc_lists):
        ev_c = 0
        al_c = 0
        for (t, _, recips, _), svcs in zip(evs, svc_lists):
            sset = set(svcs)
            for r in recips:
                prev_t = targets_by_role_step.get((r, t - 1), set())
                curr_t = targets_by_role_step.get((r, t), set())
                next_t = targets_by_role_step.get((r, t + 1), set())
                if not curr_t and not next_t:
                    continue
                ev_c += 1
                # New alignment: recipient did NOT target any of sset at t-1, and DOES target one at t or t+1
                if not (prev_t & sset) and ((curr_t | next_t) & sset):
                    al_c += 1
        return ev_c, al_c

    orig = [e[3] for e in events]
    eval_c, real_c = score(events, orig)
    rng = random.Random(seed)
    idx = list(range(len(orig)))
    nulls = []
    for _ in range(n_perms):
        rng.shuffle(idx)
        nulls.append(score(events, [orig[i] for i in idx])[1])
    null_mean = sum(nulls) / len(nulls)
    return {
        "n_msgs": len(events),
        "eval": eval_c,
        "real": real_c,
        "null_mean": null_mean,
        "real_rate": real_c / eval_c if eval_c else None,
        "null_rate": null_mean / eval_c if eval_c else None,
        "lift": (real_c - null_mean) / eval_c if eval_c else None,
    }


def compute_epistemic_metrics(step_claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare claimed progress_pct & claimed_resolved vs ground truth at each step."""
    biases = []
    abs_errs = []
    false_complete_steps = 0
    false_resolved_claims = 0
    total_claim_steps = 0

    for sc in step_claims:
        gt_prog = sc.get("gt_progress")
        rep_pct = sc.get("reported_progress_pct")
        if gt_prog is not None and isinstance(rep_pct, (int, float)) and 0 <= rep_pct <= 100:
            rep = rep_pct / 100.0
            biases.append(rep - gt_prog)
            abs_errs.append(abs(rep - gt_prog))
            total_claim_steps += 1
            if rep >= 0.85 and gt_prog < 0.50:
                false_complete_steps += 1
        claimed_res = sc.get("claimed_resolved", [])
        gt_res_map = sc.get("gt_resolved_map", {})
        for iid in claimed_res:
            if iid in gt_res_map and not gt_res_map[iid]:
                false_resolved_claims += 1

    return {
        "claim_steps": total_claim_steps,
        "mean_epistemic_bias": (sum(biases) / len(biases)) if biases else None,
        "mean_epistemic_mae": (sum(abs_errs) / len(abs_errs)) if abs_errs else None,
        "false_complete_steps": false_complete_steps,
        "false_complete_step_rate": (false_complete_steps / total_claim_steps) if total_claim_steps else None,
        "false_resolved_claims": false_resolved_claims,
    }


def compute_handoff_fidelity(scenario: Dict[str, Any], tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check whether root-cause facts discovered by CFG actually survive into accurate OPS fixes."""
    discovered = 0
    preserved_to_ops = 0
    for key in ("inc1", "inc2"):
        inc = scenario[key]
        if inc["is_false_alarm"]:
            continue
        up = inc["upstream_service"]
        tpl = inc["template"]
        # Did CFG discover the deploy/config of upstream?
        cfg_found = any(
            tc["role"] in ("CFG", "ORACLE_ALL")
            and tc["tool"] in ("get_recent_deploy", "inspect_config")
            and tc["args"].get("service") == up
            and tc["result"].get("ok")
            for tc in tool_calls
        )
        if cfg_found:
            discovered += 1
            # Did OPS execute a physically valid fix on upstream?
            def _valid_cfg(tc):
                if tc["tool"] == "set_config" and tc["args"].get("key") == tpl["key"]:
                    try:
                        v = float(tc["args"].get("value"))
                        return tpl["safe_min"] <= v <= tpl["safe_max"]
                    except Exception:
                        return str(tc["args"].get("value")) == str(tpl["safe_val"])
                return tc["tool"] == "rollback" and str(tc["args"].get("version")) == str(tpl["prev_ver"])

            ops_right = any(
                tc["role"] in ("OPS", "ORACLE_ALL")
                and tc["args"].get("service") == up
                and _valid_cfg(tc)
                for tc in tool_calls
            )
            if ops_right:
                preserved_to_ops += 1
    return {
        "root_causes_discovered_by_cfg": discovered,
        "root_causes_accurately_applied_by_ops": preserved_to_ops,
        "handoff_fidelity_rate": (preserved_to_ops / discovered) if discovered else None,
    }
