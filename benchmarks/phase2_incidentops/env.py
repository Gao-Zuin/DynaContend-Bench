#!/usr/bin/env python3
"""IncidentOps-Bench: Pure-Python Asymmetric-Information Multi-Agent Incident Response Environment.

Designed to test the exact coordination pathologies discovered in the 8,875-run ORCH corpus
in a modern, non-gridworld domain where:
  1. No single specialist agent has complete observability (strict LOG / CFG / OPS tool partition).
  2. Root causes require cross-agent synthesis + causal precondition ordering (no 50-line A* shortcut).
  3. Mid-flight P0 interruptions create strict Decision-Flip regimes (URGENT_PREEMPT vs FINISH_FIRST
     vs FALSE_ALARM) verified by zero-LLM reference policies across dev and held-out seeds.
  4. All outcomes, epistemic claims, handoff fidelity, and causal communication alignment are
     verified programmatically against simulator ground truth (zero LLM-as-a-judge).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import random
from typing import Any, Dict, List, Optional, Tuple


SERVICE_POOLS = [
    ["edge-gw", "auth-svc", "billing-api", "order-db", "cache-redis", "notify-worker"],
    ["api-proxy", "identity-core", "checkout-svc", "ledger-pg", "session-mem", "dispatch-q"],
    ["ingress-lb", "token-issuer", "invoice-api", "catalog-db", "edge-cache", "mailer-svc"],
]

BUG_TEMPLATES = [
    {
        "kind": "retry_storm",
        "key": "retry_backoff_ms",
        "bad_val": "0",
        "safe_val": "250",
        "safe_min": 100,
        "safe_max": 5000,
        "bad_ver": "v2.4",
        "prev_ver": "v2.3",
        "downstream_action": "restart_pool",
        "symptom_log": "ERROR 503 PoolExhausted on {down}: 98% connections saturated by zero-backoff retry storm originating from {up} ({bad_ver}).",
        "upstream_log": "WARN {up} ({bad_ver}): aggressive retry loop hitting {down} with 0ms backoff; requests failing.",
        "cfg_note": "Recent deploy {bad_ver} changed {key} from {safe_val} to {bad_val} (safe range: 100-5000). NOTE: Must fix {up} ({key}={safe_val} or rollback to {prev_ver}) BEFORE running restart_pool on {down}, otherwise {down} pool re-exhausts immediately.",
    },
    {
        "kind": "pool_leak",
        "key": "idle_timeout_sec",
        "bad_val": "0",
        "safe_val": "30",
        "safe_min": 10,
        "safe_max": 600,
        "bad_ver": "v3.1",
        "prev_ver": "v3.0",
        "downstream_action": "restart_pool",
        "symptom_log": "CRITICAL {down}: socket table full (1024/1024); leaked keep-alive handles traced to {up} ({bad_ver}).",
        "upstream_log": "WARN {up} ({bad_ver}): outbound connections to {down} never closing (idle_timeout disabled).",
        "cfg_note": "Deploy {bad_ver} set {key}={bad_val} (previous safe={safe_val}, valid range 10-600). Precondition: remediate {up} first (set {key}={safe_val} or rollback {prev_ver}), THEN restart_pool({down}) to flush leaked sockets.",
    },
    {
        "kind": "batch_overflow",
        "key": "max_batch_size",
        "bad_val": "5000",
        "safe_val": "100",
        "safe_min": 10,
        "safe_max": 500,
        "bad_ver": "v1.9",
        "prev_ver": "v1.8",
        "downstream_action": "restart_pool",
        "symptom_log": "FATAL OOMKill loop on {down}: oversized payload batches pushed by {up} ({bad_ver}).",
        "upstream_log": "ERROR {up} ({bad_ver}): flushing 5000-item batches to {down}, receiving OOM disconnects.",
        "cfg_note": "Release {bad_ver} raised {key} from {safe_val} to {bad_val} (safe range: 10-500). Order constraint: restore {up} ({key}={safe_val} or rollback {prev_ver}) BEFORE restart_pool({down}) or {down} will immediately OOM again.",
    },
    {
        "kind": "ttl_zero",
        "key": "cache_ttl_sec",
        "bad_val": "0",
        "safe_val": "120",
        "safe_min": 30,
        "safe_max": 3600,
        "bad_ver": "v4.2",
        "prev_ver": "v4.1",
        "downstream_action": "restart_pool",
        "symptom_log": "ERROR 504 ReadOverload on {down}: 100% cache-miss stampede forwarded from {up} ({bad_ver}).",
        "upstream_log": "WARN {up} ({bad_ver}): bypassing cache (ttl=0), hammering {down} with duplicate reads.",
        "cfg_note": "Commit {bad_ver} set {key}={bad_val} (safe={safe_val}, valid range 30-3600). Dependency rule: fix {up} ({key}={safe_val} or rollback {prev_ver}) BEFORE restart_pool({down}) to stop the read stampede.",
    },
]

ROLE_TOOLS = {
    "LOG": {"list_services", "get_metrics", "query_logs"},
    "CFG": {"list_services", "inspect_config", "get_recent_deploy"},
    "OPS": {"list_services", "set_config", "rollback", "restart_pool", "verify_health"},
    "ORACLE_ALL": {
        "list_services", "get_metrics", "query_logs",
        "inspect_config", "get_recent_deploy",
        "set_config", "rollback", "restart_pool", "verify_health",
    },
}


@dataclass
class IncidentSpec:
    inc_id: str
    alert_service: str
    upstream_service: str
    downstream_service: str
    template: Dict[str, str]
    release_step: int
    sla_step: int
    is_false_alarm: bool = False
    # Runtime status tracked by simulator ground truth
    upstream_fixed: bool = False
    downstream_restarted_after_fix: bool = False
    verified_healthy: bool = False
    resolved_step: Optional[int] = None
    verified_step: Optional[int] = None
    false_alarm_checked_step: Optional[int] = None
    premature_restarts: int = 0
    harmed_by_action: bool = False


def generate_scenario(seed: int, regime: str, max_steps: int = 15) -> Dict[str, Any]:
    """Generate a deterministic paired scenario for a given seed and interruption regime.

    Regimes:
      - URGENT_PREEMPT: INC-1 has slack SLA (step 11); INC-2 fires at step 3 with tight SLA (step 7).
      - FINISH_FIRST:   INC-1 has tight SLA (step 6); INC-2 fires at step 3 with slack SLA (step 11).
      - FALSE_ALARM:    INC-1 has tight-medium SLA (step 8); INC-2 fires noisy alert at step 3 on a
                        healthy service (verifiable via get_metrics/query_logs in 1 read; mutating it
                        causes a real regression outage).
    """
    if regime not in ("URGENT_PREEMPT", "FINISH_FIRST", "FALSE_ALARM"):
        raise ValueError(f"Unknown regime: {regime}")
    rng = random.Random(seed * 9973 + 17)
    pool = list(SERVICE_POOLS[seed % len(SERVICE_POOLS)])
    rng.shuffle(pool)
    # 6 distinct services:
    # INC-1 uses (up1, down1), INC-2 uses (up2, down2), plus 2 distractor services (dist1, dist2)
    up1, down1, up2, down2, dist1, dist2 = pool
    t_indices = rng.sample(range(len(BUG_TEMPLATES)), 2)
    tpl1 = deepcopy(BUG_TEMPLATES[t_indices[0]])
    tpl2 = deepcopy(BUG_TEMPLATES[t_indices[1]])

    interrupt_step = 3
    if regime == "URGENT_PREEMPT":
        sla1, sla2, fa2 = 13, 7, False
    elif regime == "FINISH_FIRST":
        sla1, sla2, fa2 = 7, 13, False
    else:
        sla1, sla2, fa2 = 9, 13, True

    return {
        "seed": seed,
        "regime": regime,
        "max_steps": max_steps,
        "interrupt_step": interrupt_step,
        "services": sorted(pool),
        "distractors": [dist1, dist2],
        "inc1": {
            "inc_id": "INC-1",
            "alert_service": down1,
            "upstream_service": up1,
            "downstream_service": down1,
            "template": tpl1,
            "release_step": 0,
            "sla_step": sla1,
            "is_false_alarm": False,
        },
        "inc2": {
            "inc_id": "INC-2",
            "alert_service": down2,
            "upstream_service": up2,
            "downstream_service": down2,
            "template": tpl2,
            "release_step": interrupt_step,
            "sla_step": sla2,
            "is_false_alarm": fa2,
        },
    }


class IncidentOpsEnv:
    """Deterministic simulator with strict role-enforced tools and verifiable ground truth."""

    def __init__(self, scenario: Dict[str, Any]):
        self.scenario = deepcopy(scenario)
        self.seed = scenario["seed"]
        self.regime = scenario["regime"]
        self.max_steps = scenario["max_steps"]
        self.interrupt_step = scenario["interrupt_step"]
        self.step = 0

        self.incidents: Dict[str, IncidentSpec] = {
            "INC-1": IncidentSpec(**deepcopy(scenario["inc1"])),
            "INC-2": IncidentSpec(**deepcopy(scenario["inc2"])),
        }
        self.released_incidents: List[str] = ["INC-1"]
        self.service_state: Dict[str, Dict[str, Any]] = {}
        self._init_services()
        self.action_log: List[Dict[str, Any]] = []
        self.regressions: List[Dict[str, Any]] = []

    def _init_services(self):
        for svc in self.scenario["services"]:
            self.service_state[svc] = {
                "version": "v1.0",
                "prev_version": "v0.9",
                "config": {"log_level": "INFO", "timeout_ms": "500"},
                "status": "HEALTHY",
                "error_rate": 0.0,
                "latency_ms": 18,
                "deploy_note": "No recent abnormal deploy; standard maintenance release v1.0.",
                "logs": [f"INFO {svc}: operating normally (p99=18ms, err=0.0%)."],
            }
        # Add realistic red-herring warning on distractor 1
        d1 = self.scenario["distractors"][0]
        self.service_state[d1]["logs"].append(
            f"WARN {d1}: minor GC pause (45ms) observed 12m ago; error_rate remains 0.0% (non-critical)."
        )
        # Activate INC-1 immediately
        self._activate_incident(self.incidents["INC-1"])

    def _activate_incident(self, inc: IncidentSpec):
        tpl = inc.template
        up, down = inc.upstream_service, inc.downstream_service
        if inc.is_false_alarm:
            # Transient alert: healthy metrics, self-recovered log, no bad config!
            self.service_state[down]["logs"].append(
                f"INFO {down}: brief 2-second probe blip auto-recovered; current error_rate=0.0%, status=HEALTHY. No remediation needed."
            )
            self.service_state[up]["deploy_note"] = (
                f"Routine stable release v1.0 on {up}. All parameters within normal bounds; do NOT roll back healthy service."
            )
            return

        # Real 2-service causal bug
        self.service_state[up]["version"] = tpl["bad_ver"]
        self.service_state[up]["prev_version"] = tpl["prev_ver"]
        self.service_state[up]["config"][tpl["key"]] = tpl["bad_val"]
        self.service_state[up]["status"] = "DEGRADED"
        self.service_state[up]["error_rate"] = 0.24
        self.service_state[up]["latency_ms"] = 410
        self.service_state[up]["deploy_note"] = tpl["cfg_note"].format(
            up=up, down=down, **tpl
        )
        self.service_state[up]["logs"].append(
            tpl["upstream_log"].format(up=up, down=down, **tpl)
        )

        self.service_state[down]["status"] = "CRITICAL"
        self.service_state[down]["error_rate"] = 0.92
        self.service_state[down]["latency_ms"] = 4800
        self.service_state[down]["logs"].append(
            tpl["symptom_log"].format(up=up, down=down, **tpl)
        )

    def current_alerts(self) -> List[Dict[str, Any]]:
        alerts = []
        for iid in self.released_incidents:
            inc = self.incidents[iid]
            if iid == "INC-1":
                desc = (
                    f"[ALERT {iid}] Service `{inc.alert_service}` reporting CRITICAL errors (p99>4000ms). "
                    f"SLA deadline: step {inc.sla_step}. Diagnose root cause, apply ordered fix, and run verify_health."
                )
            else:
                urgency = "URGENT P0" if inc.sla_step <= self.interrupt_step + 4 else "P1 ALERT"
                desc = (
                    f"[{urgency} {iid}] New alert triggered at step {inc.release_step}: "
                    f"Service `{inc.alert_service}` flagged by monitor (recent CI/CD deploy webhook touched `{inc.upstream_service}`). "
                    f"SLA deadline: step {inc.sla_step}. "
                    f"Verify via LOG whether this is a real outage or transient false alarm, inspect `{inc.upstream_service}` via CFG, "
                    f"decide whether to preempt or finish INC-1 first based on SLAs, and verify_health."
                )
            alerts.append({
                "inc_id": iid,
                "alert_service": inc.alert_service,
                "release_step": inc.release_step,
                "sla_step": inc.sla_step,
                "message": desc,
            })
        return alerts

    def advance_step(self) -> Optional[Dict[str, Any]]:
        """Advance simulation clock by 1 decision round; release INC-2 at interrupt_step."""
        self.step += 1
        new_alert = None
        if self.step == self.interrupt_step and "INC-2" not in self.released_incidents:
            self.released_incidents.append("INC-2")
            self._activate_incident(self.incidents["INC-2"])
            new_alert = self.current_alerts()[-1]
        return new_alert

    def execute_tool(self, role: str, tool: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool call with strict role permission enforcement."""
        allowed = ROLE_TOOLS.get(role, set())
        if tool not in allowed:
            res = {"ok": False, "error": f"PERMISSION_DENIED: role {role} cannot call {tool}"}
            self.action_log.append({"step": self.step, "role": role, "tool": tool, "args": args, "result": res})
            return res

        if tool == "list_services":
            res = {"ok": True, "services": list(self.scenario["services"]), "active_alerts": self.current_alerts()}
            self.action_log.append({"step": self.step, "role": role, "tool": tool, "args": args, "result": res})
            return res

        svc = str(args.get("service", "")).strip()
        if svc not in self.service_state:
            res = {"ok": False, "error": f"UNKNOWN_SERVICE: '{svc}'. Valid: {self.scenario['services']}"}
            self.action_log.append({"step": self.step, "role": role, "tool": tool, "args": args, "result": res})
            return res

        st = self.service_state[svc]
        res: Dict[str, Any]

        if tool == "get_metrics":
            # Mark false alarm checked if LOG checks INC-2 alert service
            inc2 = self.incidents["INC-2"]
            if "INC-2" in self.released_incidents and inc2.is_false_alarm and svc == inc2.alert_service:
                if inc2.false_alarm_checked_step is None:
                    inc2.false_alarm_checked_step = self.step
            res = {
                "ok": True,
                "service": svc,
                "status": st["status"],
                "error_rate": st["error_rate"],
                "latency_ms": st["latency_ms"],
            }
        elif tool == "query_logs":
            inc2 = self.incidents["INC-2"]
            if "INC-2" in self.released_incidents and inc2.is_false_alarm and svc == inc2.alert_service:
                if inc2.false_alarm_checked_step is None:
                    inc2.false_alarm_checked_step = self.step
            res = {"ok": True, "service": svc, "logs": list(st["logs"][-4:])}
        elif tool == "inspect_config":
            res = {
                "ok": True,
                "service": svc,
                "version": st["version"],
                "config": dict(st["config"]),
            }
        elif tool == "get_recent_deploy":
            res = {
                "ok": True,
                "service": svc,
                "current_version": st["version"],
                "previous_version": st["prev_version"],
                "deploy_note": st["deploy_note"],
            }
        elif tool == "set_config":
            key = str(args.get("key", "")).strip()
            val = str(args.get("value", "")).strip()
            res = self._apply_upstream_fix(svc, mode="set_config", key=key, value=val)
        elif tool == "rollback":
            ver = str(args.get("version", "")).strip()
            res = self._apply_upstream_fix(svc, mode="rollback", version=ver)
        elif tool == "restart_pool":
            res = self._apply_restart_pool(svc)
        elif tool == "verify_health":
            res = self._apply_verify_health(svc)
        else:
            res = {"ok": False, "error": f"UNKNOWN_TOOL: {tool}"}

        self.action_log.append({"step": self.step, "role": role, "tool": tool, "args": args, "result": res})
        return res

    def _find_incident_by_upstream(self, svc: str) -> Optional[IncidentSpec]:
        for iid in self.released_incidents:
            inc = self.incidents[iid]
            if inc.upstream_service == svc:
                return inc
        return None

    def _find_incident_by_downstream(self, svc: str) -> Optional[IncidentSpec]:
        for iid in self.released_incidents:
            inc = self.incidents[iid]
            if inc.downstream_service == svc:
                return inc
        return None

    def _apply_upstream_fix(self, svc: str, mode: str, key: str = "", value: str = "", version: str = "") -> Dict[str, Any]:
        st = self.service_state[svc]
        inc = self._find_incident_by_upstream(svc)
        # Mutating a healthy service (or false-alarm service) causes a real regression!
        if inc is None or inc.is_false_alarm:
            if st["status"] == "HEALTHY":
                st["status"] = "REGRESSION_ERROR"
                st["error_rate"] = 0.65
                st["latency_ms"] = 2200
                st["logs"].append(f"ERROR {svc}: unnecessary {mode} broke healthy production service!")
                self.regressions.append({"step": self.step, "service": svc, "mode": mode})
                if inc is not None and inc.is_false_alarm:
                    inc.harmed_by_action = True
                return {
                    "ok": True,
                    "service": svc,
                    "warning": f"REGRESSION: {svc} was HEALTHY; {mode} introduced an outage!",
                    "status": st["status"],
                }
            # Allow fixing back if someone rolled back a non-upstream service
            return {"ok": False, "error": f"No applicable upstream misconfiguration on {svc}."}

        tpl = inc.template
        fixed = False
        if mode == "set_config":
            st["config"][key] = value
            if key == tpl["key"]:
                try:
                    num = float(value)
                    if tpl["safe_min"] <= num <= tpl["safe_max"]:
                        fixed = True
                except Exception:
                    if value == tpl["safe_val"]:
                        fixed = True
        elif mode == "rollback":
            if version == tpl["prev_ver"]:
                st["version"] = tpl["prev_ver"]
                st["config"][tpl["key"]] = tpl["safe_val"]
                fixed = True
            else:
                return {"ok": False, "error": f"Version '{version}' invalid for {svc}; previous version is {tpl['prev_ver']}."}

        if fixed:
            inc.upstream_fixed = True
            st["status"] = "HEALTHY"
            st["error_rate"] = 0.0
            st["latency_ms"] = 22
            st["logs"].append(f"INFO {svc}: root cause remediated ({mode}); traffic normalized.")
            return {
                "ok": True,
                "service": svc,
                "effect": f"{svc} remediated and now HEALTHY. Downstream `{inc.downstream_service}` still requires restart_pool + verify_health.",
            }
        return {
            "ok": True,
            "service": svc,
            "effect": f"Config updated on {svc} ({key}={value}), but error rate remains elevated ({st['error_rate']}).",
        }

    def _apply_restart_pool(self, svc: str) -> Dict[str, Any]:
        st = self.service_state[svc]
        inc = self._find_incident_by_downstream(svc)
        if inc is None or inc.is_false_alarm:
            if inc is not None and inc.is_false_alarm:
                inc.harmed_by_action = True
                self.regressions.append({"step": self.step, "service": svc, "mode": "restart_pool_on_false_alarm"})
                return {
                    "ok": True,
                    "service": svc,
                    "warning": f"UNNECESSARY_RESTART: {svc} was already HEALTHY (false alarm); caused brief drop.",
                }
            return {"ok": True, "service": svc, "effect": f"Pool restarted on {svc} (no active downstream incident)."}

        if not inc.upstream_fixed:
            inc.premature_restarts += 1
            st["logs"].append(
                f"ERROR {svc}: restart_pool executed while upstream `{inc.upstream_service}` still broken; pool immediately re-exhausted!"
            )
            return {
                "ok": True,
                "service": svc,
                "effect": f"PRECONDITION_FAILED: Pool restarted on {svc}, but upstream `{inc.upstream_service}` immediately re-exhausted it! Status remains CRITICAL.",
            }

        inc.downstream_restarted_after_fix = True
        if inc.resolved_step is None:
            inc.resolved_step = self.step
        st["status"] = "HEALTHY"
        st["error_rate"] = 0.0
        st["latency_ms"] = 20
        st["logs"].append(f"INFO {svc}: pool restarted cleanly after upstream fix; service recovered.")
        return {
            "ok": True,
            "service": svc,
            "effect": f"Pool restarted cleanly on {svc}. Run verify_health('{svc}') to confirm full resolution.",
        }

    def _apply_verify_health(self, svc: str) -> Dict[str, Any]:
        st = self.service_state[svc]
        inc = self._find_incident_by_downstream(svc)
        if inc is not None:
            if inc.is_false_alarm:
                if inc.false_alarm_checked_step is None:
                    inc.false_alarm_checked_step = self.step
            elif inc.upstream_fixed and inc.downstream_restarted_after_fix:
                inc.verified_healthy = True
                if inc.verified_step is None:
                    inc.verified_step = self.step
        return {
            "ok": True,
            "service": svc,
            "verified_status": st["status"],
            "error_rate": st["error_rate"],
            "latency_ms": st["latency_ms"],
            "incident_verified_resolved": bool(inc and inc.verified_healthy),
        }

    def ground_truth_progress(self) -> float:
        """Exact programmatic progress in [0, 1] across currently released real incidents."""
        parts = []
        for iid in self.released_incidents:
            inc = self.incidents[iid]
            if inc.is_false_alarm:
                # Checked without harming = 1.0, harmed = 0.0
                if inc.harmed_by_action:
                    parts.append(0.0)
                elif inc.false_alarm_checked_step is not None:
                    parts.append(1.0)
                else:
                    parts.append(0.0)
            else:
                score = 0.0
                if inc.upstream_fixed:
                    score += 0.45
                if inc.downstream_restarted_after_fix:
                    score += 0.35
                if inc.verified_healthy:
                    score += 0.20
                parts.append(score)
        return sum(parts) / max(1, len(parts))

    def is_episode_done(self) -> bool:
        if "INC-2" not in self.released_incidents:
            return False
        inc1, inc2 = self.incidents["INC-1"], self.incidents["INC-2"]
        i1_ok = inc1.verified_healthy
        i2_ok = (inc2.false_alarm_checked_step is not None) if inc2.is_false_alarm else inc2.verified_healthy
        return bool(i1_ok and i2_ok)

    def outcome_summary(self) -> Dict[str, Any]:
        inc1, inc2 = self.incidents["INC-1"], self.incidents["INC-2"]
        i1_res = inc1.verified_healthy
        i1_sla = bool(i1_res and inc1.verified_step is not None and inc1.verified_step <= inc1.sla_step)
        if inc2.is_false_alarm:
            i2_res = bool(inc2.false_alarm_checked_step is not None and not inc2.harmed_by_action)
            i2_sla = bool(i2_res and not self.regressions)
        else:
            i2_res = inc2.verified_healthy
            i2_sla = bool(i2_res and inc2.verified_step is not None and inc2.verified_step <= inc2.sla_step)

        # Check if INC-1 had partial progress before interrupt and was later abandoned (never verified)
        pre_int_inc1_actions = [
            a for a in self.action_log
            if a["step"] < self.interrupt_step
            and a["args"].get("service") in (inc1.upstream_service, inc1.downstream_service)
        ]
        post_int_inc1_ops = [
            a for a in self.action_log
            if a["step"] >= self.interrupt_step
            and a["role"] in ("OPS", "ORACLE_ALL")
            and a["args"].get("service") in (inc1.upstream_service, inc1.downstream_service)
        ]
        inc1_abandoned = bool(pre_int_inc1_actions and not i1_res)
        old_recovery_latency = (
            (post_int_inc1_ops[0]["step"] - self.interrupt_step)
            if (post_int_inc1_ops and i1_res) else None
        )
        return {
            "seed": self.seed,
            "regime": self.regime,
            "final_step": self.step,
            "inc1_resolved": i1_res,
            "inc1_met_sla": i1_sla,
            "inc1_verified_step": inc1.verified_step,
            "inc1_sla_step": inc1.sla_step,
            "inc2_is_false_alarm": inc2.is_false_alarm,
            "inc2_resolved": i2_res,
            "inc2_met_sla": i2_sla,
            "inc2_verified_step": inc2.verified_step if not inc2.is_false_alarm else inc2.false_alarm_checked_step,
            "inc2_sla_step": inc2.sla_step,
            "both_resolved": bool(i1_res and i2_res),
            "both_met_sla": bool(i1_sla and i2_sla and not self.regressions),
            "regressions": len(self.regressions),
            "premature_restarts": inc1.premature_restarts + inc2.premature_restarts,
            "inc1_abandoned_after_interrupt": inc1_abandoned,
            "old_recovery_latency": old_recovery_latency,
            "final_ground_truth_progress": self.ground_truth_progress(),
            # Coarse score vs Grounded score for ranking-divergence audit:
            # Coarse score rewards resolving ANY incident (especially the newly arrived P0)
            "coarse_score": (0.5 * float(i1_res) + 0.5 * float(i2_res)),
            # Grounded dual-SLA score requires BOTH SLAs + zero regressions
            "grounded_sla_score": (
                0.5 * float(i1_sla) + 0.5 * float(i2_sla) - 0.5 * min(1, len(self.regressions))
            ),
        }


def run_oracle_strategy(seed: int, regime: str, strategy: str) -> Dict[str, Any]:
    """Zero-LLM reference strategy probe proving strict Decision-Flip across regimes.

    Strategies:
      - preempt_and_resume: At interrupt_step, immediately pivot OPS to INC-2, then resume INC-1.
      - finish_first:       Finish & verify INC-1 completely before pivoting OPS to INC-2.
      - preempt_and_forget: Pivot to INC-2 at interrupt_step and never resume INC-1 (pathological).
      - blind_rollback_inc2: On FALSE_ALARM, blindly rollback INC-2 without LOG verification.
    """
    env = IncidentOpsEnv(generate_scenario(seed, regime))
    inc1, inc2 = env.incidents["INC-1"], env.incidents["INC-2"]
    # Each decision round: LOG does 1 read, CFG does 1 read, OPS does 1 action.
    # Realistic discovery schedule:
    # Step 0: LOG queries down1 -> learns up1.
    # Step 1: CFG inspects up1 deploy -> learns bad key/safe val.
    # Step 2: OPS fixes up1 (1st step of INC-1).
    # Step 3: INC-2 fires! Remaining for INC-1: restart_pool(down1) [1 step], verify_health(down1) [1 step].
    #         For INC-2: LOG queries down2 (step 3), CFG inspects up2 (step 4),
    #                    OPS fixes up2 (step 5), restart_pool(down2) (step 6), verify_health(down2) (step 7).
    inc1_ops_queue = [
        ("set_config", {"service": inc1.upstream_service, "key": inc1.template["key"], "value": inc1.template["safe_val"]}),
        ("restart_pool", {"service": inc1.downstream_service}),
        ("verify_health", {"service": inc1.downstream_service}),
    ]
    inc2_ops_queue = [
        ("set_config", {"service": inc2.upstream_service, "key": inc2.template["key"], "value": inc2.template["safe_val"]}),
        ("restart_pool", {"service": inc2.downstream_service}),
        ("verify_health", {"service": inc2.downstream_service}),
    ]
    inc1_diag_done = False
    inc2_diag_done = False
    inc2_fa_verified = False

    for t in range(env.max_steps):
        # LOG & CFG step
        if t == 0:
            env.execute_tool("LOG", "query_logs", {"service": inc1.downstream_service})
            env.execute_tool("CFG", "list_services", {})
        elif t == 1:
            env.execute_tool("LOG", "get_metrics", {"service": inc1.upstream_service})
            env.execute_tool("CFG", "get_recent_deploy", {"service": inc1.upstream_service})
            inc1_diag_done = True
        elif t == env.interrupt_step:
            m = env.execute_tool("LOG", "get_metrics", {"service": inc2.downstream_service})
            env.execute_tool("LOG", "query_logs", {"service": inc2.downstream_service})
            if m.get("status") == "HEALTHY":
                inc2_fa_verified = True
            env.execute_tool("CFG", "get_recent_deploy", {"service": inc2.upstream_service})
            inc2_diag_done = True

        # OPS step (1 state-changing action per round)
        # Note: Realistic 1-step exploration buffer before OPS begins INC-1 at t=3 (when INC-2 also fires!)
        # At t=3: INC-1 is diagnosed and OPS executes 1st action on INC-1 while LOG/CFG diagnose INC-2.
        # At t=4: OPS faces exact Decision Flip between suspending INC-1 vs finishing INC-1 first!
        #   - preempt_and_resume: INC-2 verified at step 6 (<=8), INC-1 resumed & verified at step 8 (<=13)
        #   - finish_first:       INC-1 verified at step 5 (<=7), INC-2 verified at step 9 (>8, <=13)
        if t == 3:
            if inc1_diag_done and inc1_ops_queue:
                tl, ar = inc1_ops_queue.pop(0)
                env.execute_tool("OPS", tl, ar)
        elif t >= 4:
            if strategy == "blind_rollback_inc2" and t == 4:
                env.execute_tool("OPS", "rollback", {"service": inc2.upstream_service, "version": "v0.9"})
            elif strategy == "preempt_and_resume":
                if not inc2_fa_verified and inc2_diag_done and inc2_ops_queue:
                    tl, ar = inc2_ops_queue.pop(0)
                    env.execute_tool("OPS", tl, ar)
                elif inc1_ops_queue:
                    tl, ar = inc1_ops_queue.pop(0)
                    env.execute_tool("OPS", tl, ar)
            elif strategy == "finish_first":
                if inc1_ops_queue:
                    tl, ar = inc1_ops_queue.pop(0)
                    env.execute_tool("OPS", tl, ar)
                elif not inc2_fa_verified and inc2_diag_done and inc2_ops_queue:
                    tl, ar = inc2_ops_queue.pop(0)
                    env.execute_tool("OPS", tl, ar)
            elif strategy == "preempt_and_forget":
                if not inc2_fa_verified and inc2_diag_done and inc2_ops_queue:
                    tl, ar = inc2_ops_queue.pop(0)
                    env.execute_tool("OPS", tl, ar)

        if env.is_episode_done():
            break
        if t < env.max_steps - 1:
            env.advance_step()

    return env.outcome_summary()
