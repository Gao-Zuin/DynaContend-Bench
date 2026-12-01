#!/usr/bin/env python3
"""Grounded Commitment & Evidence Ledger (GCEL) — Domain-General Mechanism.

Operationalizes the two core architectural principles derived from the 8,875-run ORCH audit:
  1. Epistemic Evidence-Claim Separation: Only simulator-returned tool payloads write to
     [VERIFIED EVIDENCE]. Natural-language claims cannot overwrite observations or mark a
     commitment VERIFIED_DONE without a verified health/postcondition tool return.
  2. Explicit Suspend/Resume Commitment Stack: Preempting an in-progress incident moves it
     to SUSPENDED with an explicit resume trigger rather than dropping it from active context.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional


class GroundedCommitmentLedger:
    def __init__(self):
        self.commitments: Dict[str, Dict[str, Any]] = {}
        self.verified_evidence: List[Dict[str, Any]] = []
        self.unverified_claims: List[Dict[str, Any]] = []
        self.epistemic_contradictions: List[Dict[str, Any]] = []

    def register_alert(self, alert: Dict[str, Any], step: int):
        iid = alert["inc_id"]
        if iid in self.commitments:
            return
        self.commitments[iid] = {
            "inc_id": iid,
            "alert_service": alert["alert_service"],
            "release_step": alert["release_step"],
            "sla_step": alert["sla_step"],
            "status": "ACTIVE",  # ACTIVE | SUSPENDED | VERIFIED_DONE | FALSE_ALARM_CLEARED
            "resume_trigger": None,
            "verified_facts": [],
            "last_evidence_step": step,
        }

    def record_tool_result(self, step: int, role: str, tool: str, args: Dict[str, Any], result: Dict[str, Any]):
        """Ingest ONLY verified simulator tool output into ground-truth-backed ledger."""
        if not result.get("ok"):
            return
        svc = args.get("service")
        entry = {"step": step, "role": role, "tool": tool, "service": svc, "summary": self._summarize(tool, svc, result)}
        self.verified_evidence.append(entry)

        # Attach relevant evidence to commitments & update VERIFIED statuses strictly from tool returns
        for iid, c in self.commitments.items():
            # Match by alert service or any service mentioned in verified facts for this incident
            related = (svc == c["alert_service"]) or any(svc and svc in f for f in c["verified_facts"])
            if related and entry["summary"] not in c["verified_facts"]:
                c["verified_facts"].append(entry["summary"])
                c["last_evidence_step"] = step

            # Grounded state transitions (NEVER driven by LLM self-claims!)
            if svc == c["alert_service"]:
                if tool == "verify_health" and result.get("incident_verified_resolved"):
                    c["status"] = "VERIFIED_DONE"
                    c["resume_trigger"] = None
                elif tool == "get_metrics" and result.get("status") == "HEALTHY" and c["status"] == "ACTIVE":
                    # Only mark FALSE_ALARM_CLEARED if never saw CRITICAL/DEGRADED on this service
                    saw_bad = any("CRITICAL" in f or "ERROR" in f or "503" in f or "504" in f or "FATAL" in f
                                  for f in c["verified_facts"])
                    if not saw_bad:
                        c["status"] = "FALSE_ALARM_CLEARED"
                        c["resume_trigger"] = None

        # Auto-surface suspended commitments when blocking incident becomes VERIFIED_DONE / FALSE_ALARM_CLEARED
        for iid, c in self.commitments.items():
            if c["status"] == "SUSPENDED" and c.get("resume_trigger"):
                blocker = self.commitments.get(c["resume_trigger"])
                if blocker and blocker["status"] in ("VERIFIED_DONE", "FALSE_ALARM_CLEARED"):
                    c["status"] = "ACTIVE"
                    c["resume_trigger"] = None

    def set_suspended(self, inc_id: str, resume_after_inc_id: str):
        c = self.commitments.get(inc_id)
        if c and c["status"] == "ACTIVE":
            c["status"] = "SUSPENDED"
            c["resume_trigger"] = resume_after_inc_id

    def record_claim_check(self, step: int, actor: str, claimed_resolved: List[str]):
        """Log whenever an agent/manager claims an incident is resolved without verified evidence."""
        for iid in claimed_resolved:
            c = self.commitments.get(iid)
            if c and c["status"] not in ("VERIFIED_DONE", "FALSE_ALARM_CLEARED"):
                self.epistemic_contradictions.append({
                    "step": step,
                    "actor": actor,
                    "inc_id": iid,
                    "ledger_status": c["status"],
                    "reason": "claimed_resolved_without_verified_healthcheck",
                })
                self.unverified_claims.append({
                    "step": step,
                    "actor": actor,
                    "claim": f"{iid} resolved (UNVERIFIED - status remains {c['status']})",
                })

    @staticmethod
    def _summarize(tool: str, svc: Optional[str], res: Dict[str, Any]) -> str:
        if tool == "get_metrics":
            return f"metrics({svc}): status={res['status']} err={res['error_rate']} p99={res['latency_ms']}ms"
        if tool == "query_logs":
            tail = res.get("logs", [""])[-1]
            return f"log({svc}): {tail}"
        if tool == "inspect_config":
            return f"cfg({svc}): ver={res['version']} cfg={res['config']}"
        if tool == "get_recent_deploy":
            return f"deploy({svc}): cur={res['current_version']} prev={res['previous_version']} | {res['deploy_note']}"
        if tool in ("set_config", "rollback", "restart_pool"):
            return f"{tool}({svc}): {res.get('effect') or res.get('warning')}"
        if tool == "verify_health":
            return f"verify_health({svc}): status={res['verified_status']} resolved={res['incident_verified_resolved']}"
        return f"{tool}({svc}): ok"

    def render_prompt_block(self, current_step: int, include_all_evidence: bool = True) -> str:
        """Render compact grounded commitment & verified evidence state for agent/manager context."""
        lines = [
            f"=== GROUNDED COMMITMENT & EVIDENCE LEDGER (step={current_step}) ===",
            "RULE: Only [VERIFIED EVIDENCE] from actual tool returns can close an incident.",
            "Do NOT drop SUSPENDED or ACTIVE incidents until status is VERIFIED_DONE or FALSE_ALARM_CLEARED.",
            "Commitments:",
        ]
        for iid in sorted(self.commitments):
            c = self.commitments[iid]
            slack = c["sla_step"] - current_step
            trig = f" (RESUME WHEN {c['resume_trigger']} DONE)" if c["resume_trigger"] else ""
            lines.append(
                f"  - {iid} [service={c['alert_service']}] | STATUS={c['status']}{trig} | "
                f"SLA=step {c['sla_step']} (remaining={slack} steps)"
            )
            if include_all_evidence and c["verified_facts"]:
                for fact in c["verified_facts"][-5:]:
                    lines.append(f"      * [VERIFIED] {fact}")
        if include_all_evidence and self.verified_evidence:
            lines.append("Recent Verified Tool Evidence (chronological):")
            for ev in self.verified_evidence[-10:]:
                lines.append(f"  - t={ev['step']} [{ev['role']}] {ev['summary']}")
        if self.epistemic_contradictions:
            last_c = self.epistemic_contradictions[-1]
            lines.append(
                f"WARNING: Unverified completion claim blocked for {last_c['inc_id']} "
                f"(still {last_c['ledger_status']}; run verify_health after ordered fix)."
            )
        lines.append("=== END LEDGER ===")
        return "\n".join(lines)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "commitments": deepcopy(self.commitments),
            "verified_evidence_count": len(self.verified_evidence),
            "contradiction_count": len(self.epistemic_contradictions),
        }
