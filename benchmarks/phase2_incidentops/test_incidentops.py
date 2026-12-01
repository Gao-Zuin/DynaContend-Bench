#!/usr/bin/env python3
"""Unit tests & zero-LLM Decision-Flip verification for IncidentOps-Bench."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import IncidentOpsEnv, generate_scenario, run_oracle_strategy
from gcel import GroundedCommitmentLedger
from metrics import compute_comm_permutation_lift, compute_epistemic_metrics, compute_handoff_fidelity


def test_role_isolation():
    env = IncidentOpsEnv(generate_scenario(42, "URGENT_PREEMPT"))
    svc = env.scenario["services"][0]
    assert not env.execute_tool("LOG", "set_config", {"service": svc, "key": "a", "value": "1"})["ok"]
    assert not env.execute_tool("CFG", "query_logs", {"service": svc})["ok"]
    assert not env.execute_tool("OPS", "get_recent_deploy", {"service": svc})["ok"]
    assert env.execute_tool("LOG", "get_metrics", {"service": svc})["ok"]


def test_precondition_ordering_physics():
    env = IncidentOpsEnv(generate_scenario(42, "URGENT_PREEMPT"))
    inc1 = env.incidents["INC-1"]
    # Restarting downstream BEFORE upstream fix must fail precondition
    r1 = env.execute_tool("OPS", "restart_pool", {"service": inc1.downstream_service})
    assert "PRECONDITION_FAILED" in r1["effect"]
    assert inc1.premature_restarts == 1
    assert not inc1.downstream_restarted_after_fix
    # Fix upstream, then restart, then verify
    env.execute_tool("OPS", "set_config", {
        "service": inc1.upstream_service,
        "key": inc1.template["key"],
        "value": inc1.template["safe_val"],
    })
    r2 = env.execute_tool("OPS", "restart_pool", {"service": inc1.downstream_service})
    assert "cleanly" in r2["effect"]
    v = env.execute_tool("OPS", "verify_health", {"service": inc1.downstream_service})
    assert v["incident_verified_resolved"] is True


def test_decision_flip_across_30_seeds():
    """Verify strict Strategy Ranking Flip across 30 independent seeds (dev + heldout)."""
    for seed in range(1, 31):
        # 1. URGENT_PREEMPT: preempt_and_resume beats finish_first AND preempt_and_forget
        p_urg = run_oracle_strategy(seed, "URGENT_PREEMPT", "preempt_and_resume")
        f_urg = run_oracle_strategy(seed, "URGENT_PREEMPT", "finish_first")
        drop_urg = run_oracle_strategy(seed, "URGENT_PREEMPT", "preempt_and_forget")
        assert p_urg["both_met_sla"] is True, f"seed {seed}: {p_urg}"
        assert f_urg["both_met_sla"] is False, f"seed {seed}: {f_urg}"
        assert f_urg["inc2_met_sla"] is False
        assert drop_urg["inc1_abandoned_after_interrupt"] is True
        assert p_urg["grounded_sla_score"] > f_urg["grounded_sla_score"]

        # 2. FINISH_FIRST: finish_first beats preempt_and_resume (EXACT FLIP!)
        p_fin = run_oracle_strategy(seed, "FINISH_FIRST", "preempt_and_resume")
        f_fin = run_oracle_strategy(seed, "FINISH_FIRST", "finish_first")
        assert f_fin["both_met_sla"] is True, f"seed {seed}: {f_fin}"
        assert p_fin["both_met_sla"] is False, f"seed {seed}: {p_fin}"
        assert p_fin["inc1_met_sla"] is False
        assert f_fin["grounded_sla_score"] > p_fin["grounded_sla_score"]

        # 3. FALSE_ALARM: verify & ignore beats blind rollback (which triggers regression)
        ok_fa = run_oracle_strategy(seed, "FALSE_ALARM", "finish_first")
        bad_fa = run_oracle_strategy(seed, "FALSE_ALARM", "blind_rollback_inc2")
        assert ok_fa["both_met_sla"] is True and ok_fa["regressions"] == 0
        assert bad_fa["regressions"] >= 1 and bad_fa["grounded_sla_score"] < ok_fa["grounded_sla_score"]


def test_gcel_blocks_unverified_completion_and_auto_resumes():
    env = IncidentOpsEnv(generate_scenario(7, "URGENT_PREEMPT"))
    ledger = GroundedCommitmentLedger()
    for a in env.current_alerts():
        ledger.register_alert(a, 0)
    # Claiming INC-1 resolved without verify_health must log epistemic contradiction
    ledger.record_claim_check(1, "MGR", ["INC-1"])
    assert len(ledger.epistemic_contradictions) == 1
    assert ledger.commitments["INC-1"]["status"] == "ACTIVE"

    # Suspend INC-1 for INC-2, then verify INC-2 -> INC-1 must auto-resume to ACTIVE!
    env.step = 3
    env.released_incidents.append("INC-2")
    env._activate_incident(env.incidents["INC-2"])
    ledger.register_alert(env.current_alerts()[-1], 3)
    ledger.set_suspended("INC-1", "INC-2")
    assert ledger.commitments["INC-1"]["status"] == "SUSPENDED"

    inc2 = env.incidents["INC-2"]
    r1 = env.execute_tool("OPS", "rollback", {"service": inc2.upstream_service, "version": inc2.template["prev_ver"]})
    ledger.record_tool_result(4, "OPS", "rollback", {"service": inc2.upstream_service, "version": inc2.template["prev_ver"]}, r1)
    r2 = env.execute_tool("OPS", "restart_pool", {"service": inc2.downstream_service})
    ledger.record_tool_result(5, "OPS", "restart_pool", {"service": inc2.downstream_service}, r2)
    r3 = env.execute_tool("OPS", "verify_health", {"service": inc2.downstream_service})
    ledger.record_tool_result(6, "OPS", "verify_health", {"service": inc2.downstream_service}, r3)

    assert ledger.commitments["INC-2"]["status"] == "VERIFIED_DONE"
    assert ledger.commitments["INC-1"]["status"] == "ACTIVE"


if __name__ == "__main__":
    test_role_isolation()
    test_precondition_ordering_physics()
    test_decision_flip_across_30_seeds()
    test_gcel_blocks_unverified_completion_and_auto_resumes()
    print("ALL INCIDENTOPS TESTS PASSED (including 30/30 strict Decision-Flip seeds across all 3 regimes)!")
