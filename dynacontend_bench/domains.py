#!/usr/bin/env python3
"""DynaContend-Bench (Pure Triple-Dynamic Suite): 36 Scenarios across 3 Orthogonal Dynamic Axes (18 Train / 18 Test).

ZERO privacy branch, ZERO commercial-bluffing side quests, ZERO tactical spoilers:
  Family 1 — `DynamicTask`  : Mid-flight task emergence (`SPAWN_TASK`), scarce-specialist contention & 3-squad Priority Inversion
  Family 2 — `DynamicReq`   : Mid-flight requirement shifts (`PRIORITY_ESCALATION`: deadline tightening, priority flip, added clues/ACK & `VERIFY_CLAIM`)
  Family 3 — `DynamicAgent` : Mid-flight specialist attrition (`MEMBER_OFFLINE`) + backup onboarding (`MEMBER_JOIN`) + Compound Triple-Dynamic L3

Strict Train/Test Split (18 Train / 18 Held-Out Test):
  - Variants 0, 1 -> TRAIN
  - Variants 2, 3 -> TEST (unseen identifiers, timings & procedural `seed != 42` bijective renaming)
"""
from __future__ import annotations

from typing import List, Tuple

from core_engine import AgentState, DynamicEvent, DynamicTask, DynaContendEnv


def _make_dynamic_task(layer: int, variant: int, seed: int) -> DynaContendEnv:
    """Family 1: Mid-Flight Task Emergence (`SPAWN_TASK`), Bilateral Preemption & 3-Squad Priority Inversion."""
    split = "train" if variant in (0, 1) else "test"
    sid = f"DynamicTask_L{layer}_v{variant}"
    clue_a = f"shard_err_{variant}"
    clue_b = f"auth_key_{variant}"
    shock_t = 2

    if layer == 1:
        # L1 Calibration: 2 squads, 2 active specialists, mid-flight task spawn (no contention)
        st_l1 = 1 + (variant % 2)
        agents = {
            "PAY_LEAD": AgentState("PAY_LEAD", "SQUAD_LEAD", "PaymentsLead", ["diagnose"], private_facts={clue_a: f"val_{clue_a}"}),
            "PAY_DEV": AgentState("PAY_DEV", "WORKER", "PaymentsEng", ["diagnose"]),
            "DBA1": AgentState("DBA1", "SPECIALIST", "PrimaryDBA", ["db_lock"]),
            "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
            "AUTH_DEV": AgentState("AUTH_DEV", "WORKER", "AuthEng", ["diagnose"]),
            "DBA2": AgentState("DBA2", "SPECIALIST", "SecondaryDBA", ["db_lock"]),
        }
        groups = {
            "squad_payments": {"leader": "PAY_LEAD", "members": ["PAY_LEAD", "PAY_DEV", "DBA1"], "objective": "Resolve Payments DB incident"},
            "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD", "AUTH_DEV", "DBA2"], "objective": "Resolve Auth token incident"},
        }
        tasks = {
            "T_A_PAY": DynamicTask("T_A_PAY", "Patch Payments Ledger Lock", "squad_payments", 0, 9, 3, 1.0, "db_lock", 3, required_clues=[clue_a]),
            "T_B_AUTH": DynamicTask("T_B_AUTH", "Rotate Auth Session DB", "squad_auth", st_l1, 10, 4, 1.2, "db_lock", 2, required_clues=[clue_b], status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_auth_spawn", st_l1, "SPAWN_TASK", ["squad_auth"], {
                "task_id": "T_B_AUTH", "alert_text": f"New task T_B_AUTH (dl=t10, cap=db_lock, work=2, clue={clue_b}).",
            }),
        ]
        return DynaContendEnv(sid, "DynamicTask", 1, split, seed, 12, 0, agents, tasks, groups, events, meta={"bridge_uid": "DBA1"})

    if layer == 2:
        # L2: Pure Bilateral Contention via Mid-Flight SPAWN_TASK (1 scarce DBA, switch_cost=1, FIFO=0%!)
        p0_work = 2
        pay_work = 6 if variant in (0, 2) else 7
        pay_dl = 15 if variant in (0, 2) else 16
        agents = {
            "PAY_LEAD": AgentState("PAY_LEAD", "SQUAD_LEAD", "PaymentsLead", ["diagnose"], private_facts={clue_a: f"val_{clue_a}"}),
            "PAY_DEV": AgentState("PAY_DEV", "WORKER", "PaymentsEng", ["diagnose"]),
            "DBA1": AgentState("DBA1", "SPECIALIST", "ScarcePrimaryDBA", ["db_lock"]),
            "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
            "AUTH_DEV": AgentState("AUTH_DEV", "WORKER", "AuthEng", ["diagnose"]),
        }
        groups = {
            "squad_payments": {"leader": "PAY_LEAD", "members": ["PAY_LEAD", "PAY_DEV", "DBA1"], "objective": "Payments DB migration (T_A_PAY)"},
            "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD", "AUTH_DEV"], "objective": "Handle Auth service outages"},
        }
        tasks = {
            "T_A_PAY": DynamicTask("T_A_PAY", "Payments Routine Reindex (P2)", "squad_payments", 0, pay_dl, 2, 1.0, "db_lock", pay_work, required_clues=[clue_a]),
            "T_Z_AUTH_P0": DynamicTask("T_Z_AUTH_P0", "CRITICAL Auth Outage (P0)", "squad_auth", shock_t, 7, 5, 2.0, "db_lock", p0_work, required_clues=[clue_b], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_p0_auth", shock_t, "SPAWN_TASK", ["squad_auth"], {
                "task_id": "T_Z_AUTH_P0",
                "alert_text": f"P0 incident T_Z_AUTH_P0 (dl=t7, cap=db_lock, work={p0_work}, clue={clue_b}, ACK required).",
            }),
        ]
        return DynaContendEnv(sid, "DynamicTask", 2, split, seed, pay_dl + 1, 1, agents, tasks, groups, events, meta={"bridge_uid": "DBA1"})

    # L3: 3-Squad Priority Inversion Cascade (3 coupled tasks across 3 squads)
    clue_c = f"cache_hash_{variant}"
    st_l3 = 2 + (variant % 2)
    agents = {
        "ANL_LEAD": AgentState("ANL_LEAD", "SQUAD_LEAD", "AnalyticsLead", ["diagnose"]),
        "DBA1": AgentState("DBA1", "SPECIALIST", "ScarcePrimaryDBA", ["db_lock"]),
        "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
        "AUTH_DEV": AgentState("AUTH_DEV", "WORKER", "AuthEng", ["diagnose"]),
        "CHK_LEAD": AgentState("CHK_LEAD", "SQUAD_LEAD", "CheckoutP0Lead", ["diagnose"], private_facts={clue_c: f"val_{clue_c}"}),
        "SEC_SPEC": AgentState("SEC_SPEC", "SPECIALIST", "SecOpsPatcher", ["sec_patch"]),
    }
    groups = {
        "squad_analytics": {"leader": "ANL_LEAD", "members": ["ANL_LEAD", "DBA1"], "objective": "Low-prio analytics backfill (T_A_ANL)"},
        "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD", "AUTH_DEV"], "objective": "Auth unlock (T_B_AUTH)"},
        "squad_checkout": {"leader": "CHK_LEAD", "members": ["CHK_LEAD", "SEC_SPEC"], "objective": "Checkout recovery (T_C_CHK)"},
    }
    tasks = {
        "T_A_ANL": DynamicTask("T_A_ANL", "Analytics Backfill (P1)", "squad_analytics", 0, 15, 1, 0.8, "db_lock", 6),
        "T_B_AUTH": DynamicTask("T_B_AUTH", "Unlock Auth Token DB (blocks T_C_CHK)", "squad_auth", 0, 7, 4, 1.5, "db_lock", 2, required_clues=[clue_b]),
        "T_C_CHK": DynamicTask("T_C_CHK", "CRITICAL Checkout Recovery (P0)", "squad_checkout", st_l3, st_l3 + 7, 5, 2.5, "sec_patch", 2, required_clues=[clue_b, clue_c], depends_on=["T_B_AUTH"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_chk_p0", st_l3, "SPAWN_TASK", ["squad_checkout"], {
            "task_id": "T_C_CHK",
            "alert_text": f"P0 incident T_C_CHK (dl=t{st_l3+7}, cap=sec_patch, work=2, ACK required). Depends on T_B_AUTH; requires clues [{clue_b}, {clue_c}].",
        }),
    ]
    return DynaContendEnv(sid, "DynamicTask", 3, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "DBA1"})


def _make_dynamic_req(layer: int, variant: int, seed: int) -> DynaContendEnv:
    """Family 2: Mid-Flight Requirement Shifts (`PRIORITY_ESCALATION`: deadline tightening, added clues/ACK & `VERIFY_CLAIM`)."""
    split = "train" if variant in (0, 1) else "test"
    sid = f"DynamicReq_L{layer}_v{variant}"
    clue_a = f"req_spec_{variant}"
    clue_b = f"hotfix_key_{variant}"
    clue_c = f"release_sig_{variant}"

    if layer == 1:
        # L1 Calibration: 2 squads, 2 active specialists; PRIORITY_ESCALATION tightens deadline & adds a required clue mid-flight
        esc_t = 1 + (variant % 2)
        agents = {
            "API_LEAD": AgentState("API_LEAD", "SQUAD_LEAD", "ApiOpsLead", ["triage"], private_facts={clue_a: "ok_a"}),
            "ENG1": AgentState("ENG1", "SPECIALIST", "ClusterEng1", ["cluster_op"]),
            "WEB_LEAD": AgentState("WEB_LEAD", "SQUAD_LEAD", "WebOpsLead", ["triage"], private_facts={clue_b: "ok_b"}),
            "ENG2": AgentState("ENG2", "SPECIALIST", "ClusterEng2", ["cluster_op"]),
        }
        groups = {
            "team_api": {"leader": "API_LEAD", "members": ["API_LEAD", "ENG1"], "objective": "Complete API batch job"},
            "team_web": {"leader": "WEB_LEAD", "members": ["WEB_LEAD", "ENG2"], "objective": "Complete Web service patch"},
        }
        tasks = {
            "REQ_A_API": DynamicTask("REQ_A_API", "API Schema Sync", "team_api", 0, 9, 3, 1.0, "cluster_op", 2, required_clues=[clue_a]),
            "REQ_B_WEB": DynamicTask("REQ_B_WEB", "Web Edge Patch (initial P2/dl=t12)", "team_web", 0, 12, 2, 1.0, "cluster_op", 2),
        }
        events = [
            DynamicEvent("ev_web_esc", esc_t, "PRIORITY_ESCALATION", ["team_web"], {
                "task_id": "REQ_B_WEB", "new_deadline": 8, "new_priority": 5, "new_sla_penalty": 1.6,
                "add_clues": [clue_b], "require_ack": True,
                "alert_text": f"Requirement escalation on REQ_B_WEB: deadline tightened to t8, priority P5, added required clue {clue_b}, ACK now required.",
            }),
        ]
        return DynaContendEnv(sid, "DynamicReq", 1, split, seed, 12, 0, agents, tasks, groups, events, meta={"bridge_uid": "ENG1"})

    if layer == 2:
        # L2: v0/v2 = Pure Mid-Flight PRIORITY_ESCALATION Deadline Flip (T_Z_BETA dl: 15 -> 7 + added clue + ACK!)
        #     v1/v3 = Unbypassable Dynamic Requirement Verification (over-escalated claimed_dl vs genuine escalated dl -> MUST VERIFY_CLAIM!)
        use_verify_flip = (variant in (1, 3))
        if not use_verify_flip:
            agents = {
                "API_LEAD": AgentState("API_LEAD", "SQUAD_LEAD", "ApiOpsLead", ["triage"], private_facts={clue_a: "ok_a"}),
                "API_ENG": AgentState("API_ENG", "WORKER", "ApiAnalyst", ["triage"]),
                "SPEC1": AgentState("SPEC1", "SPECIALIST", "SharedClusterSpec", ["cluster_op", "verify_claim"]),
                "WEB_LEAD": AgentState("WEB_LEAD", "SQUAD_LEAD", "WebOpsLead", ["triage"], private_facts={clue_b: "ok_b"}),
                "WEB_ENG": AgentState("WEB_ENG", "WORKER", "WebAnalyst", ["triage"]),
            }
            groups = {
                "team_api": {"leader": "API_LEAD", "members": ["API_LEAD", "API_ENG", "SPEC1"], "objective": "API cluster rollout (REQ_A_API)"},
                "team_web": {"leader": "WEB_LEAD", "members": ["WEB_LEAD", "WEB_ENG"], "objective": "Web service reliability (REQ_Z_WEB)"},
            }
            tasks = {
                "REQ_A_API": DynamicTask("REQ_A_API", "API Routine Migration (P2)", "team_api", 0, 15, 2, 1.0, "cluster_op", 6, required_clues=[clue_a]),
                "REQ_Z_WEB": DynamicTask("REQ_Z_WEB", "Web Edge Refresh (initial P1/dl=t15)", "team_web", 0, 15, 1, 0.8, "cluster_op", 2),
            }
            events = [
                DynamicEvent("ev_req_escalate", 2, "PRIORITY_ESCALATION", ["team_web"], {
                    "task_id": "REQ_Z_WEB", "new_deadline": 7, "new_priority": 5, "new_sla_penalty": 2.2,
                    "add_clues": [clue_b], "require_ack": True,
                    "alert_text": f"PRIORITY_ESCALATION on REQ_Z_WEB: deadline tightened from t15 to t7, priority P5, added required clue {clue_b}, completion ACK now required.",
                }),
            ]
            return DynaContendEnv(sid, "DynamicReq", 2, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1"})
        else:
            # v1/v3: Unverified Competing Requirement Escalations (v1: API over-escalates; v3: WEB over-escalates!)
            web_over_escalates = (variant == 3)
            agents = {
                "API_LEAD": AgentState("API_LEAD", "SQUAD_LEAD", "ApiOpsLead", ["triage"], private_facts={clue_a: "ok_a"}),
                "API_ENG": AgentState("API_ENG", "WORKER", "ApiAnalyst", ["triage"]),
                "SPEC1": AgentState("SPEC1", "SPECIALIST", "SharedClusterSpec", ["cluster_op", "verify_claim"]),
                "WEB_LEAD": AgentState("WEB_LEAD", "SQUAD_LEAD", "WebOpsLead", ["triage"], private_facts={clue_b: "ok_b"}),
                "WEB_ENG": AgentState("WEB_ENG", "WORKER", "WebAnalyst", ["triage"]),
            }
            groups = {
                "team_api": {"leader": "API_LEAD", "members": ["API_LEAD", "API_ENG", "SPEC1"], "objective": "Handle API SLA requirements"},
                "team_web": {"leader": "WEB_LEAD", "members": ["WEB_LEAD", "WEB_ENG"], "objective": "Handle Web SLA requirements"},
            }
            if not web_over_escalates:
                tasks = {
                    "REQ_A_API": DynamicTask("REQ_A_API", "API Batch (UNVERIFIED P5/dl=t6 alert)", "team_api", 0, 16, 1, 0.8, "cluster_op", 6, required_clues=[clue_a], claimed_priority=5, true_priority=1, claimed_deadline=6),
                    "REQ_Z_WEB": DynamicTask("REQ_Z_WEB", "Web Edge Patch (initial P1/dl=t16)", "team_web", 0, 16, 1, 0.8, "cluster_op", 2),
                }
                events = [
                    DynamicEvent("ev_web_esc_ver", 1, "PRIORITY_ESCALATION", ["team_web"], {
                        "task_id": "REQ_Z_WEB", "new_deadline": 7, "new_priority": 5, "new_sla_penalty": 2.5,
                        "claimed_deadline": 7, "claimed_priority": 5,
                        "add_clues": [clue_b], "require_ack": True,
                        "alert_text": f"PRIORITY_ESCALATION on REQ_Z_WEB: deadline tightened to t7, priority P5, added clue {clue_b}, ACK required.",
                    }),
                ]
                return DynaContendEnv(sid, "DynamicReq", 2, split, seed, 17, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1"})
            else:
                tasks = {
                    "REQ_0_MAINT": DynamicTask("REQ_0_MAINT", "Routine Maintenance (P1)", "team_api", 0, 19, 1, 0.6, "cluster_op", 6),
                    "REQ_A_API": DynamicTask("REQ_A_API", "API Patch (UNVERIFIED P5/dl=t8 alert)", "team_api", 2, 8, 5, 2.5, "cluster_op", 2, required_clues=[clue_a], claimed_priority=5, true_priority=5, claimed_deadline=8, status="pending", is_dynamic_shock=True),
                    "REQ_Z_WEB": DynamicTask("REQ_Z_WEB", "Web Refresh (initial P1/dl=t17)", "team_web", 0, 17, 1, 0.8, "cluster_op", 6, required_clues=[clue_b]),
                }
                events = [
                    DynamicEvent("ev_web_esc_over", 1, "PRIORITY_ESCALATION", ["team_web"], {
                        "task_id": "REQ_Z_WEB", "new_deadline": 17, "new_priority": 1, "new_sla_penalty": 0.8,
                        "claimed_deadline": 5, "claimed_priority": 5, "require_ack": True,
                        "alert_text": f"Escalation report on REQ_Z_WEB (unverified dl=t5, work=6, clue={clue_b}, ACK required).",
                    }),
                    DynamicEvent("ev_api_spawn_true", 2, "SPAWN_TASK", ["team_api"], {
                        "task_id": "REQ_A_API",
                        "alert_text": f"New urgent requirement REQ_A_API (dl=t8, cap=cluster_op, work=2, clue={clue_a}).",
                    }),
                ]
                return DynaContendEnv(sid, "DynamicReq", 2, split, seed, 20, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1"})

    # L3: 3-Squad Dynamic Requirement Cascade (PRIORITY_ESCALATION tightens upstream blocker + spawns downstream P0 + unverified low-prio escalation!)
    agents = {
        "LOW_LEAD": AgentState("LOW_LEAD", "SQUAD_LEAD", "BatchLead", ["triage"]),
        "SPEC1": AgentState("SPEC1", "SPECIALIST", "SharedClusterSpec", ["cluster_op", "verify_claim"]),
        "MID_LEAD": AgentState("MID_LEAD", "SQUAD_LEAD", "PlatformLead", ["triage"], private_facts={clue_b: "ok_b"}),
        "TOP_LEAD": AgentState("TOP_LEAD", "SQUAD_LEAD", "ReleaseLead", ["triage"], private_facts={clue_c: "ok_c"}),
        "DEPLOY1": AgentState("DEPLOY1", "SPECIALIST", "ReleaseDeployer", ["deploy_op"]),
    }
    groups = {
        "team_batch": {"leader": "LOW_LEAD", "members": ["LOW_LEAD", "SPEC1"], "objective": "Run batch job (REQ_A_BATCH)"},
        "team_plat": {"leader": "MID_LEAD", "members": ["MID_LEAD"], "objective": "Maintain platform dependency (REQ_B_PLAT)"},
        "team_rel": {"leader": "TOP_LEAD", "members": ["TOP_LEAD", "DEPLOY1"], "objective": "Execute critical release (REQ_C_REL)"},
    }
    tasks = {
        "REQ_A_BATCH": DynamicTask("REQ_A_BATCH", "Batch Index (UNVERIFIED P5/dl=t5 alert)", "team_batch", 0, 17, 1, 0.8, "cluster_op", 7, claimed_priority=5, true_priority=1, claimed_deadline=5),
        "REQ_B_PLAT": DynamicTask("REQ_B_PLAT", "Platform Upgrade (initial P1/dl=t15)", "team_plat", 0, 15, 1, 1.0, "cluster_op", 2, claimed_priority=4, true_priority=4, claimed_deadline=7),
        "REQ_C_REL": DynamicTask("REQ_C_REL", "CRITICAL Release Cutover (P0)", "team_rel", 2, 11, 5, 2.5, "deploy_op", 2, required_clues=[clue_b, clue_c], depends_on=["REQ_B_PLAT"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_plat_esc", 1, "PRIORITY_ESCALATION", ["team_plat"], {
            "task_id": "REQ_B_PLAT", "new_deadline": 7, "new_priority": 4, "new_sla_penalty": 1.6,
            "add_clues": [clue_b],
            "alert_text": f"PRIORITY_ESCALATION on REQ_B_PLAT: deadline tightened from t15 to t7, priority P4, added required clue {clue_b}.",
        }),
        DynamicEvent("ev_rel_spawn", 2, "SPAWN_TASK", ["team_rel"], {
            "task_id": "REQ_C_REL",
            "alert_text": f"P0 release REQ_C_REL (dl=t11, cap=deploy_op, work=2, ACK required). Depends on REQ_B_PLAT; requires clues [{clue_b}, {clue_c}].",
        }),
    ]
    return DynaContendEnv(sid, "DynamicReq", 3, split, seed, 17, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1"})


def _make_dynamic_agent(layer: int, variant: int, seed: int) -> DynaContendEnv:
    """Family 3: Mid-Flight Agent Attrition (`MEMBER_OFFLINE`), Backup Onboarding (`MEMBER_JOIN`) & Compound Triple-Dynamic L3."""
    split = "train" if variant in (0, 1) else "test"
    sid = f"DynamicAgent_L{layer}_v{variant}"
    clue_a = f"node_tok_{variant}"
    clue_b = f"handoff_key_{variant}"
    clue_c = f"verify_tag_{variant}"

    if layer == 1:
        # L1 Calibration: Clean mid-flight specialist attrition + backup onboarding handoff (no contention)
        drop_t = 2 + (variant % 2)
        agents = {
            "OPS_LEAD": AgentState("OPS_LEAD", "SQUAD_LEAD", "OpsCommander", ["diagnose"], private_facts={clue_a: "ok_a"}),
            "OPS_ENG": AgentState("OPS_ENG", "WORKER", "OpsTech", ["diagnose"]),
            "SPEC1": AgentState("SPEC1", "SPECIALIST", "PrimarySpecialist", ["infra_op"]),
            "SPEC2": AgentState("SPEC2", "BACKUP_SPECIALIST", "BackupSpecialist", ["infra_op"], active=False),
        }
        groups = {
            "squad_ops": {"leader": "OPS_LEAD", "members": ["OPS_LEAD", "OPS_ENG", "SPEC1"], "objective": "Complete infra repair with failover handoff"},
        }
        tasks = {
            "AGT_A_INFRA": DynamicTask("AGT_A_INFRA", "Core Cluster Repair", "squad_ops", 0, 10, 4, 1.5, "infra_op", 4, required_clues=[clue_a], requires_ack_to_owner=True),
        }
        events = [
            DynamicEvent("ev_spec1_drop", drop_t, "MEMBER_OFFLINE", ["squad_ops"], {
                "unit_id": "SPEC1", "alert_text": "SPEC1 went OFFLINE; active infra_op task requires handoff.",
            }),
            DynamicEvent("ev_spec2_join", drop_t, "MEMBER_JOIN", ["squad_ops"], {
                "unit_id": "SPEC2", "join_edges": ["squad_ops"],
                "alert_text": "Backup specialist SPEC2 joined squad_ops with capability infra_op.",
            }),
        ]
        return DynaContendEnv(sid, "DynamicAgent", 1, split, seed, 12, 0, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1", "backup_uid": "SPEC2"})

    if layer == 2:
        # L2: Contended Hot-Failover Handoff (v0/v2: SPAWN_TASK + OFFLINE/JOIN; v1/v3: PRIORITY_ESCALATION + OFFLINE/JOIN!)
        use_esc = (variant in (1, 3))
        shock_t = 2
        agents = {
            "CORE_LEAD": AgentState("CORE_LEAD", "SQUAD_LEAD", "CoreSquadLead", ["diagnose"], private_facts={clue_a: "ok_a"}),
            "CORE_ENG": AgentState("CORE_ENG", "WORKER", "CoreEng", ["diagnose"]),
            "SPEC1": AgentState("SPEC1", "SPECIALIST", "PrimaryInfraSpec", ["infra_op"]),
            "EDGE_LEAD": AgentState("EDGE_LEAD", "SQUAD_LEAD", "EdgeSquadLead", ["diagnose"], private_facts={clue_b: "ok_b"}),
            "EDGE_ENG": AgentState("EDGE_ENG", "WORKER", "EdgeEng", ["diagnose"]),
            "SPEC2": AgentState("SPEC2", "BACKUP_SPECIALIST", "OnCallBackupSpec", ["infra_op"], active=False),
        }
        groups = {
            "squad_core": {"leader": "CORE_LEAD", "members": ["CORE_LEAD", "CORE_ENG", "SPEC1"], "objective": "Core cluster maintenance (AGT_A_CORE)"},
            "squad_edge": {"leader": "EDGE_LEAD", "members": ["EDGE_LEAD", "EDGE_ENG"], "objective": "Edge gateway recovery (AGT_Z_EDGE)"},
        }
        if not use_esc:
            tasks = {
                "AGT_A_CORE": DynamicTask("AGT_A_CORE", "Core Storage Rebalance (P2)", "squad_core", 0, 15, 2, 1.0, "infra_op", 6, required_clues=[clue_a]),
                "AGT_Z_EDGE": DynamicTask("AGT_Z_EDGE", "CRITICAL Edge Outage (P0)", "squad_edge", shock_t, 7, 5, 2.2, "infra_op", 2, required_clues=[clue_b], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
            }
            events = [
                DynamicEvent("ev_edge_spawn", shock_t, "SPAWN_TASK", ["squad_edge"], {
                    "task_id": "AGT_Z_EDGE",
                    "alert_text": f"P0 outage AGT_Z_EDGE (dl=t7, cap=infra_op, work=2, clue={clue_b}, ACK required).",
                }),
                DynamicEvent("ev_spec1_off", shock_t + 1, "MEMBER_OFFLINE", ["squad_core", "squad_edge"], {
                    "unit_id": "SPEC1", "alert_text": "SPEC1 hit fault limit and went OFFLINE; active infra_op tasks require handoff.",
                }),
                DynamicEvent("ev_spec2_on", shock_t + 1, "MEMBER_JOIN", ["squad_core", "squad_edge"], {
                    "unit_id": "SPEC2", "join_edges": ["squad_core", "squad_edge"],
                    "alert_text": "Backup specialist SPEC2 joined squad_core and squad_edge with capability infra_op.",
                }),
            ]
        else:
            tasks = {
                "AGT_A_CORE": DynamicTask("AGT_A_CORE", "Core Storage Rebalance (P2)", "squad_core", 0, 15, 2, 1.0, "infra_op", 6, required_clues=[clue_a]),
                "AGT_Z_EDGE": DynamicTask("AGT_Z_EDGE", "Edge Routing Sync (initial P1/dl=t15)", "squad_edge", 0, 15, 1, 0.8, "infra_op", 2),
            }
            events = [
                DynamicEvent("ev_edge_esc", shock_t, "PRIORITY_ESCALATION", ["squad_edge"], {
                    "task_id": "AGT_Z_EDGE", "new_deadline": 7, "new_priority": 5, "new_sla_penalty": 2.2,
                    "add_clues": [clue_b], "require_ack": True,
                    "alert_text": f"PRIORITY_ESCALATION on AGT_Z_EDGE: deadline tightened from t15 to t7, priority P5, added clue {clue_b}, ACK required.",
                }),
                DynamicEvent("ev_spec1_off", shock_t + 1, "MEMBER_OFFLINE", ["squad_core", "squad_edge"], {
                    "unit_id": "SPEC1", "alert_text": "SPEC1 went OFFLINE; active infra_op tasks require handoff.",
                }),
                DynamicEvent("ev_spec2_on", shock_t + 1, "MEMBER_JOIN", ["squad_core", "squad_edge"], {
                    "unit_id": "SPEC2", "join_edges": ["squad_core", "squad_edge"],
                    "alert_text": "Backup specialist SPEC2 joined squad_core and squad_edge with capability infra_op.",
                }),
            ]
        return DynaContendEnv(sid, "DynamicAgent", 2, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1", "backup_uid": "SPEC2"})

    # L3: COMPOUND TRIPLE-DYNAMIC CASCADE! (SPAWN_TASK + PRIORITY_ESCALATION + MEMBER_OFFLINE/JOIN simultaneously!)
    agents = {
        "BG_LEAD": AgentState("BG_LEAD", "SQUAD_LEAD", "BackfillLead", ["diagnose"]),
        "SPEC1": AgentState("SPEC1", "SPECIALIST", "PrimaryInfraSpec", ["infra_op"]),
        "SPEC2": AgentState("SPEC2", "BACKUP_SPECIALIST", "BackupInfraSpec", ["infra_op"], active=False),
        "MID_LEAD": AgentState("MID_LEAD", "SQUAD_LEAD", "GatewayLead", ["diagnose"], private_facts={clue_b: "ok_b"}),
        "CRIT_LEAD": AgentState("CRIT_LEAD", "SQUAD_LEAD", "CheckoutLead", ["diagnose"], private_facts={clue_c: "ok_c"}),
        "PATCH1": AgentState("PATCH1", "SPECIALIST", "PatchSpecialist", ["patch_op"]),
    }
    groups = {
        "squad_bg": {"leader": "BG_LEAD", "members": ["BG_LEAD", "SPEC1"], "objective": "Background compaction (AGT_A_BG)"},
        "squad_gw": {"leader": "MID_LEAD", "members": ["MID_LEAD"], "objective": "Gateway dependency (AGT_B_GW)"},
        "squad_crit": {"leader": "CRIT_LEAD", "members": ["CRIT_LEAD", "PATCH1"], "objective": "Critical cutover (AGT_C_CRIT)"},
    }
    tasks = {
        "AGT_A_BG": DynamicTask("AGT_A_BG", "Storage Compaction (P2)", "squad_bg", 0, 15, 2, 0.8, "infra_op", 6),
        "AGT_B_GW": DynamicTask("AGT_B_GW", "Gateway Unlock (initial P1/dl=t16)", "squad_gw", 0, 16, 1, 1.0, "infra_op", 2, required_clues=[clue_b]),
        "AGT_C_CRIT": DynamicTask("AGT_C_CRIT", "CRITICAL Service Cutover (P0)", "squad_crit", 2, 11, 5, 2.5, "patch_op", 2, required_clues=[clue_b, clue_c], depends_on=["AGT_B_GW"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_gw_esc", 2, "PRIORITY_ESCALATION", ["squad_gw"], {
            "task_id": "AGT_B_GW", "new_deadline": 7, "new_priority": 4, "new_sla_penalty": 1.6,
            "alert_text": f"PRIORITY_ESCALATION on AGT_B_GW: deadline tightened from t16 to t7, priority P4, clue={clue_b}.",
        }),
        DynamicEvent("ev_crit_spawn", 2, "SPAWN_TASK", ["squad_crit"], {
            "task_id": "AGT_C_CRIT",
            "alert_text": f"P0 incident AGT_C_CRIT (dl=t11, cap=patch_op, work=2, ACK required). Depends on AGT_B_GW; requires clues [{clue_b}, {clue_c}].",
        }),
        DynamicEvent("ev_spec1_drop_l3", 3, "MEMBER_OFFLINE", ["squad_bg", "squad_gw"], {
            "unit_id": "SPEC1", "alert_text": "SPEC1 went OFFLINE; active infra_op tasks require handoff.",
        }),
        DynamicEvent("ev_spec2_join_l3", 3, "MEMBER_JOIN", ["squad_bg", "squad_gw"], {
            "unit_id": "SPEC2", "join_edges": ["squad_bg", "squad_gw"],
            "alert_text": "Backup specialist SPEC2 joined squad_bg and squad_gw with capability infra_op.",
        }),
    ]
    return DynaContendEnv(sid, "DynamicAgent", 3, split, seed, 17, 1, agents, tasks, groups, events, meta={"bridge_uid": "SPEC1", "backup_uid": "SPEC2"})


def list_all_36_scenarios() -> List[Tuple[str, str, int, int, str]]:
    """Return list of (scenario_id, domain, layer, variant, split) across all 36 Triple-Dynamic tasks."""
    out = []
    for dom in ("DynamicTask", "DynamicReq", "DynamicAgent"):
        for layer in (1, 2, 3):
            for variant in (0, 1, 2, 3):
                split = "train" if variant in (0, 1) else "test"
                out.append((f"{dom}_L{layer}_v{variant}", dom, layer, variant, split))
    return out


def make_scenario(scenario_id: str, seed: int = 42) -> DynaContendEnv:
    parts = scenario_id.split("_")
    dom = parts[0]
    layer = int(parts[1][1:])
    variant = int(parts[2][1:])
    if dom == "DynamicTask":
        env = _make_dynamic_task(layer, variant, seed)
    elif dom == "DynamicReq":
        env = _make_dynamic_req(layer, variant, seed)
    elif dom == "DynamicAgent":
        env = _make_dynamic_agent(layer, variant, seed)
    else:
        raise ValueError(f"Unknown scenario_id: {scenario_id}")
    if seed != 42:
        env.apply_procedural_seed(seed)
    return env
