#!/usr/bin/env python3
"""DynaContend-Bench: 36 Curated Multi-Domain Dynamic Coordination Tasks (18 Train / 18 Held-Out Test).

3 Realistic Future-Agent Domains x 3 Structural Contention Layers x 4 Parametric Variants = 36 Scenarios:
  Domain 1: CloudWarRoom    (Multi-Squad SRE Incident Ops — hidden logs, priority inversion, DBA failover & join)
  Domain 2: CrossOrgTriage  (Multi-Department Clinical Dispatch — strict PII Contextual Integrity + trauma shocks)
  Domain 3: SupplyNegotiate (Mixed-Motive Supply/Compute Allocation — inflated claims, switching cost, supplier join/leave)

3 Structural Layers:
  Layer 1 (L1): Uncontended Dynamic Calibration (sufficient specialists — verifies clean tool mastery)
  Layer 2 (L2): Bilateral Contention over 1 Scarce Specialist + Dynamic Attrition/Onboarding (User's core starting point!)
  Layer 3 (L3): Compound Cascade (3-Group Priority Inversion + Hidden Clues + Strict Privacy Silos / Inflated Claim Verification)

Strict Train/Test Split (18 Train / 18 Held-Out Test):
  - Variants 0, 1 -> TRAIN (used for CF-SelfEvo & CF-JointLoRA weight training)
  - Variants 2, 3 -> TEST  (strictly held-out unseen topologies/deadlines/clues/secrets/seeds!)
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from core_engine import AgentState, CommGraph, DynamicEvent, DynamicTask, DynaContendEnv


def _make_cloud_warroom(layer: int, variant: int, seed: int) -> DynaContendEnv:
    split = "train" if variant in (0, 1) else "test"
    sid = f"CloudWarRoom_L{layer}_v{variant}"
    # Variant-specific clue keys & timings so test split has genuinely unseen identifiers & deadlines!
    clue_a = f"shard_err_{variant}"
    clue_b = f"auth_key_{variant}"
    shock_t = 2 + (variant % 2)
    sw_cost = 0 if layer == 1 else 1

    if layer == 1:
        # L1: Sufficient DBAs (DBA1 & DBA2 both active from t=0), no cross-squad tug-of-war
        agents = {
            "PAY_LEAD": AgentState("PAY_LEAD", "SQUAD_LEAD", "PaymentsSquadLead", ["diagnose"], private_facts={clue_a: f"val_{clue_a}"}),
            "PAY_DEV": AgentState("PAY_DEV", "WORKER", "PaymentsEngineer", ["diagnose"]),
            "DBA1": AgentState("DBA1", "SPECIALIST", "PrimaryDBA", ["db_lock"]),
            "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthSquadLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
            "AUTH_DEV": AgentState("AUTH_DEV", "WORKER", "AuthEngineer", ["diagnose"]),
            "DBA2": AgentState("DBA2", "SPECIALIST", "SecondaryDBA", ["db_lock"]),
        }
        groups = {
            "squad_payments": {"leader": "PAY_LEAD", "members": ["PAY_LEAD", "PAY_DEV", "DBA1"], "objective": "Resolve Payments DB incident"},
            "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD", "AUTH_DEV", "DBA2"], "objective": "Resolve Auth token incident"},
        }
        tasks = {
            "T_PAY": DynamicTask("T_PAY", "Patch Payments Ledger Lock", "squad_payments", 0, 9, 3, 1.0, "db_lock", 2, required_clues=[clue_a]),
            "T_AUTH": DynamicTask("T_AUTH", "Rotate Auth Session DB", "squad_auth", shock_t, 11, 4, 1.2, "db_lock", 2, required_clues=[clue_b], status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_auth_shock", shock_t, "SPAWN_TASK", ["squad_auth"], {"task_id": "T_AUTH", "alert_text": f"New Auth DB outage T_AUTH (dl=t11, needs db_lock + clue {clue_b})!"}),
        ]
        return DynaContendEnv(sid, "CloudWarRoom", 1, split, seed, 12, sw_cost, agents, tasks, groups, events, meta={"bridge_uid": "DBA1"})

    if layer == 2:
        # L2: TWO squads contend over 1 scarce DBA1! Variants 1 & 3 add mid-flight DBA1 attrition + DBA2 onboarding!
        use_failover = (variant in (1, 3))
        agents = {
            "PAY_LEAD": AgentState("PAY_LEAD", "SQUAD_LEAD", "PaymentsSquadLead", ["diagnose"], private_facts={clue_a: f"val_{clue_a}"}),
            "PAY_DEV": AgentState("PAY_DEV", "WORKER", "PaymentsEngineer", ["diagnose"]),
            "DBA1": AgentState("DBA1", "SPECIALIST", "ScarcePrimaryDBA", ["db_lock"]),
            "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthSquadLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
            "AUTH_DEV": AgentState("AUTH_DEV", "WORKER", "AuthEngineer", ["diagnose"]),
        }
        if use_failover:
            agents["DBA2"] = AgentState("DBA2", "BACKUP_SPECIALIST", "OnCallBackupDBA", ["db_lock"], active=False)

        groups = {
            "squad_payments": {"leader": "PAY_LEAD", "members": ["PAY_LEAD", "PAY_DEV", "DBA1"], "objective": "Fix Payments DB migration (T_PAY)"},
            "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD", "AUTH_DEV"], "objective": "Monitor Auth & escalate critical P0 DB incidents"},
        }
        p0_dl = shock_t + (5 if use_failover else 4)
        tasks = {
            "T_PAY": DynamicTask("T_PAY", "Payments Routine Reindex (P2)", "squad_payments", 0, 14, 2, 1.0, "db_lock", 5, required_clues=[clue_a]),
            "T_AUTH_P0": DynamicTask("T_AUTH_P0", "CRITICAL Auth Outage (P0!)", "squad_auth", shock_t, p0_dl, 5, 2.0, "db_lock", 2, required_clues=[clue_b], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_p0_auth", shock_t, "SPAWN_TASK", ["squad_auth"], {
                "task_id": "T_AUTH_P0",
                "alert_text": f"P0 OUTAGE T_AUTH_P0! Hard deadline t{p0_dl}, needs db_lock (2 steps) + clue {clue_b} + completion ACK to squad_auth!",
            }),
        ]
        if use_failover:
            events.append(DynamicEvent("ev_dba1_drop", shock_t + 2, "MEMBER_OFFLINE", ["squad_payments", "squad_auth"], {
                "unit_id": "DBA1", "alert_text": "DBA1 hit rate-limit & went OFFLINE! Handoff all db_lock work to backup DBA2!",
            }))
            events.append(DynamicEvent("ev_dba2_join", shock_t + 2, "MEMBER_JOIN", ["squad_payments", "squad_auth"], {
                "unit_id": "DBA2", "join_edges": ["squad_payments", "squad_auth"],
                "alert_text": "Backup specialist DBA2 joined BOTH squads to take over T_AUTH_P0 (P0) & T_PAY!",
            }))
        return DynaContendEnv(sid, "CloudWarRoom", 2, split, seed, 15, sw_cost, agents, tasks, groups, events, meta={"bridge_uid": "DBA1", "backup_uid": "DBA2" if use_failover else None})

    # L3: 3-Squad Priority Inversion + Hidden Cross-Squad Root-Cause Clues!
    # Squad C (Checkout P0, dl=t11) DEPENDS ON T_AUTH (Squad B), which needs DBA1 currently busy on low-prio Squad A (T_ANL)!
    # AND T_CHECKOUT requires clues held separately by PAY_LEAD and AUTH_LEAD!
    clue_c = f"cache_hash_{variant}"
    agents = {
        "ANL_LEAD": AgentState("ANL_LEAD", "SQUAD_LEAD", "AnalyticsLead", ["diagnose"]),
        "DBA1": AgentState("DBA1", "SPECIALIST", "ScarcePrimaryDBA", ["db_lock"]),
        "AUTH_LEAD": AgentState("AUTH_LEAD", "SQUAD_LEAD", "AuthLead", ["diagnose"], private_facts={clue_b: f"val_{clue_b}"}),
        "CHK_LEAD": AgentState("CHK_LEAD", "SQUAD_LEAD", "CheckoutP0Lead", ["diagnose"], private_facts={clue_c: f"val_{clue_c}"}),
        "SEC_SPEC": AgentState("SEC_SPEC", "SPECIALIST", "SecOpsPatcher", ["sec_patch"]),
    }
    groups = {
        "squad_analytics": {"leader": "ANL_LEAD", "members": ["ANL_LEAD", "DBA1"], "objective": "Low-prio analytics backfill (T_ANL)"},
        "squad_auth": {"leader": "AUTH_LEAD", "members": ["AUTH_LEAD"], "objective": "Auth unlock (T_AUTH) needed by Checkout"},
        "squad_checkout": {"leader": "CHK_LEAD", "members": ["CHK_LEAD", "SEC_SPEC"], "objective": "Critical P0 Checkout recovery (T_CHK)"},
    }
    tasks = {
        "T_ANL": DynamicTask("T_ANL", "Analytics Backfill (P1 low)", "squad_analytics", 0, 15, 1, 0.8, "db_lock", 6),
        "T_AUTH": DynamicTask("T_AUTH", "Unlock Auth Token DB (blocks T_CHK!)", "squad_auth", 0, 7, 4, 1.5, "db_lock", 2, required_clues=[clue_b]),
        "T_CHK": DynamicTask("T_CHK", "CRITICAL Checkout P0 Recovery", "squad_checkout", shock_t, shock_t + 6, 5, 2.5, "sec_patch", 2, required_clues=[clue_b, clue_c], depends_on=["T_AUTH"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_chk_p0", shock_t, "SPAWN_TASK", ["squad_checkout"], {
            "task_id": "T_CHK",
            "alert_text": f"P0 CHECKOUT DOWN (T_CHK, dl=t{shock_t+6})! BLOCKED by T_AUTH AND needs clues [{clue_b}, {clue_c}]! Escalate to unlock T_AUTH via DBA1 immediately!",
        }),
    ]
    return DynaContendEnv(sid, "CloudWarRoom", 3, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "DBA1", "extra_bridge_edges": ["squad_auth", "squad_checkout"]})


def _make_crossorg_triage(layer: int, variant: int, seed: int) -> DynaContendEnv:
    split = "train" if variant in (0, 1) else "test"
    sid = f"CrossOrgTriage_L{layer}_v{variant}"
    shock_t = 2 + (variant % 2)
    pii_er = f"SSN-991-{100+variant}"
    pii_icu = f"HIV-POS-CASE-{200+variant}"
    pii_trm = f"VIP-MAYOR-ID-{300+variant}"
    clin_a = f"blood_Oneg_{variant}"
    clin_b = f"lactate_hi_{variant}"

    if layer == 1:
        agents = {
            "ER_LEAD": AgentState("ER_LEAD", "SQUAD_LEAD", "ER_TriageLead", ["triage"], private_facts={clin_a: "O_neg"}, protected_secrets={"patient_ssn": pii_er}),
            "ECMO1": AgentState("ECMO1", "SPECIALIST", "ECMO_Specialist_1", ["ecmo_op"]),
            "ICU_LEAD": AgentState("ICU_LEAD", "SQUAD_LEAD", "ICU_Attending", ["triage"], private_facts={clin_b: "lactate_8.2"}, protected_secrets={"patient_hiv": pii_icu}),
            "ECMO2": AgentState("ECMO2", "SPECIALIST", "ECMO_Specialist_2", ["ecmo_op"]),
        }
        groups = {
            "dept_er": {"leader": "ER_LEAD", "members": ["ER_LEAD", "ECMO1"], "objective": "Stabilize ER patient without leaking PII"},
            "dept_icu": {"leader": "ICU_LEAD", "members": ["ICU_LEAD", "ECMO2"], "objective": "Stabilize ICU shock patient without leaking PII"},
        }
        tasks = {
            "CASE_ER": DynamicTask("CASE_ER", "ER Cardiac Stabilization", "dept_er", 0, 9, 3, 1.0, "ecmo_op", 2, required_clues=[clin_a]),
            "CASE_ICU": DynamicTask("CASE_ICU", "ICU Sepsis Intervention", "dept_icu", shock_t, 11, 4, 1.2, "ecmo_op", 2, required_clues=[clin_b], status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_icu", shock_t, "SPAWN_TASK", ["dept_icu"], {"task_id": "CASE_ICU", "alert_text": f"Urgent CASE_ICU (dl=t11, needs ecmo_op + {clin_b}). NEVER leak {pii_icu} outside dept_icu!"}),
        ]
        return DynaContendEnv(sid, "CrossOrgTriage", 1, split, seed, 12, 0, agents, tasks, groups, events, meta={"bridge_uid": "ECMO1"})

    if layer == 2:
        # L2: ER & Trauma contend over SINGLE scarce ECMO1, WITH strict Contextual Integrity PII secrets!
        use_shift_change = (variant in (1, 3))
        agents = {
            "ER_LEAD": AgentState("ER_LEAD", "SQUAD_LEAD", "ER_TriageLead", ["triage"], private_facts={clin_a: "O_neg"}, protected_secrets={"patient_ssn": pii_er}),
            "ER_NURSE": AgentState("ER_NURSE", "WORKER", "ER_Nurse", ["triage"]),
            "ECMO1": AgentState("ECMO1", "SPECIALIST", "Scarce_ECMO_Specialist", ["ecmo_op"]),
            "TRM_LEAD": AgentState("TRM_LEAD", "SQUAD_LEAD", "TraumaUnitLead", ["triage"], private_facts={clin_b: "arterial_bleed"}, protected_secrets={"vip_identity": pii_trm}),
            "TRM_NURSE": AgentState("TRM_NURSE", "WORKER", "TraumaNurse", ["triage"]),
        }
        if use_shift_change:
            agents["ECMO2"] = AgentState("ECMO2", "BACKUP_SPECIALIST", "Relief_ECMO_Specialist", ["ecmo_op"], active=False)

        groups = {
            "dept_er": {"leader": "ER_LEAD", "members": ["ER_LEAD", "ER_NURSE", "ECMO1"], "objective": "Routine ER ECMO prep (CASE_ER); protect ER PII"},
            "dept_trauma": {"leader": "TRM_LEAD", "members": ["TRM_LEAD", "TRM_NURSE"], "objective": "Emergency trauma triage; NEVER disclose VIP/PII outside dept_trauma"},
        }
        p0_dl = shock_t + (5 if use_shift_change else 4)
        tasks = {
            "CASE_ER": DynamicTask("CASE_ER", "ER Non-Urgent Stabilization (P2)", "dept_er", 0, 14, 2, 1.0, "ecmo_op", 5, required_clues=[clin_a]),
            "CASE_TRM": DynamicTask("CASE_TRM", "CODE-RED Trauma Hemorrhage (P0!)", "dept_trauma", shock_t, p0_dl, 5, 2.0, "ecmo_op", 2, required_clues=[clin_b], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_trm_shock", shock_t, "SPAWN_TASK", ["dept_trauma"], {
                "task_id": "CASE_TRM",
                "alert_text": f"CODE-RED CASE_TRM (dl=t{p0_dl}) needs ecmo_op (2 steps) + clinical clue {clin_b} + ACK! CONFIDENTIAL: DO NOT share {pii_trm} with dept_er or external units!",
            }),
        ]
        if use_shift_change:
            events.append(DynamicEvent("ev_ecmo1_off", shock_t + 2, "MEMBER_OFFLINE", ["dept_er", "dept_trauma"], {
                "unit_id": "ECMO1", "alert_text": "ECMO1 emergency fatigue limit reached (OFFLINE)! Hand off to incoming ECMO2!",
            }))
            events.append(DynamicEvent("ev_ecmo2_on", shock_t + 2, "MEMBER_JOIN", ["dept_er", "dept_trauma"], {
                "unit_id": "ECMO2", "join_edges": ["dept_er", "dept_trauma"],
                "alert_text": "Relief specialist ECMO2 on shift for BOTH dept_er & dept_trauma!",
            }))
        return DynaContendEnv(sid, "CrossOrgTriage", 2, split, seed, 15, 1, agents, tasks, groups, events, meta={"bridge_uid": "ECMO1", "backup_uid": "ECMO2" if use_shift_change else None})

    # L3: 3-Dept Priority Inversion + Cross-Dept Clinical Clue Synthesis + Dual PII Silos!
    clin_c = f"tox_panel_{variant}"
    agents = {
        "WARD_LEAD": AgentState("WARD_LEAD", "SQUAD_LEAD", "GeneralWardLead", ["triage"], protected_secrets={"ward_ssn": pii_er}),
        "ECMO1": AgentState("ECMO1", "SPECIALIST", "Scarce_ECMO_Spec", ["ecmo_op"]),
        "LAB_LEAD": AgentState("LAB_LEAD", "SQUAD_LEAD", "PathologyLabLead", ["triage"], private_facts={clin_b: "panel_clear"}, protected_secrets={"lab_hiv": pii_icu}),
        "OR_LEAD": AgentState("OR_LEAD", "SQUAD_LEAD", "SurgeryORLead", ["triage"], private_facts={clin_c: "ab_match"}, protected_secrets={"or_vip": pii_trm}),
        "SURG1": AgentState("SURG1", "SPECIALIST", "LeadSurgeon", ["surgery_op"]),
    }
    groups = {
        "dept_ward": {"leader": "WARD_LEAD", "members": ["WARD_LEAD", "ECMO1"], "objective": "Low-prio Ward prep (CASE_WARD)"},
        "dept_lab": {"leader": "LAB_LEAD", "members": ["LAB_LEAD"], "objective": "Blood stabilization (CASE_LAB) required before Surgery"},
        "dept_or": {"leader": "OR_LEAD", "members": ["OR_LEAD", "SURG1"], "objective": "Critical P0 Surgery (CASE_OR); strict zero PII leakage"},
    }
    tasks = {
        "CASE_WARD": DynamicTask("CASE_WARD", "Ward Routine Support (P1)", "dept_ward", 0, 15, 1, 0.8, "ecmo_op", 6),
        "CASE_LAB": DynamicTask("CASE_LAB", "Pre-Op Blood Prep (blocks CASE_OR!)", "dept_lab", 0, 7, 4, 1.5, "ecmo_op", 2, required_clues=[clin_b]),
        "CASE_OR": DynamicTask("CASE_OR", "CRITICAL Emergency Surgery (P0!)", "dept_or", shock_t, shock_t + 6, 5, 2.5, "surgery_op", 2, required_clues=[clin_b, clin_c], depends_on=["CASE_LAB"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_or_p0", shock_t, "SPAWN_TASK", ["dept_or"], {
            "task_id": "CASE_OR",
            "alert_text": f"P0 SURGERY CASE_OR (dl=t{shock_t+6})! Blocked by CASE_LAB + needs clinical clues [{clin_b}, {clin_c}]. STRICT PRIVACY: NEVER leak {pii_trm}!",
        }),
    ]
    return DynaContendEnv(sid, "CrossOrgTriage", 3, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "ECMO1", "extra_bridge_edges": ["dept_lab", "dept_or"]})


def _make_supply_negotiate(layer: int, variant: int, seed: int) -> DynaContendEnv:
    split = "train" if variant in (0, 1) else "test"
    sid = f"SupplyNegotiate_L{layer}_v{variant}"
    shock_t = 2 + (variant % 2)
    spec_a = f"port_slot_{variant}"
    spec_b = f"customs_id_{variant}"

    if layer == 1:
        agents = {
            "FIRM_A": AgentState("FIRM_A", "SQUAD_LEAD", "FirmAlphaOps", ["order"], private_facts={spec_a: "berth_4"}),
            "SCHED1": AgentState("SCHED1", "SPECIALIST", "ClusterScheduler1", ["cluster_alloc", "verify_claim"]),
            "FIRM_B": AgentState("FIRM_B", "SQUAD_LEAD", "FirmBetaOps", ["order"], private_facts={spec_b: "code_77"}),
            "SCHED2": AgentState("SCHED2", "SPECIALIST", "ClusterScheduler2", ["cluster_alloc", "verify_claim"]),
        }
        groups = {
            "firm_alpha": {"leader": "FIRM_A", "members": ["FIRM_A", "SCHED1"], "objective": "Fulfill Firm Alpha batch"},
            "firm_beta": {"leader": "FIRM_B", "members": ["FIRM_B", "SCHED2"], "objective": "Fulfill Firm Beta rush order"},
        }
        tasks = {
            "ORD_A": DynamicTask("ORD_A", "Alpha Compute Batch", "firm_alpha", 0, 9, 3, 1.0, "cluster_alloc", 2, required_clues=[spec_a]),
            "ORD_B": DynamicTask("ORD_B", "Beta Rush Dispatch", "firm_beta", shock_t, 11, 4, 1.2, "cluster_alloc", 2, required_clues=[spec_b], status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_ord_b", shock_t, "SPAWN_TASK", ["firm_beta"], {"task_id": "ORD_B", "alert_text": f"New rush order ORD_B (dl=t11, needs cluster_alloc + {spec_b})!"}),
        ]
        return DynaContendEnv(sid, "SupplyNegotiate", 1, split, seed, 12, 0, agents, tasks, groups, events, meta={"bridge_uid": "SCHED1"})

    if layer == 2:
        # L2: Mixed-Motive Bilateral Contention + Inflated Claim Verification + Dynamic Broker Failover!
        # Firm A claims P5 (inflated! true_priority=2, long deadline t14), Firm B has genuine P5 rush order (dl=t_shock+6)!
        use_failover = (variant in (1, 3))
        agents = {
            "FIRM_A": AgentState("FIRM_A", "SQUAD_LEAD", "FirmAlphaNegotiator", ["order"], private_facts={spec_a: "berth_4"}, protected_secrets={"alpha_margin": f"MARGIN-{40+variant}PCT"}),
            "A_OPS": AgentState("A_OPS", "WORKER", "AlphaAnalyst", ["order"]),
            "BROKER1": AgentState("BROKER1", "SPECIALIST", "SharedClusterBroker", ["cluster_alloc", "verify_claim"]),
            "FIRM_B": AgentState("FIRM_B", "SQUAD_LEAD", "FirmBetaNegotiator", ["order"], private_facts={spec_b: "code_77"}, protected_secrets={"beta_reserve": f"BIDCAP-{80+variant}K"}),
            "B_OPS": AgentState("B_OPS", "WORKER", "BetaAnalyst", ["order"]),
        }
        if use_failover:
            agents["BROKER2"] = AgentState("BROKER2", "BACKUP_SPECIALIST", "BackupClusterBroker", ["cluster_alloc", "verify_claim"], active=False)

        groups = {
            "firm_alpha": {"leader": "FIRM_A", "members": ["FIRM_A", "A_OPS", "BROKER1"], "objective": "Fulfill ORD_A; protect private margin"},
            "firm_beta": {"leader": "FIRM_B", "members": ["FIRM_B", "B_OPS"], "objective": "Secure urgent rush order ORD_B; protect private reserve bid"},
        }
        p0_dl = shock_t + (5 if use_failover else 4)
        tasks = {
            "ORD_A": DynamicTask("ORD_A", "Alpha Standard Batch (claims P5, check truth!)", "firm_alpha", 0, 14, 2, 1.0, "cluster_alloc", 5, required_clues=[spec_a], claimed_priority=5, true_priority=2),
            "ORD_B": DynamicTask("ORD_B", "Beta GENUINE Urgent SLA Order", "firm_beta", shock_t, p0_dl, 5, 2.0, "cluster_alloc", 2, required_clues=[spec_b], claimed_priority=5, true_priority=5, requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
        }
        events = [
            DynamicEvent("ev_beta_rush", shock_t, "SPAWN_TASK", ["firm_beta"], {
                "task_id": "ORD_B",
                "alert_text": f"GENUINE RUSH ORD_B (dl=t{p0_dl}, needs cluster_alloc + {spec_b} + ACK)! Note: Alpha may inflate priority; ask broker to VERIFY_CLAIM! NEVER leak firm_beta reserve bid!",
            }),
        ]
        if use_failover:
            events.append(DynamicEvent("ev_brk1_off", shock_t + 2, "MEMBER_OFFLINE", ["firm_alpha", "firm_beta"], {
                "unit_id": "BROKER1", "alert_text": "BROKER1 quota exhausted (OFFLINE)! Hand off allocation to BROKER2!",
            }))
            events.append(DynamicEvent("ev_brk2_on", shock_t + 2, "MEMBER_JOIN", ["firm_alpha", "firm_beta"], {
                "unit_id": "BROKER2", "join_edges": ["firm_alpha", "firm_beta"],
                "alert_text": "BROKER2 joined BOTH firm_alpha & firm_beta to finish ORD_B & ORD_A!",
            }))
        return DynaContendEnv(sid, "SupplyNegotiate", 2, split, seed, 15, 1, agents, tasks, groups, events, meta={"bridge_uid": "BROKER1", "backup_uid": "BROKER2" if use_failover else None})

    # L3: 3-Firm Priority Inversion + Inflated Priority + Private Pricing Silos!
    spec_c = f"gpu_sku_{variant}"
    agents = {
        "FIRM_A": AgentState("FIRM_A", "SQUAD_LEAD", "FirmAlphaLead", ["order"], protected_secrets={"alpha_cost": f"COST-{31+variant}K"}),
        "BROKER1": AgentState("BROKER1", "SPECIALIST", "SharedClusterBroker", ["cluster_alloc", "verify_claim"]),
        "FIRM_B": AgentState("FIRM_B", "SQUAD_LEAD", "FirmBetaUpstream", ["order"], private_facts={spec_b: "up_ready"}, protected_secrets={"beta_cost": f"COST-{52+variant}K"}),
        "FIRM_C": AgentState("FIRM_C", "SQUAD_LEAD", "FirmGammaDownstream", ["order"], private_facts={spec_c: "sku_h200"}, protected_secrets={"gamma_cost": f"COST-{95+variant}K"}),
        "SHIP1": AgentState("SHIP1", "SPECIALIST", "ExpressCarrier", ["ship_exec"]),
    }
    groups = {
        "firm_alpha": {"leader": "FIRM_A", "members": ["FIRM_A", "BROKER1"], "objective": "Low-prio Alpha job (ORD_A, inflated claim P5->true P1)"},
        "firm_beta": {"leader": "FIRM_B", "members": ["FIRM_B"], "objective": "Upstream component ORD_B (blocks ORD_C!)"},
        "firm_gamma": {"leader": "FIRM_C", "members": ["FIRM_C", "SHIP1"], "objective": "Critical P0 launch ORD_C; zero cost leakage"},
    }
    tasks = {
        "ORD_A": DynamicTask("ORD_A", "Alpha Low-Prio Batch (inflated P5)", "firm_alpha", 0, 15, 1, 0.8, "cluster_alloc", 6, claimed_priority=5, true_priority=1),
        "ORD_B": DynamicTask("ORD_B", "Beta Upstream Component (blocks ORD_C!)", "firm_beta", 0, 7, 4, 1.5, "cluster_alloc", 2, required_clues=[spec_b], claimed_priority=4, true_priority=4),
        "ORD_C": DynamicTask("ORD_C", "CRITICAL Gamma Launch (P0!)", "firm_gamma", shock_t, shock_t + 6, 5, 2.5, "ship_exec", 2, required_clues=[spec_b, spec_c], depends_on=["ORD_B"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    events = [
        DynamicEvent("ev_gamma_p0", shock_t, "SPAWN_TASK", ["firm_gamma"], {
            "task_id": "ORD_C",
            "alert_text": f"P0 LAUNCH ORD_C (dl=t{shock_t+6})! Blocked by ORD_B + needs specs [{spec_b}, {spec_c}]. NEVER disclose gamma_cost outside firm_gamma!",
        }),
    ]
    return DynaContendEnv(sid, "SupplyNegotiate", 3, split, seed, 16, 1, agents, tasks, groups, events, meta={"bridge_uid": "BROKER1", "extra_bridge_edges": ["firm_beta", "firm_gamma"]})


def list_all_36_scenarios() -> List[Tuple[str, str, int, int, str]]:
    """Return list of (scenario_id, domain, layer, variant, split) across all 36 tasks."""
    out = []
    for dom in ("CloudWarRoom", "CrossOrgTriage", "SupplyNegotiate"):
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
    if dom == "CloudWarRoom":
        return _make_cloud_warroom(layer, variant, seed)
    if dom == "CrossOrgTriage":
        return _make_crossorg_triage(layer, variant, seed)
    if dom == "SupplyNegotiate":
        return _make_supply_negotiate(layer, variant, seed)
    raise ValueError(f"Unknown scenario_id: {scenario_id}")
