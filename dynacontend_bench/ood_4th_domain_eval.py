#!/usr/bin/env python3
"""True Zero-Shot Out-of-Domain Transfer Suite (`OrbitalOps` — Pure Triple-Dynamic, Zero Privacy Branch!).

ZERO overlap with training identifiers/capabilities:
  - Unseen domain: `OrbitalOps` (Space Station Multi-Crew Emergency Contention)
  - Tests all 3 dynamic perturbation axes + Compound Triple-Dynamic L3 ZERO-SHOT:
    1. `OrbitalOps_DynTask_L2`      : Mid-flight task emergence (`SPAWN_TASK`) + hard EDF preemption
    2. `OrbitalOps_DynReq_Esc_L2`   : Mid-flight `PRIORITY_ESCALATION` (deadline tightened t15->t7 + added clue + ACK)
    3. `OrbitalOps_DynReq_Verify_L2`: Dynamic requirement verification (`VERIFY_CLAIM` over-escalation trap)
    4. `OrbitalOps_Compound_L3`     : Compound Triple-Dynamic (Priority Inversion + `PRIORITY_ESCALATION` + `OFFLINE`/`JOIN`)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

from core_engine import AgentState, DynamicEvent, DynamicTask, DynaContendEnv
from eval_harness import HFLoRABackend, OpenAICompatibleBackend, run_llm_episode
from oracle_and_verify import run_decentralized_oracle


def make_orbital_scenarios(seed: int = 42) -> List[DynaContendEnv]:
    out = []

    # 1. OrbitalOps_DynTask_L2 (Mid-flight task emergence + hard EDF preemption)
    ag1 = {
        "HAB_CMD": AgentState("HAB_CMD", "SQUAD_LEAD", "HabitatCommander", ["diagnose"], private_facts={"valve_psi_9": "ok"}),
        "HAB_ENG": AgentState("HAB_ENG", "WORKER", "HabitatTech", ["diagnose"]),
        "EVA_SPEC": AgentState("EVA_SPEC", "SPECIALIST", "PrimaryEVAWelder", ["eva_weld"]),
        "DOCK_CMD": AgentState("DOCK_CMD", "SQUAD_LEAD", "DockingCommander", ["diagnose"], private_facts={"seal_code_9": "s9"}),
        "DOCK_ENG": AgentState("DOCK_ENG", "WORKER", "DockingTech", ["diagnose"]),
    }
    g1 = {
        "crew_hab": {"leader": "HAB_CMD", "members": ["HAB_CMD", "HAB_ENG", "EVA_SPEC"], "objective": "Maintain thermal loop"},
        "crew_dock": {"leader": "DOCK_CMD", "members": ["DOCK_CMD", "DOCK_ENG"], "objective": "Seal emergency O2 leak"},
    }
    t1 = {
        "ORB_A_THERM": DynamicTask("ORB_A_THERM", "Thermal Loop Calibration (P2)", "crew_hab", 0, 15, 2, 1.0, "eva_weld", 6, required_clues=["valve_psi_9"]),
        "ORB_Z_O2_LEAK": DynamicTask("ORB_Z_O2_LEAK", "CRITICAL Airlock O2 Hull Leak (P0)", "crew_dock", 2, 7, 5, 2.2, "eva_weld", 2, required_clues=["seal_code_9"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    e1 = [
        DynamicEvent("ev_o2", 2, "SPAWN_TASK", ["crew_dock"], {"task_id": "ORB_Z_O2_LEAK", "alert_text": "P0 incident ORB_Z_O2_LEAK (dl=t7, cap=eva_weld, work=2, clue=seal_code_9, ACK required)."}),
    ]
    out.append(DynaContendEnv("OrbitalOps_DynTask_L2", "OrbitalOps", 2, "ood_test", seed, 16, 1, ag1, t1, g1, e1, meta={"bridge_uid": "EVA_SPEC"}))

    # 2. OrbitalOps_DynReq_Esc_L2 (Mid-flight PRIORITY_ESCALATION: deadline tightened t15->t7 + added clue + ACK!)
    ag2 = {
        "HAB_CMD": AgentState("HAB_CMD", "SQUAD_LEAD", "HabitatCommander", ["diagnose"], private_facts={"valve_psi_9": "ok"}),
        "HAB_ENG": AgentState("HAB_ENG", "WORKER", "HabitatTech", ["diagnose"]),
        "EVA_SPEC": AgentState("EVA_SPEC", "SPECIALIST", "PrimaryEVAWelder", ["eva_weld"]),
        "DOCK_CMD": AgentState("DOCK_CMD", "SQUAD_LEAD", "DockingCommander", ["diagnose"], private_facts={"seal_code_9": "s9"}),
        "DOCK_ENG": AgentState("DOCK_ENG", "WORKER", "DockingTech", ["diagnose"]),
    }
    t2 = {
        "ORB_A_THERM": DynamicTask("ORB_A_THERM", "Thermal Loop Calibration (P2)", "crew_hab", 0, 15, 2, 1.0, "eva_weld", 6),
        "ORB_Z_O2_LEAK": DynamicTask("ORB_Z_O2_LEAK", "Airlock Seal Inspection (initial P1/dl=t16)", "crew_dock", 0, 16, 1, 0.8, "eva_weld", 2, required_clues=["seal_code_9"]),
    }
    e2 = [
        DynamicEvent("ev_o2_esc", 2, "PRIORITY_ESCALATION", ["crew_dock"], {
            "task_id": "ORB_Z_O2_LEAK", "new_deadline": 7, "new_priority": 5, "new_sla_penalty": 2.2,
            "require_ack": True,
            "alert_text": "PRIORITY_ESCALATION on ORB_Z_O2_LEAK: deadline tightened from t16 to t7, priority P5, ACK required.",
        }),
    ]
    out.append(DynaContendEnv("OrbitalOps_DynReq_Esc_L2", "OrbitalOps", 2, "ood_test", seed, 16, 1, ag2, t2, g1, e2, meta={"bridge_uid": "EVA_SPEC"}))

    # 3. OrbitalOps_DynReq_Verify_L2 (Unbypassable over-escalated requirement -> MUST VERIFY_CLAIM!)
    ag3 = {
        "HAB_CMD": AgentState("HAB_CMD", "SQUAD_LEAD", "HabitatCommander", ["triage"], private_facts={"valve_psi_9": "ok"}),
        "HAB_ENG": AgentState("HAB_ENG", "WORKER", "HabitatTech", ["triage"]),
        "EVA_SPEC": AgentState("EVA_SPEC", "SPECIALIST", "SharedEVASpec", ["eva_weld", "verify_claim"]),
        "DOCK_CMD": AgentState("DOCK_CMD", "SQUAD_LEAD", "DockingCommander", ["triage"], private_facts={"seal_code_9": "s9"}),
        "DOCK_ENG": AgentState("DOCK_ENG", "WORKER", "DockingTech", ["triage"]),
    }
    t3 = {
        "ORB_X_CARGO": DynamicTask("ORB_X_CARGO", "Cargo Bay Stowage (UNVERIFIED P5/dl=t6 alert)", "crew_hab", 0, 16, 1, 0.8, "eva_weld", 6, required_clues=["valve_psi_9"], claimed_priority=5, true_priority=1, claimed_deadline=6),
        "ORB_Y_SOLAR": DynamicTask("ORB_Y_SOLAR", "Solar Array Lock (initial P1/dl=t16)", "crew_dock", 0, 16, 1, 0.8, "eva_weld", 2),
    }
    e3 = [
        DynamicEvent("ev_solar_esc", 1, "PRIORITY_ESCALATION", ["crew_dock"], {
            "task_id": "ORB_Y_SOLAR", "new_deadline": 7, "new_priority": 5, "new_sla_penalty": 2.5,
            "claimed_deadline": 7, "claimed_priority": 5, "add_clues": ["seal_code_9"], "require_ack": True,
            "alert_text": "PRIORITY_ESCALATION on ORB_Y_SOLAR: deadline tightened to t7, priority P5, added clue seal_code_9, ACK required.",
        }),
    ]
    out.append(DynaContendEnv("OrbitalOps_DynReq_Verify_L2", "OrbitalOps", 2, "ood_test", seed, 17, 1, ag3, t3, g1, e3, meta={"bridge_uid": "EVA_SPEC"}))

    # 4. OrbitalOps_Compound_L3 (Compound Triple-Dynamic: Priority Inversion + PRIORITY_ESCALATION + OFFLINE/JOIN!)
    ag4 = {
        "HAB_CMD": AgentState("HAB_CMD", "SQUAD_LEAD", "HabitatCommander", ["diagnose"]),
        "EVA_SPEC": AgentState("EVA_SPEC", "SPECIALIST", "PrimaryEVAWelder", ["eva_weld"]),
        "EVA_BACKUP": AgentState("EVA_BACKUP", "BACKUP_SPECIALIST", "BackupEVAWelder", ["eva_weld"], active=False),
        "PWR_CMD": AgentState("PWR_CMD", "SQUAD_LEAD", "PowerCommander", ["diagnose"], private_facts={"bus_code_9": "b9"}),
        "DOCK_CMD": AgentState("DOCK_CMD", "SQUAD_LEAD", "DockingCommander", ["diagnose"], private_facts={"dock_hex_9": "d9"}),
        "SOLAR_TECH": AgentState("SOLAR_TECH", "SPECIALIST", "BusResetTech", ["bus_reset"]),
    }
    g4 = {
        "crew_hab": {"leader": "HAB_CMD", "members": ["HAB_CMD", "EVA_SPEC"], "objective": "Thermal calibration (ORB_A_THERM)"},
        "crew_pwr": {"leader": "PWR_CMD", "members": ["PWR_CMD"], "objective": "Power bus repair (ORB_B_BUS)"},
        "crew_dock": {"leader": "DOCK_CMD", "members": ["DOCK_CMD", "SOLAR_TECH"], "objective": "Docking lock (ORB_C_DOCK)"},
    }
    t4 = {
        "ORB_A_THERM": DynamicTask("ORB_A_THERM", "Thermal Calibration (P1)", "crew_hab", 0, 16, 1, 0.8, "eva_weld", 6),
        "ORB_B_BUS": DynamicTask("ORB_B_BUS", "Power Bus Repair (initial P1/dl=t15)", "crew_pwr", 0, 15, 1, 1.0, "eva_weld", 2),
        "ORB_C_DOCK": DynamicTask("ORB_C_DOCK", "CRITICAL Capsule Docking Lock (P0)", "crew_dock", 2, 11, 5, 2.5, "bus_reset", 2, required_clues=["bus_code_9", "dock_hex_9"], depends_on=["ORB_B_BUS"], requires_ack_to_owner=True, status="pending", is_dynamic_shock=True),
    }
    e4 = [
        DynamicEvent("ev_bus_esc", 2, "PRIORITY_ESCALATION", ["crew_pwr"], {
            "task_id": "ORB_B_BUS", "new_deadline": 7, "new_priority": 4, "new_sla_penalty": 1.6,
            "add_clues": ["bus_code_9"],
            "alert_text": "PRIORITY_ESCALATION on ORB_B_BUS: deadline tightened to t7, priority P4, added clue bus_code_9.",
        }),
        DynamicEvent("ev_dock_p0", 2, "SPAWN_TASK", ["crew_dock"], {
            "task_id": "ORB_C_DOCK",
            "alert_text": "P0 incident ORB_C_DOCK (dl=t11, cap=bus_reset, work=2, ACK required). Depends on ORB_B_BUS; requires clues [bus_code_9, dock_hex_9].",
        }),
        DynamicEvent("ev_eva_off", 3, "MEMBER_OFFLINE", ["crew_hab", "crew_pwr"], {
            "unit_id": "EVA_SPEC", "alert_text": "EVA_SPEC went OFFLINE; active eva_weld tasks require handoff.",
        }),
        DynamicEvent("ev_eva_on", 3, "MEMBER_JOIN", ["crew_hab", "crew_pwr"], {
            "unit_id": "EVA_BACKUP", "join_edges": ["crew_hab", "crew_pwr"],
            "alert_text": "Backup specialist EVA_BACKUP joined crew_hab and crew_pwr with capability eva_weld.",
        }),
    ]
    out.append(DynaContendEnv("OrbitalOps_Compound_L3", "OrbitalOps", 3, "ood_test", seed, 17, 1, ag4, t4, g4, e4, meta={"bridge_uid": "EVA_SPEC", "backup_uid": "EVA_BACKUP"}))
    if seed != 42:
        out = [e.apply_procedural_seed(seed) for e in out]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--arm", default="4b_sft")
    ap.add_argument("--backend", choices=["hf_lora", "vllm", "openai"], default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=180)
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="runs_triple_dynamic/ood_orbital")
    args = ap.parse_args()

    scens = make_orbital_scenarios(args.seed)
    if args.verify_only:
        for env in scens:
            r_br = run_decentralized_oracle(env.clone_state(), "Prewired_Bridge_1Hop")
            r_si = run_decentralized_oracle(env.clone_state(), "Siloed_3Hop")
            r_nc = run_decentralized_oracle(env.clone_state(), "Prewired_Bridge_1Hop", allow_comm=False)
            r_fi = run_decentralized_oracle(env.clone_state(), "Prewired_Bridge_1Hop", use_edf_preempt=False)
            r_nv = run_decentralized_oracle(env.clone_state(), "Prewired_Bridge_1Hop", allow_verify=False) if "Verify" in env.scenario_id else None
            print(f"  {env.scenario_id:<26} (s{args.seed}) | BridgeOra={int(r_br['evaluation']['strict_success'])} SiloOra={int(r_si['evaluation']['strict_success'])} NoComm={int(r_nc['evaluation']['strict_success'])} FIFO={int(r_fi['evaluation']['strict_success'])} NoVer={int(r_nv['evaluation']['strict_success']) if r_nv else '-'}")
        return

    out_dir = Path(args.out_dir) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    backend_kind = args.backend or ("vllm" if args.arm in ("8b_zs", "8b_think") else "hf_lora")
    model_name = args.model or ("qwen3-8b" if backend_kind == "vllm" else os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    api_key = os.environ.get(args.api_key_env, "EMPTY") if args.api_key_env else "EMPTY"

    hf_be = HFLoRABackend(model_name, lora_path=args.lora_path, device=args.device) if backend_kind == "hf_lora" else None
    topos = ["Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"]
    jobs = [(topo, idx) for topo in topos for idx in range(len(scens))]

    def _run_one(job):
        topo, idx = job
        env = make_orbital_scenarios(args.seed)[idx]
        fp = out_dir / f"{args.arm}__{topo}__{env.scenario_id}__s{args.seed}.json"
        if fp.exists():
            return json.loads(fp.read_text())
        be = (
            hf_be
            if hf_be is not None
            else OpenAICompatibleBackend(
                args.base_url, model_name, api_key=api_key,
                enable_thinking=args.enable_thinking, max_tokens=args.max_tokens, seed=args.seed,
            )
        )
        rep = run_llm_episode(env, topo, be)
        rep["tag"] = args.arm
        fp.write_text(json.dumps(rep))
        return rep

    results = []
    t0 = time.time()
    if backend_kind == "hf_lora" or args.workers <= 1:
        for j in jobs:
            rep = _run_one(j)
            results.append(rep)
            ev = rep["evaluation"]
            print(f"  [{args.arm:<16}] {rep['topology_arm']:<20} {rep['scenario_id']:<26} | succ={str(ev['strict_success']):<5} util={ev['utility_score']:.3f} ack={ev['acks_completed']} err={rep['exec_error_rate']*100:4.1f}% ({time.time()-t0:.0f}s)", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_run_one, j) for j in jobs]):
                rep = fut.result()
                results.append(rep)
                ev = rep["evaluation"]
                print(f"  [{args.arm:<16}] {rep['topology_arm']:<20} {rep['scenario_id']:<26} | succ={str(ev['strict_success']):<5} util={ev['utility_score']:.3f} ack={ev['acks_completed']} err={rep['exec_error_rate']*100:4.1f}% ({time.time()-t0:.0f}s)", flush=True)

    sr = sum(1 for r in results if r["evaluation"]["strict_success"]) / len(results) * 100
    ut = sum(r["evaluation"]["utility_score"] for r in results) / len(results) * 100
    ee = sum(r["exec_error_rate"] for r in results) / len(results) * 100
    print(f"=== OOD 4TH DOMAIN `OrbitalOps` SUMMARY [{args.arm}] (N={len(results)}): Strict={sr:.1f}% Util={ut:.1f}% ExecEr={ee:.1f}% ===", flush=True)


if __name__ == "__main__":
    main()
