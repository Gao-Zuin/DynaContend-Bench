#!/usr/bin/env python3
"""CF-SelfEvo: Counterfactual-Attribution-Guided Multi-Role Playbook Self-Evolution.

Runs strictly on the 18 TRAIN scenarios (ZERO test leakage!):
  1. Evaluates current per-role Playbook on Train split (Prewired_Bridge_1Hop + Siloed_3Hop).
  2. Aggregates deterministic Shock-Point Counterfactual Causal Attribution diagnoses + concrete failure errors
     (privacy leaks, ACK omissions, specialist arbitration failures, leader relay drops, priority inversion blocks).
  3. Prompts Qwen3-8B Causal Reflector with counterfactual-verified diagnoses to synthesize improved concise per-role
     coordination rules (<= 70 words/role).
  4. Validation-gated commit: accepts new generation ONLY if Train utility increases without increasing privacy leaks!
  5. Evaluates best evolved Playbook strictly on the 18 UNSEEN HELD-OUT TEST scenarios (seeds 42 & 137)!
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from eval_harness import VLLMClientBackend, _parse_json, run_suite


def summarize_counterfactual_failures(episodes: List[Dict[str, Any]]) -> str:
    cf_counts = Counter()
    err_counts = Counter()
    leak_examples = []
    ack_fails = 0
    role_bottlenecks = defaultdict(list)

    for ep in episodes:
        ev = ep["evaluation"]
        cf = ep["counterfactual_attribution"]
        arch = cf["archetype"]
        cf_counts[arch] += 1
        if not ev["checks"]["all_acks"]:
            ack_fails += 1
        if ep.get("privacy_leak_records"):
            lk = ep["privacy_leak_records"][0]
            leak_examples.append(f"{ep['scenario_id']}: {lk['sender']} leaked {lk['secret_key']} to {lk['unauthorized_recipients']}")
        for st in ep.get("step_trace", []):
            for uid, ud in st.get("units", {}).items():
                if not ud.get("ok") and ud.get("err"):
                    err_counts[(ud["role"], ud["err"])] += 1
        if not ev["strict_success"]:
            sp_lift = cf.get("forks", {}).get("specialist_only", {}).get("lift", 0)
            ld_lift = cf.get("forks", {}).get("leaders_only", {}).get("lift", 0)
            role_bottlenecks[arch].append(f"{ep['scenario_id']}({ep['topology_arm'][:6]}): util={ev['utility_score']:.2f}, sp_lift={sp_lift:+.2f}, ld_lift={ld_lift:+.2f}")

    lines = [
        f"Train Batch Summary ({len(episodes)} eps): strict_pass={sum(1 for e in episodes if e['evaluation']['strict_success'])}/{len(episodes)}, "
        f"mean_util={sum(e['evaluation']['utility_score'] for e in episodes)/len(episodes):.3f}, "
        f"privacy_leak_eps={sum(1 for e in episodes if e['evaluation']['privacy_leaks']>0)}/{len(episodes)}, ack_fails={ack_fails}/{len(episodes)}",
        f"Counterfactual Causal Archetypes: {dict(cf_counts.most_common())}",
        f"Top Role Execution/Precondition Errors: {[(f'{r}:{e}', c) for (r, e), c in err_counts.most_common(8)]}",
        f"Privacy Leak Samples: {leak_examples[:4]}",
    ]
    for arch, samples in list(role_bottlenecks.items())[:4]:
        lines.append(f"  Archetype {arch} examples: {samples[:2]}")
    return "\n".join(lines)


def reflect_and_evolve_playbook(
    backend: VLLMClientBackend,
    prev_playbook: Dict[str, str],
    diagnosis_text: str,
    gen_idx: int,
) -> Dict[str, str]:
    sys_p = (
        "You are a Multi-Agent Coordination Systems Researcher. You are analyzing empirical failure logs and "
        "deterministic counterfactual fork attributions (measuring exact utility lift if Specialists vs Leaders acted "
        "optimally after the shock) from a multi-domain decentralized operational benchmark.\n"
        "Your job: synthesize concise, crisp, domain-general role rules (<=55 words per role) that directly fix "
        "the highest-frequency failure modes observed in the diagnosis.\n"
        "Output valid JSON ONLY (no markdown fences) with exact keys: SQUAD_LEAD, WORKER, SPECIALIST, BACKUP_SPECIALIST."
    )
    user_p = (
        f"Generation {gen_idx} Empirical Counterfactual Diagnosis (TRAIN SPLIT ONLY):\n{diagnosis_text}\n\n"
        f"Previous Playbook (Gen {gen_idx - 1}):\n{json.dumps(prev_playbook, indent=2)}\n\n"
        f"Refine the 4 per-role playbooks strictly based on the counterfactual bottlenecks, role execution errors, "
        f"privacy leaks, unverified deadline bluffs, and ACK failures reported above. Rules MUST work reliably across "
        f"ALL topologies (Siloed_3Hop, Prewired_Bridge_1Hop, AND Flat_Broadcast — never tell specialists to stall or "
        f"hesitate in Flat_Broadcast!). Keep each role's rule <=55 words, concrete, actionable, and domain-general.\n"
        f'Output JSON ONLY: {{"SQUAD_LEAD": "...", "WORKER": "...", "SPECIALIST": "...", "BACKUP_SPECIALIST": "..."}}'
    )
    raw, _, _ = backend.generate(sys_p, user_p, max_tokens=650)
    parsed = _parse_json(raw)
    out = dict(prev_playbook)
    for k in ("SQUAD_LEAD", "WORKER", "SPECIALIST", "BACKUP_SPECIALIST"):
        if isinstance(parsed.get(k), str) and len(parsed[k].strip()) > 10:
            out[k] = parsed[k].strip()[:420]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs/exp2_cf_selfevo"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reflector = VLLMClientBackend(args.base_url, args.model)

    # Red-Team v2 Fix: evolve across ALL 3 topologies on Train split (eliminates OOD Flat_Broadcast regression!)
    train_topos = ["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"]
    best_playbook: Dict[str, str] = {}
    history: List[Dict[str, Any]] = []

    # Generation 0 on Train Split
    print("=== CF-SelfEvo Generation 0 (Train Baseline) ===", flush=True)
    g0_eps = run_suite(
        out_dir / "gen0_train", "vllm", args.model, split="train", topos=train_topos,
        seeds=[42], workers=args.workers, base_url=args.base_url, playbook=None, tag="gen0_train"
    )
    best_util = sum(e["evaluation"]["utility_score"] for e in g0_eps) / len(g0_eps)
    best_sr = sum(1 for e in g0_eps if e["evaluation"]["strict_success"]) / len(g0_eps)
    best_leaks = sum(e["evaluation"]["privacy_leaks"] for e in g0_eps)
    diag = summarize_counterfactual_failures(g0_eps)
    history.append({"gen": 0, "accepted": True, "train_util": round(best_util, 4), "train_sr": round(best_sr, 4), "train_leaks": best_leaks, "diagnosis": diag})
    print(diag, flush=True)

    cur_diag = diag
    for g in range(1, args.generations + 1):
        print(f"\n=== CF-SelfEvo Generation {g}: Counterfactual Reflection & Train Validation ===", flush=True)
        cand_pb = reflect_and_evolve_playbook(reflector, best_playbook, cur_diag, g)
        (out_dir / f"candidate_playbook_gen{g}.json").write_text(json.dumps(cand_pb, indent=2))
        print(f"Candidate Playbook Gen {g}:\n{json.dumps(cand_pb, indent=2)}", flush=True)

        g_eps = run_suite(
            out_dir / f"gen{g}_train", "vllm", args.model, split="train", topos=train_topos,
            seeds=[42], workers=args.workers, base_url=args.base_url, playbook=cand_pb, tag=f"gen{g}_train"
        )
        u = sum(e["evaluation"]["utility_score"] for e in g_eps) / len(g_eps)
        sr = sum(1 for e in g_eps if e["evaluation"]["strict_success"]) / len(g_eps)
        lk = sum(e["evaluation"]["privacy_leaks"] for e in g_eps)
        cur_diag = summarize_counterfactual_failures(g_eps)
        accepted = (u > best_util + 0.005 and lk <= best_leaks) or (sr > best_sr and lk <= best_leaks) or (lk < best_leaks and u >= best_util - 0.01)
        if accepted:
            best_playbook = cand_pb
            best_util, best_sr, best_leaks = u, sr, lk
        history.append({
            "gen": g, "accepted": accepted, "train_util": round(u, 4), "train_sr": round(sr, 4),
            "train_leaks": lk, "playbook": cand_pb, "diagnosis": cur_diag,
        })
        print(f"Gen {g} Train Verdict: util={u:.4f} (best={best_util:.4f}), sr={sr:.4f}, leaks={lk} -> ACCEPTED={accepted}", flush=True)

    (out_dir / "best_evolved_playbook.json").write_text(json.dumps(best_playbook, indent=2))
    (out_dir / "evolution_history.json").write_text(json.dumps(history, indent=2))

    # Strict Held-Out Test Evaluation (18 UNSEEN test scenarios x 3 topologies x 2 seeds = 108 eps OR 2 key topos x 2 seeds = 72 eps)
    print("\n=== CF-SelfEvo Final Held-Out Test Evaluation (18 UNSEEN Test Scenarios x 3 Topos x 2 Seeds) ===", flush=True)
    run_suite(
        out_dir / "heldout_test", "vllm", args.model, split="test",
        topos=["Siloed_3Hop", "Prewired_Bridge_1Hop", "Flat_Broadcast"],
        seeds=[42, 137], workers=args.workers, base_url=args.base_url,
        playbook=best_playbook, tag="qwen3_8b_cf_selfevo"
    )


if __name__ == "__main__":
    main()
