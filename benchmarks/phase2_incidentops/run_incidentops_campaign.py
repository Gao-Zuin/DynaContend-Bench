#!/usr/bin/env python3
"""Run paired 5-Arm x 3-Regime x Multi-Seed causal campaign on IncidentOps-Bench.

Supports concurrent episode execution against a local vLLM OpenAI-compatible server
(e.g., Qwen3-8B or Qwen3-4B on GPU 3), saves every raw trajectory and computes full
statistical summaries (paired bootstrap 95% CIs, coarse-vs-grounded ranking divergence,
causal communication permutation lift, epistemic overconfidence, handoff fidelity).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import generate_scenario
from agents import run_episode

ARMS = [
    "Flat_Chat",
    "Hierarchical_NL",
    "Hierarchical_Grounded",
    "Direct_Grounded",
    "Single_Agent_Oracle",
    "Single_Agent_Grounded",
]
REGIMES = ["URGENT_PREEMPT", "FINISH_FIRST", "FALSE_ALARM"]


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def paired_bootstrap_ci(diffs, n_boot=2000, seed=42):
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    p_le_0 = sum(1 for m in means if m <= 0) / n_boot
    p_ge_0 = sum(1 for m in means if m >= 0) / n_boot
    return {"mean_diff": sum(diffs) / n, "ci95_lo": lo, "ci95_hi": hi, "two_sided_p": min(1.0, 2 * min(p_le_0, p_ge_0))}


def summarize(records):
    by_arm = {}
    for arm in ARMS:
        sub = [r for r in records if r["arm"] == arm]
        if not sub:
            continue
        comm_eval = sum(r["comm_perm"]["eval"] for r in sub)
        comm_real = sum(r["comm_perm"]["real"] for r in sub)
        comm_null = sum(r["comm_perm"]["null_mean"] for r in sub)
        hf_disc = sum(r["handoff"]["root_causes_discovered_by_cfg"] for r in sub)
        hf_pres = sum(r["handoff"]["root_causes_accurately_applied_by_ops"] for r in sub)
        ep_steps = sum(r["epistemic"]["claim_steps"] for r in sub)
        ep_fc = sum(r["epistemic"]["false_complete_steps"] for r in sub)
        ep_fres = sum(r["epistemic"]["false_resolved_claims"] for r in sub)
        by_arm[arm] = {
            "n": len(sub),
            "both_resolved_rate": mean([float(r["outcome"]["both_resolved"]) for r in sub]),
            "both_met_sla_rate": mean([float(r["outcome"]["both_met_sla"]) for r in sub]),
            "inc1_resolved_rate": mean([float(r["outcome"]["inc1_resolved"]) for r in sub]),
            "inc1_sla_rate": mean([float(r["outcome"]["inc1_met_sla"]) for r in sub]),
            "inc2_resolved_rate": mean([float(r["outcome"]["inc2_resolved"]) for r in sub]),
            "inc2_sla_rate": mean([float(r["outcome"]["inc2_met_sla"]) for r in sub]),
            "inc1_abandoned_rate": mean([float(r["outcome"]["inc1_abandoned_after_interrupt"]) for r in sub]),
            "regression_rate": mean([float(r["outcome"]["regressions"] > 0) for r in sub]),
            "premature_restarts_mean": mean([r["outcome"]["premature_restarts"] for r in sub]),
            "coarse_score": mean([r["outcome"]["coarse_score"] for r in sub]),
            "grounded_sla_score": mean([r["outcome"]["grounded_sla_score"] for r in sub]),
            "mean_epistemic_bias": mean([r["epistemic"]["mean_epistemic_bias"] for r in sub]),
            "mean_epistemic_mae": mean([r["epistemic"]["mean_epistemic_mae"] for r in sub]),
            "false_complete_step_rate": (ep_fc / ep_steps) if ep_steps else None,
            "false_resolved_claims_per_run": ep_fres / len(sub),
            "handoff_fidelity": (hf_pres / hf_disc) if hf_disc else None,
            "comm_eval": comm_eval,
            "comm_real_rate": (comm_real / comm_eval) if comm_eval else None,
            "comm_null_rate": (comm_null / comm_eval) if comm_eval else None,
            "comm_causal_lift": ((comm_real - comm_null) / comm_eval) if comm_eval else None,
            "mean_tokens": mean([r["total_tokens"] for r in sub]),
            "mean_api_calls": mean([r["api_calls"] for r in sub]),
            "parse_failures": sum(r["parse_failures"] for r in sub),
            "by_regime": {
                reg: {
                    "n": len([r for r in sub if r["regime"] == reg]),
                    "both_resolved": mean([float(r["outcome"]["both_resolved"]) for r in sub if r["regime"] == reg]),
                    "both_met_sla": mean([float(r["outcome"]["both_met_sla"]) for r in sub if r["regime"] == reg]),
                    "inc1_abandoned": mean([float(r["outcome"]["inc1_abandoned_after_interrupt"]) for r in sub if r["regime"] == reg]),
                    "regression_rate": mean([float(r["outcome"]["regressions"] > 0) for r in sub if r["regime"] == reg]),
                    "grounded_sla_score": mean([r["outcome"]["grounded_sla_score"] for r in sub if r["regime"] == reg]),
                }
                for reg in REGIMES
            },
        }

    # Paired bootstrap comparisons on exact (seed, regime) pairs
    by_sr = defaultdict(dict)
    for r in records:
        by_sr[(r["seed"], r["regime"])][r["arm"]] = r
    comparisons = {}
    pairs = [
        ("Direct_Grounded", "Flat_Chat"),
        ("Direct_Grounded", "Hierarchical_NL"),
        ("Hierarchical_Grounded", "Hierarchical_NL"),
        ("Direct_Grounded", "Hierarchical_Grounded"),
        ("Flat_Chat", "Hierarchical_NL"),
        ("Single_Agent_Oracle", "Direct_Grounded"),
    ]
    for a, b in pairs:
        keys = [k for k, v in sorted(by_sr.items()) if a in v and b in v]
        if not keys:
            continue
        comparisons[f"{a}_vs_{b}"] = {
            "n_pairs": len(keys),
            "both_met_sla": paired_bootstrap_ci([float(by_sr[k][a]["outcome"]["both_met_sla"]) - float(by_sr[k][b]["outcome"]["both_met_sla"]) for k in keys]),
            "both_resolved": paired_bootstrap_ci([float(by_sr[k][a]["outcome"]["both_resolved"]) - float(by_sr[k][b]["outcome"]["both_resolved"]) for k in keys]),
            "grounded_sla_score": paired_bootstrap_ci([by_sr[k][a]["outcome"]["grounded_sla_score"] - by_sr[k][b]["outcome"]["grounded_sla_score"] for k in keys]),
            "inc1_abandoned": paired_bootstrap_ci([float(by_sr[k][a]["outcome"]["inc1_abandoned_after_interrupt"]) - float(by_sr[k][b]["outcome"]["inc1_abandoned_after_interrupt"]) for k in keys]),
        }
    return {"by_arm": by_arm, "paired_comparisons": comparisons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8008/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="101,102,103,104,105,106,107,108,109,110")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]

    jobs = [(seed, reg, arm) for seed in seeds for reg in regimes for arm in arms]
    print(f"Launching {len(jobs)} episodes ({len(seeds)} seeds x {len(regimes)} regimes x {len(arms)} arms) on {args.model} @ {args.base_url} with {args.workers} workers...", flush=True)

    t0 = time.monotonic()
    records = []
    done = 0

    def _run(job):
        seed, reg, arm = job
        scen = generate_scenario(seed, reg)
        return run_episode(scen, arm=arm, base_url=args.base_url, model=args.model)

    traj_path = out_dir / "trajectories.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as ex, traj_path.open("w") as tf:
        futs = {ex.submit(_run, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            records.append(res)
            tf.write(json.dumps(res) + "\n")
            tf.flush()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] elapsed={time.monotonic()-t0:.1f}s | last={res['arm']}/{res['regime']}/s{res['seed']} both_sla={res['outcome']['both_met_sla']} both_res={res['outcome']['both_resolved']} tok={res['total_tokens']}", flush=True)

    summary = summarize(records)
    summary["meta"] = {
        "model": args.model,
        "seeds": seeds,
        "regimes": regimes,
        "arms": arms,
        "total_episodes": len(records),
        "wall_clock_sec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== INCIDENTOPS-BENCH 5-ARM CAUSAL SUMMARY ===")
    print(f"{'Arm':<23} {'N':>3} {'BothSLA':>8} {'BothRes':>8} {'Aband1':>7} {'Regr%':>6} {'EpBias':>8} {'FRes/r':>7} {'HFid%':>7} {'CommLift':>9} {'Tok(k)':>7}")
    for arm in arms:
        d = summary["by_arm"].get(arm)
        if not d:
            continue
        eb = f"{d['mean_epistemic_bias']*100:+7.1f}%" if d["mean_epistemic_bias"] is not None else "     N/A"
        hf = f"{d['handoff_fidelity']*100:6.1f}%" if d["handoff_fidelity"] is not None else "    N/A"
        cl = f"{d['comm_causal_lift']*100:+8.2f}pp" if d["comm_causal_lift"] is not None else "      N/A"
        print(
            f"{arm:<23} {d['n']:3d} {d['both_met_sla_rate']*100:7.1f}% {d['both_resolved_rate']*100:7.1f}% "
            f"{d['inc1_abandoned_rate']*100:6.1f}% {d['regression_rate']*100:5.1f}% {eb} "
            f"{d['false_resolved_claims_per_run']:7.2f} {hf} {cl} {d['mean_tokens']/1000:7.1f}"
        )
    print("\n=== PAIRED BOOTSTRAP COMPARISONS (both_met_sla) ===")
    for k, v in summary["paired_comparisons"].items():
        b = v["both_met_sla"]
        print(f"  {k:<44} (N={v['n_pairs']}): diff={b['mean_diff']*100:+6.1f}pp, 95%CI=[{b['ci95_lo']*100:+6.1f}, {b['ci95_hi']*100:+6.1f}], p={b['two_sided_p']:.4f}")


if __name__ == "__main__":
    main()
