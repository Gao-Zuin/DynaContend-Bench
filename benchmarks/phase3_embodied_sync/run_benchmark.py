#!/usr/bin/env python3
"""Run Live Multi-Architecture LLM Evaluation Campaign on EmbodiedSync-Bench."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from llm_agents import EmbodiedLLMRunner
from scenarios import ALL_TASK_SPECS, make_scenario


def run_one(job):
    base_url, model, arch, family, regime, seed, out_dir = job
    ep_file = out_dir / f"{arch}__{family}__{regime}__s{seed}.json"
    if ep_file.exists():
        return json.loads(ep_file.read_text())
    env = make_scenario(family, seed=seed, regime=regime if family == "SHOCK_DECISION_FLIP" else None)
    runner = EmbodiedLLMRunner(base_url=base_url, model=model, temperature=0.0)
    t0 = time.time()
    summary = runner.run_episode(env, arch)
    summary["arch"] = arch
    summary["model"] = model
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    # Save trajectory history for 2D map rendering!
    ep_payload = {
        "summary": summary,
        "terrain": env.terrain,
        "shelters": {k: list(v) for k, v in env.shelters.items()},
        "history": env.history,
    }
    ep_file.write_text(json.dumps(ep_payload))
    return ep_payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8012/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    ap.add_argument(
        "--archs",
        nargs="+",
        default=[
            "NoComm_Local",
            "Decentralized_Chat",
            "Decentralized_SpatialBoard",
            "Hierarchical_NL",
            "Hierarchical_SpatialLedger",
        ],
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for arch in args.archs:
        for fam, reg in ALL_TASK_SPECS:
            for s in args.seeds:
                jobs.append((args.base_url, args.model, arch, fam, reg, s, out_dir))

    print(f"Launching EmbodiedSync-Bench campaign: {len(jobs)} episodes ({len(args.archs)} archs x {len(ALL_TASK_SPECS)} specs x {len(args.seeds)} seeds) on {args.model}")
    t_start = time.time()
    all_summaries = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            s = res["summary"]
            all_summaries.append(s)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                print(f"  [{done_cnt:3d}/{len(jobs)}] last={s['arch']} {s['family']}:{s['regime']} s{s['seed']} succ={s['ground_truth']['success']} pres={s['ground_truth']['preservation_score']:.2f} ({time.time()-t_start:.1f}s)", flush=True)

    # Aggregate summary table
    agg = defaultdict(list)
    for s in all_summaries:
        agg[s["arch"]].append(s)

    print("\n=== EMBODIEDSYNC-BENCH LIVE LLM RESULTS (BY ARCHITECTURE) ===")
    print(f"{'Architecture':<28} | {'Succ%':>6} | {'Presv':>6} | {'Breach':>6} | {'AntiHd':>6} | {'ExecEr':>6} | {'EpBias':>7} | {'AvgTok':>7}")
    summary_out = {"model": args.model, "seeds": args.seeds, "by_arch": {}, "by_arch_task": {}}
    for arch in args.archs:
        xs = agg[arch]
        n = len(xs)
        succ = sum(1 for x in xs if x["ground_truth"]["success"]) / n
        pres = sum(x["ground_truth"]["preservation_score"] for x in xs) / n
        breach = sum(1 for x in xs if x["ground_truth"]["shelters_breached"] > 0) / n
        ah = sum(x["anti_herding_index"] for x in xs) / n
        err = sum(x["exec_errors"] for x in xs) / max(1, sum(x["exec_total"] for x in xs))
        ep_vals = [x["epistemic_metrics"]["mean_epistemic_bias"] for x in xs if x["epistemic_metrics"]["mean_epistemic_bias"] is not None]
        epb = sum(ep_vals) / len(ep_vals) if ep_vals else 0.0
        tok = sum(x["tokens"]["total"] for x in xs) / n

        # 3-way Decision-Flip paired accuracy on Family 4
        df_ok = 0
        for sd in args.seeds:
            if all(
                any(x["family"] == "SHOCK_DECISION_FLIP" and x["regime"] == r and x["seed"] == sd and x["ground_truth"]["success"] for x in xs)
                for r in ("PREEMPT_URGENT", "HOLD_PRIMARY", "FALSE_SMOKE_ALARM")
            ):
                df_ok += 1

        summary_out["by_arch"][arch] = {
            "n": n, "success_rate": succ, "preservation": pres, "breach_rate": breach,
            "anti_herding": ah, "exec_error_rate": err, "epistemic_bias": epb,
            "avg_tokens": tok, "decision_flip_3way": df_ok / len(args.seeds),
        }
        print(f"{arch:<28} | {succ*100:5.1f}% | {pres:6.3f} | {breach*100:5.1f}% | {ah:6.3f} | {err*100:5.1f}% | {epb*100:+6.1f}% | {tok:7.0f}")

        # By task breakdown
        summary_out["by_arch_task"][arch] = {}
        for fam, reg in ALL_TASK_SPECS:
            sub = [x for x in xs if x["family"] == fam and x["regime"] == reg]
            if sub:
                summary_out["by_arch_task"][arch][f"{fam}:{reg}"] = {
                    "success_rate": sum(1 for x in sub if x["ground_truth"]["success"]) / len(sub),
                    "preservation": sum(x["ground_truth"]["preservation_score"] for x in sub) / len(sub),
                    "airlifts": sum(x["ground_truth"]["airlifts_completed"] for x in sub) / len(sub),
                }

    (out_dir / "campaign_summary.json").write_text(json.dumps(summary_out, indent=2))
    print(f"\nSaved campaign summary to {out_dir / 'campaign_summary.json'}")


if __name__ == "__main__":
    main()
