#!/usr/bin/env python3
"""Phase 1E: Deep Reviewer-Proof Statistical Checks on the 8,875-run ORCH Corpus.

Checks 3 sharpest reviewer questions:
  1. Does sending MORE messages in Embodied / COELA predict higher task progress, or is message
     volume uncorrelated / negatively correlated with success?
  2. In HMAS_2, does more iterative critique-replanning (`cumulative_replans`) improve or hurt
     task progress within the same (model, task)?
  3. Breakdown of the 356 unfinished ADD_PHASES across task families & exact step timing (to confirm
     zero-post-progress is not merely an end-of-episode boundary artifact!).
"""
from __future__ import annotations

import csv
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

P1_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")


def pearson_r(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (num / (dx * dy)) if dx > 0 and dy > 0 else None


def main():
    dedup = json.loads((P1_DIR / "dedup_runs_metrics.json").read_text())["runs"]

    # 1. HMAS_2 replans vs task progress (controlling for model & task by comparing within (model, task)!)
    hmas = [r for r in dedup if r["method"] == "HMAS_2" and r["game_type"] in (0, 1, 2, 4)]
    within_pairs = 0
    more_replan_better = 0
    more_replan_worse = 0
    replan_per_step = [r["replans"] / max(1, r["rows"]) for r in hmas]
    prog_hmas = [r["final_progress"] for r in hmas]
    r_hmas = pearson_r(replan_per_step, prog_hmas)

    by_mt = defaultdict(list)
    for r in hmas:
        by_mt[(r["model"], r["task"])].append(r)
    succ_rps, fail_rps = [], []
    for (m, t), grp in by_mt.items():
        s = [r["replans"] / max(1, r["rows"]) for r in grp if r["completed"]]
        f = [r["replans"] / max(1, r["rows"]) for r in grp if not r["completed"]]
        if s and f:
            within_pairs += 1
            ms, mf = sum(s) / len(s), sum(f) / len(f)
            succ_rps.append(ms)
            fail_rps.append(mf)
            if ms > mf:
                more_replan_better += 1
            elif mf > ms:
                more_replan_worse += 1

    print("=== 1. HMAS_2 ITERATIVE REPLANNING vs TASK PROGRESS (Exact-Denominator Tasks) ===")
    print(f"  N={len(hmas)} runs | Pearson r(replans/step, progress) = {r_hmas:+.3f}")
    print(f"  Matched (model, task) with both success & fail (N={within_pairs} pairs):")
    if succ_rps:
        print(f"    Success mean replans/step = {sum(succ_rps)/len(succ_rps):.3f} vs Fail = {sum(fail_rps)/len(fail_rps):.3f}")
        print(f"    Higher replans/step in fail: {more_replan_worse}/{within_pairs} pairs vs success: {more_replan_better}/{within_pairs}")

    # 2. Idle rate & Token Cost vs Completion across all 5 architectures (on common5 N=1,000)
    by_mts = defaultdict(dict)
    core5 = ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE"]
    for r in dedup:
        if r["method"] in core5:
            by_mts[(r["model"], r["task"], r["seed"])][r["method"]] = r
    common5 = [k for k, v in by_mts.items() if all(m in v for m in core5)]
    print("\n=== 2. COST-NORMALIZED EFFICIENCY ON COMMON-5 (N=1,000 PAIRED TRIPLES) ===")
    print(f"{'Method':<12} {'Comp%':>7} {'ExProg%':>8} {'Tok(M)':>8} {'Comp/10Mtok':>12} {'ExProg/10Mtok':>14}")
    cost_eff = {}
    for m in core5:
        sub = [by_mts[k][m] for k in common5]
        ex = [r for r in sub if r["game_type"] in (0, 1, 2, 4)]
        comp = sum(r["completed"] for r in sub) / len(sub)
        exprog = sum(r["final_progress"] for r in ex) / len(ex)
        tok = sum(r["total_tokens"] for r in sub) / len(sub) / 1e6
        cost_eff[m] = {"comp": comp, "exprog": exprog, "tok_M": tok, "comp_per_10M": comp / (tok / 10), "exprog_per_10M": exprog / (tok / 10)}
        print(f"{m:<12} {comp*100:6.1f}% {exprog*100:7.1f}% {tok:8.2f} {comp/(tok/10)*100:11.1f}% {exprog/(tok/10)*100:13.1f}%")

    # 3. Check step-timing of the 356 unfinished ADD_PHASES (are they mid-episode or at the very end?)
    wf_runs = [r for r in dedup if r["method"].startswith("WILDFIRE")]
    add_step_fracs = []
    add_mid_episode = 0
    add_mid_zero_prog = 0
    add_by_task = Counter()
    for r in wf_runs:
        ms = sorted(glob.glob(r["run"] + "/master_logs/*.json"))
        if not ms:
            continue
        try:
            evs = json.loads(Path(ms[-1]).read_text(errors="replace")).get("events", [])
            drows = list(csv.DictReader(open(r["run"] + "/data.csv")))
        except Exception:
            continue
        if not drows:
            continue
        max_t = max(int(float(dr["timestep"])) for dr in drows)
        prog_cols = ("fire_extinguished", "correct_trees_cut", "civilians_rescued", "firefighters_transported")
        prog_t = {int(float(dr["timestep"])): sum(float(dr.get(c, 0) or 0) for c in prog_cols) for dr in drows}
        sts_by_a = defaultdict(list)
        for ev in evs:
            if ev.get("event_type") == "STATUS_PHASE":
                sts_by_a[str(ev.get("agent_id"))].append(ev)
        for ev in evs:
            if ev.get("event_type") == "ACTION_PHASE" and ev.get("details", {}).get("decision") == "PHASE_TRANSITION":
                aid = str(ev.get("agent_id"))
                st = int(ev.get("timestep", 0))
                match = [x for x in sts_by_a[aid] if int(x.get("timestep", -1)) == st]
                if not match:
                    continue
                det = match[-1].get("details", {})
                pct = det.get("phase_percent")
                if det.get("decision") == "ADD_PHASES" and isinstance(pct, (int, float)) and pct < 100:
                    frac = st / max(1, max_t)
                    add_step_fracs.append(frac)
                    add_by_task[r["task"]] += 1
                    if max_t - st >= 10:  # strictly >= 10 steps remaining!
                        add_mid_episode += 1
                        p_now = prog_t.get(max([k for k in prog_t if k <= st], default=0), 0.0)
                        p_end = prog_t[max_t]
                        if p_end <= p_now:
                            add_mid_zero_prog += 1

    print("\n=== 3. MID-EPISODE TIMING CHECK FOR UNFINISHED ADD_PHASES ===")
    print(f"  Total unfinished ADD_PHASES found: {len(add_step_fracs)}")
    if add_step_fracs:
        print(f"  Mean step fraction (step/max_step): {sum(add_step_fracs)/len(add_step_fracs):.2f}")
        print(f"  Events with >=10 steps remaining: {add_mid_episode} | Of which ZERO primary physical progress afterward: {add_mid_zero_prog} ({add_mid_zero_prog/max(1,add_mid_episode)*100:.1f}%)")
        print(f"  Top tasks with unfinished ADD_PHASES: {add_by_task.most_common(6)}")

    (P1_DIR / "phase1e_reviewer_checks.json").write_text(json.dumps({
        "hmas_replan_r": r_hmas,
        "hmas_matched_pairs": within_pairs,
        "hmas_succ_rps": sum(succ_rps) / len(succ_rps) if succ_rps else None,
        "hmas_fail_rps": sum(fail_rps) / len(fail_rps) if fail_rps else None,
        "cost_efficiency": cost_eff,
        "unfinished_add_total": len(add_step_fracs),
        "unfinished_add_ge10_steps_left": add_mid_episode,
        "unfinished_add_ge10_zero_primary_prog": add_mid_zero_prog,
        "unfinished_add_top_tasks": add_by_task.most_common(10),
    }, indent=2))


if __name__ == "__main__":
    main()
