#!/usr/bin/env python3
"""Phase 1A: Full 8,875-run cross-model x cross-architecture quantitative audit of ORCH corpus.

Cleans duplicates and 1-row crashes transparently, computes exact objective progress & AUC
from data.csv, separates static vs dynamic disruption tasks, and evaluates cost-normalized
efficiency across 8 LLM families and 10 MAS architecture variants.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/gzy/selfevolve/CREW/ORCH/crew-algorithms")
from crew_algorithms.wildfire_alg.config.build_config import create_level_presets

INDEX_PATH = Path("/data1/gzy/ORCH/inspection_20261026/runs_index.csv")
INVALID_CFG_PATH = Path("/data1/gzy/ORCH/result/team_structure_id_tables/invalid_horizontal_vertical_manager_configs.csv")
OUT_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")

CORE_METHODS = [
    "Embodied",
    "COELA",
    "CAMON",
    "HMAS_2",
    "WILDFIRE",
    "WILDFIRE_default_teamconfig",
    "WILDFIRE_llm_generated_teamconfig",
    "WILDFIRE_llm_generated_teamconfig_no_critic",
    "WILDFIRE_llm_generated_only_horizontal",
    "WILDFIRE_llm_generated_only_vertical",
]

DYNAMIC_TASKS = {
    "Scout_Fire_Drone_Lost",
    "Transport_Helicopter_Down",
    "Rescue_Civilians_Surprise",
    "Suppress_Fire_Extinguish_Second_Fire",
    "Suppress_Fire_Contain_Water_Source",
    "Suppress_Fire_Extinguish_Rapid_Growth",
}

PAIRED_STATIC_DYNAMIC = {
    "Scout": (["Scout_Fire_small", "Scout_Fire_large"], ["Scout_Fire_Drone_Lost"]),
    "Transport": (["Transport_Firefighters_small", "Transport_Firefighters_large"], ["Transport_Helicopter_Down"]),
    "Rescue": (["Rescue_Civilians_Search_and_Rescue", "Rescue_Civilians_Search_Rescue_Transport"], ["Rescue_Civilians_Surprise"]),
    "Fire_Extinguish": (["Suppress_Fire_Extinguish", "Suppress_Fire_Locate_and_Suppress"], ["Suppress_Fire_Extinguish_Second_Fire", "Suppress_Fire_Extinguish_Rapid_Growth"]),
    "Fire_Contain": (["Suppress_Fire_Contain"], ["Suppress_Fire_Contain_Water_Source"]),
}


def load_invalid_configs():
    invalid = set()
    if INVALID_CFG_PATH.exists():
        with INVALID_CFG_PATH.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") == "invalid":
                    invalid.add((row["model"], row["task"], f"WILDFIRE_llm_generated_{row['variant']}"))
    return invalid


def task_target_info(presets):
    info = {}
    for name, p in presets.items():
        gt = p["game_type"]
        max_steps = p["max_steps"]
        n_agents = sum(p.get(f"starting_{k}_agents", 0) for k in ("firefighter", "bulldozer", "drone", "helicopter"))
        target = None
        col = None
        if gt == 0:
            col = "correct_trees_cut"
            target = p["tree_count"] * p["trees_per_line"] * 3
        elif gt == 1:
            col = "fire_scouted"
            target = 2
        elif gt == 2:
            col = "firefighters_transported"
            target = p["starting_firefighter_agents"]
        elif gt == 4:
            col = "civilians_rescued"
            extra = sum(5 if e["action"] == "spawn_civilians_5" else 1
                        for e in p.get("scheduled_events", [])
                        if e["action"] in ("spawn_civilian", "spawn_civilians_5"))
            target = p.get("civilian_count", 0) * p.get("civilian_clusters", 0) + extra
        info[name] = {
            "game_type": gt,
            "max_steps": max_steps,
            "n_agents": n_agents,
            "progress_col": col,
            "target": target,
            "is_dynamic": name in DYNAMIC_TASKS,
        }
    return info


def evaluate_run_csv(args):
    row, tinfo = args
    run_path = Path(row["run"])
    dcsv = run_path / "data.csv"
    if not dcsv.exists():
        return None
    try:
        with dcsv.open(newline="") as f:
            data = list(csv.DictReader(f))
    except Exception:
        return None
    if not data:
        return None

    gt = tinfo["game_type"]
    max_steps = tinfo["max_steps"]
    col = tinfo["progress_col"]
    target = tinfo["target"]
    n_rows = len(data)
    last = data[-1]

    def flt(r, k):
        try:
            return float(r.get(k, 0) or 0)
        except Exception:
            return 0.0

    # Compute step-by-step progress curve for exact-denominator tasks (gt 0,1,2,4)
    # and early-termination / suppression proxy for fire tasks (gt 3,5).
    final_progress = None
    auc = None
    completed = None
    if col and target and target > 0:
        # For CutTrees, initial correct_trees_cut can be > 0; check raw & normalized
        vals = [min(1.0, flt(r, col) / target) for r in data]
        # Pad remaining steps if terminated early upon success
        final_progress = max(vals) if gt == 1 else vals[-1]
        completed = final_progress >= 1.0 - 1e-9
        padded = list(vals)
        if len(padded) < max_steps:
            padded.extend([1.0 if completed else vals[-1]] * (max_steps - len(padded)))
        auc = sum(padded[:max_steps]) / max_steps
    else:
        # Fire suppression (gt 3 or 5): check if ended strictly before max_steps after fire burned
        # Note: data.csv logs row at start of each timestep t=0..max_steps-1.
        # Early completion happens when check_game_done returns True before max_steps.
        trees_burned = flt(last, "trees_fire")
        fire_ext = flt(last, "fire_extinguished")
        # Distinguish genuine early completion from 1-row crash or API abort:
        # Genuine completion in fire tasks has n_rows < max_steps AND trees_burned > 0 AND n_rows >= 3
        # (We also check if fire_extinguished > 0 or trees_agents > 0 or last timestep > 2)
        completed = bool(n_rows < max_steps and n_rows >= 3 and trees_burned > 0)
        # Also compute a continuous fire-control score: 1.0 if completed early, else 0.0
        final_progress = 1.0 if completed else 0.0
        # For AUC on fire tasks: step of completion if completed, else 0
        if completed:
            auc = (max_steps - n_rows) / max_steps
        else:
            auc = 0.0

    in_tok = flt(last, "cumulative_input_tokens")
    out_tok = flt(last, "cumulative_output_tokens")
    tot_tok = in_tok + out_tok
    api_calls = flt(last, "cumulative_api_calls")
    idle = flt(last, "cumulative_idle_steps")
    replans = flt(last, "cumulative_replans")
    n_agents = max(1, tinfo["n_agents"])
    idle_rate = idle / max(1, n_rows * n_agents)

    return {
        "model": row["model"],
        "method": row["method"],
        "task": row["task"],
        "seed": row["seed"],
        "timestamp": row["timestamp"],
        "run": row["run"],
        "game_type": gt,
        "is_dynamic": tinfo["is_dynamic"],
        "max_steps": max_steps,
        "rows": n_rows,
        "final_progress": final_progress,
        "completed": completed,
        "auc": auc,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "api_calls": api_calls,
        "idle_steps": idle,
        "idle_rate": idle_rate,
        "replans": replans,
        "trees_fire": flt(last, "trees_fire"),
        "fire_extinguished": flt(last, "fire_extinguished"),
        "civilians_rescued": flt(last, "civilians_rescued"),
        "civilians_destroyed": flt(last, "civilians_destroyed"),
        "agents_destroyed": flt(last, "agents_destroyed"),
        "exploration": flt(last, "exploration"),
    }


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    presets = create_level_presets()
    tinfo = task_target_info(presets)
    invalid_cfgs = load_invalid_configs()

    with INDEX_PATH.open(newline="") as f:
        raw_rows = list(csv.DictReader(f))

    # Separate noop, _old, crashed (rows <= 1), and deduplicate valid runs
    stats_hygiene = Counter()
    stats_hygiene["total_indexed"] = len(raw_rows)
    grouped = defaultdict(list)
    noop_rows = []

    for r in raw_rows:
        m = r["model"]
        meth = r["method"]
        task = r["task"]
        rows_cnt = int(r["rows"] or 0)
        if m == "noop":
            noop_rows.append(r)
            stats_hygiene["noop_runs"] += 1
            continue
        if r.get("old_variant") == "True" or meth.endswith("_old"):
            stats_hygiene["old_variant_excluded"] += 1
            continue
        if meth not in CORE_METHODS:
            stats_hygiene["other_method_excluded"] += 1
            continue
        if task not in tinfo:
            stats_hygiene["unknown_task_excluded"] += 1
            continue
        if rows_cnt <= 1:
            stats_hygiene["crashed_1row_excluded"] += 1
            continue
        if (m, task, meth) in invalid_cfgs:
            stats_hygiene["invalid_hv_config_excluded"] += 1
            continue
        grouped[(m, meth, task, r["seed"])].append(r)

    dedup_rows = []
    for key, cands in sorted(grouped.items()):
        # Keep the run with the most rows (or latest timestamp on tie)
        # Note: if a run succeeded early vs timed out later, wait—check whether shorter run completed!
        # Better: pick latest timestamp among runs with rows > 1 (official re-runs fixed earlier crashes)
        best = max(cands, key=lambda x: (int(x["rows"] or 0) >= 3, x["timestamp"]))
        dedup_rows.append(best)
    stats_hygiene["deduplicated_valid_runs"] = len(dedup_rows)
    stats_hygiene["duplicate_runs_collapsed"] = sum(len(v) - 1 for v in grouped.values())

    print(f"Evaluating {len(dedup_rows)} deduplicated runs across 8 models x {len(CORE_METHODS)} methods...")
    work = [(r, tinfo[r["task"]]) for r in dedup_rows]
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        results = [res for res in ex.map(evaluate_run_csv, work, chunksize=64) if res is not None]

    # Save per-run table
    with (OUT_DIR / "dedup_runs_metrics.json").open("w") as f:
        json.dump({"hygiene": dict(stats_hygiene), "runs": results}, f)

    # Aggregate 1: By Method (all tasks, exact-denominator tasks, fire tasks, static vs dynamic)
    by_method = {}
    for meth in CORE_METHODS:
        sub = [r for r in results if r["method"] == meth]
        exact = [r for r in sub if r["game_type"] in (0, 1, 2, 4)]
        fire = [r for r in sub if r["game_type"] in (3, 5)]
        static = [r for r in sub if not r["is_dynamic"]]
        dyn = [r for r in sub if r["is_dynamic"]]
        exact_static = [r for r in exact if not r["is_dynamic"]]
        exact_dyn = [r for r in exact if r["is_dynamic"]]
        tot_tok_m = [r["total_tokens"] / 1e6 for r in sub if r["total_tokens"] > 0]
        by_method[meth] = {
            "n_runs": len(sub),
            "all_completion_rate": mean([float(r["completed"]) for r in sub]),
            "all_progress": mean([r["final_progress"] for r in sub]),
            "exact_progress": mean([r["final_progress"] for r in exact]),
            "exact_completion_rate": mean([float(r["completed"]) for r in exact]),
            "exact_auc": mean([r["auc"] for r in exact]),
            "fire_early_clear_rate": mean([float(r["completed"]) for r in fire]),
            "fire_extinguished_mean": mean([r["fire_extinguished"] for r in fire]),
            "static_completion": mean([float(r["completed"]) for r in static]),
            "dynamic_completion": mean([float(r["completed"]) for r in dyn]),
            "exact_static_progress": mean([r["final_progress"] for r in exact_static]),
            "exact_dynamic_progress": mean([r["final_progress"] for r in exact_dyn]),
            "mean_tokens_M": mean(tot_tok_m),
            "mean_api_calls": mean([r["api_calls"] for r in sub]),
            "mean_idle_rate": mean([r["idle_rate"] for r in sub]),
            "mean_replans": mean([r["replans"] for r in sub]),
            "progress_per_1M_tokens": (
                mean([r["final_progress"] for r in sub]) / mean(tot_tok_m)
                if mean(tot_tok_m) and mean(tot_tok_m) > 0 else None
            ),
        }

    # Aggregate 2: Model x Core 5 Architectures (Embodied, COELA, CAMON, HMAS_2, WILDFIRE, WILDFIRE_llm_generated_teamconfig)
    models = sorted({r["model"] for r in results})
    core6 = ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE", "WILDFIRE_llm_generated_teamconfig"]
    model_x_method = {}
    for m in models:
        model_x_method[m] = {}
        for meth in core6:
            sub = [r for r in results if r["model"] == m and r["method"] == meth]
            exact = [r for r in sub if r["game_type"] in (0, 1, 2, 4)]
            dyn = [r for r in sub if r["is_dynamic"]]
            stat = [r for r in sub if not r["is_dynamic"]]
            toks = mean([r["total_tokens"] / 1e6 for r in sub if r["total_tokens"] > 0])
            model_x_method[m][meth] = {
                "n": len(sub),
                "completion": mean([float(r["completed"]) for r in sub]),
                "exact_progress": mean([r["final_progress"] for r in exact]),
                "static_comp": mean([float(r["completed"]) for r in stat]),
                "dynamic_comp": mean([float(r["completed"]) for r in dyn]),
                "tokens_M": toks,
                "idle_rate": mean([r["idle_rate"] for r in sub]),
            }

    # Aggregate 3: Paired Static vs Dynamic by Task Family across core6
    paired_disruption = {}
    for fam, (stat_tasks, dyn_tasks) in PAIRED_STATIC_DYNAMIC.items():
        paired_disruption[fam] = {}
        for meth in core6:
            s_runs = [r for r in results if r["method"] == meth and r["task"] in stat_tasks]
            d_runs = [r for r in results if r["method"] == meth and r["task"] in dyn_tasks]
            s_prog = mean([r["final_progress"] for r in s_runs])
            d_prog = mean([r["final_progress"] for r in d_runs])
            paired_disruption[fam][meth] = {
                "static_n": len(s_runs),
                "dynamic_n": len(d_runs),
                "static_progress": s_prog,
                "dynamic_progress": d_prog,
                "disruption_delta": (d_prog - s_prog) if (s_prog is not None and d_prog is not None) else None,
            }

    # Aggregate 4: Paired exact (model, task, seed) head-to-head: WILDFIRE vs Embodied vs HMAS_2 vs COELA vs CAMON
    # Ensures apples-to-apples comparison on identical (model, task, seed) triples!
    by_mts = defaultdict(dict)
    for r in results:
        if r["method"] in core6:
            by_mts[(r["model"], r["task"], r["seed"])][r["method"]] = r

    common5 = [k for k, v in by_mts.items() if all(m in v for m in ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE"])]
    paired_core5 = {}
    for meth in ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE"]:
        sub = [by_mts[k][meth] for k in common5]
        stat = [r for r in sub if not r["is_dynamic"]]
        dyn = [r for r in sub if r["is_dynamic"]]
        exact = [r for r in sub if r["game_type"] in (0, 1, 2, 4)]
        toks = mean([r["total_tokens"] / 1e6 for r in sub if r["total_tokens"] > 0])
        paired_core5[meth] = {
            "n_common_triples": len(sub),
            "completion": mean([float(r["completed"]) for r in sub]),
            "exact_progress": mean([r["final_progress"] for r in exact]),
            "static_comp": mean([float(r["completed"]) for r in stat]),
            "dynamic_comp": mean([float(r["completed"]) for r in dyn]),
            "tokens_M": toks,
            "api_calls": mean([r["api_calls"] for r in sub]),
            "idle_rate": mean([r["idle_rate"] for r in sub]),
        }

    # Check HMAS_2 replans correlation with success
    hmas_runs = [r for r in results if r["method"] == "HMAS_2"]
    hmas_succ = [r for r in hmas_runs if r["completed"]]
    hmas_fail = [r for r in hmas_runs if not r["completed"]]

    summary = {
        "hygiene": dict(stats_hygiene),
        "by_method": by_method,
        "paired_common5_triples_count": len(common5),
        "paired_core5": paired_core5,
        "model_x_method": model_x_method,
        "paired_disruption": paired_disruption,
        "hmas_replan_diagnostic": {
            "success_mean_replans": mean([r["replans"] for r in hmas_succ]),
            "fail_mean_replans": mean([r["replans"] for r in hmas_fail]),
            "success_n": len(hmas_succ),
            "fail_n": len(hmas_fail),
        },
    }
    with (OUT_DIR / "overview_8875_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    # Print crisp console summary
    print("\n=== HYGIENE ===")
    for k, v in stats_hygiene.items():
        print(f"  {k}: {v}")
    print(f"\n=== PAIRED HEAD-TO-HEAD ON IDENTICAL (model, task, seed) TRIPLES (N={len(common5)}) ===")
    print(f"{'Method':<14} {'Comp':>7} {'ExProg':>7} {'Static':>7} {'Dynam':>7} {'Tok(M)':>7} {'APIs':>7} {'Idle%':>7}")
    for meth, d in paired_core5.items():
        print(f"{meth:<14} {d['completion']*100:6.1f}% {d['exact_progress']*100:6.1f}% {d['static_comp']*100:6.1f}% {d['dynamic_comp']*100:6.1f}% {d['tokens_M']:7.2f} {d['api_calls']:7.0f} {d['idle_rate']*100:6.1f}%")

    print("\n=== ALL 10 METHODS SUMMARY ===")
    print(f"{'Method':<44} {'N':>5} {'Comp':>7} {'ExProg':>7} {'StatC':>7} {'DynC':>7} {'Tok(M)':>7}")
    for meth, d in by_method.items():
        print(f"{meth:<44} {d['n_runs']:5d} {d['all_completion_rate']*100:6.1f}% {d['exact_progress']*100:6.1f}% {d['static_completion']*100:6.1f}% {d['dynamic_completion']*100:6.1f}% {(d['mean_tokens_M'] or 0):7.2f}")

    print("\n=== MODEL x METHOD COMPLETION RATE (%) ===")
    hdr = f"{'Model':<10}" + "".join(f"{m[:10]:>11}" for m in core6)
    print(hdr)
    for m in models:
        line = f"{m:<10}"
        for meth in core6:
            c = model_x_method[m][meth]["completion"]
            line += f"{(c*100 if c is not None else -1):10.1f}%"
        print(line)

    print("\n=== PAIRED STATIC -> DYNAMIC DISRUPTION DELTA (progress) ===")
    for fam, d in paired_disruption.items():
        print(f"  [{fam}]")
        for meth in core6:
            x = d[meth]
            if x["static_progress"] is not None and x["dynamic_progress"] is not None:
                print(f"    {meth:<36}: static={x['static_progress']*100:5.1f}% -> dyn={x['dynamic_progress']*100:5.1f}% (delta={x['disruption_delta']*100:+6.1f}pp)")


if __name__ == "__main__":
    main()
