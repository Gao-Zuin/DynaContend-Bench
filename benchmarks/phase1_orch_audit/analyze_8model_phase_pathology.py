#!/usr/bin/env python3
"""Phase 1B: Full 8-model audit of ALL hierarchical ORCH master_log*.json files.

Measures across all 8 LLM families (gpt, deepseek, qwen, llama, gemma, glm, ernie, nemotron):
1. Premature NEXT_PHASE & unfinished ADD_PHASES (queue-drop bug + exact resume rate)
2. Out-of-domain hallucinated phases (sci-fi / military / non-wildfire phases)
3. Epistemic Progress Calibration Gap: manager self-reported mission_percent vs actual
   physical progress in data.csv on exact-denominator tasks
4. Physical consequences of unfinished ADD_PHASES (progress before vs after, final outcome)
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/gzy/selfevolve/CREW/ORCH/crew-algorithms")
from crew_algorithms.wildfire_alg.config.build_config import create_level_presets

INDEX_PATH = Path("/data1/gzy/ORCH/inspection_20261026/runs_index.csv")
OUT_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")

OUT_OF_DOMAIN = re.compile(
    r"\b(infiltrator|hacker|mainframe|electronic lock|motion sensor|"
    r"suppressive fire|security responder|exfil|extraction point|"
    r"flanks and eliminates|escort the asset|dropship|hostile territory|"
    r"cyber|firewall|decrypt|data chip|courier|enemy patrol|stealth|sniper|hostage|bomb)\b",
    re.I,
)

PROGRESS_COLS = (
    "fire_extinguished",
    "correct_trees_cut",
    "civilians_rescued",
    "firefighters_transported",
    "civilians_scouted",
    "fire_scouted",
    "water_scouted",
)


def task_targets(presets):
    out = {}
    for name, p in presets.items():
        gt = p["game_type"]
        col, target = None, None
        if gt == 0:
            col, target = "correct_trees_cut", p["tree_count"] * p["trees_per_line"] * 3
        elif gt == 1:
            col, target = "fire_scouted", 2
        elif gt == 2:
            col, target = "firefighters_transported", p["starting_firefighter_agents"]
        elif gt == 4:
            extra = sum(5 if e["action"] == "spawn_civilians_5" else 1
                        for e in p.get("scheduled_events", [])
                        if e["action"] in ("spawn_civilian", "spawn_civilians_5"))
            col, target = "civilians_rescued", p.get("civilian_count", 0) * p.get("civilian_clusters", 0) + extra
        out[name] = {"game_type": gt, "max_steps": p["max_steps"], "col": col, "target": target}
    return out


def audit_one_run(args):
    row, tinfo = args
    run_path = Path(row["run"])
    masters = sorted(glob.glob(str(run_path / "master_logs" / "*.json")))
    if not masters:
        return {"model": row["model"], "method": row["method"], "task": row["task"],
                "seed": row["seed"], "has_master": False}
    try:
        events = json.loads(Path(masters[-1]).read_text(errors="replace")).get("events", [])
    except Exception:
        return {"model": row["model"], "method": row["method"], "task": row["task"],
                "seed": row["seed"], "has_master": False}

    # Load data.csv
    progress_by_step = {}
    dcsv = run_path / "data.csv"
    last_row = None
    n_rows = 0
    if dcsv.exists():
        try:
            with dcsv.open(newline="") as f:
                rows = list(csv.DictReader(f))
            n_rows = len(rows)
            if rows:
                last_row = rows[-1]
            for r in rows:
                try:
                    st = int(float(r["timestep"]))
                except Exception:
                    continue
                progress_by_step[st] = {k: float(r.get(k, 0) or 0) for k in PROGRESS_COLS}
        except Exception:
            pass

    def prog_at(step):
        prior = [s for s in progress_by_step if s <= step]
        return progress_by_step[max(prior)] if prior else {k: 0.0 for k in PROGRESS_COLS}

    statuses_by_agent = defaultdict(list)
    add_events = {}
    all_status_mission_pct = []
    for ev in events:
        et = ev.get("event_type")
        if et == "STATUS_PHASE":
            statuses_by_agent[str(ev.get("agent_id"))].append(ev)
            mp = ev.get("details", {}).get("mission_percent")
            if isinstance(mp, (int, float)):
                all_status_mission_pct.append((int(ev.get("timestep", 0)), float(mp)))
        elif et == "ACTION_PHASE" and ev.get("details", {}).get("decision") == "ADD_PHASES":
            add_events[(str(ev.get("agent_id")), int(ev.get("timestep", 0)))] = ev

    for sts in statuses_by_agent.values():
        sts.sort(key=lambda x: (int(x.get("timestep", 0)), x.get("timestamp", "")))

    counts = Counter()
    ood_examples = []
    add_drop_details = []

    for ev in events:
        if ev.get("event_type") != "ACTION_PHASE" or ev.get("details", {}).get("decision") != "PHASE_TRANSITION":
            continue
        counts["phase_transitions"] += 1
        agent = str(ev.get("agent_id"))
        step = int(ev.get("timestep", 0))
        to_phase = ev.get("phase") or ""
        if OUT_OF_DOMAIN.search(to_phase):
            counts["ood_activated_phase"] += 1
            if len(ood_examples) < 3:
                ood_examples.append({"step": step, "phase": to_phase})

        sts = statuses_by_agent[agent]
        matching = [(i, item) for i, item in enumerate(sts) if int(item.get("timestep", -1)) == step]
        if not matching:
            counts["status_missing"] += 1
            continue
        idx, st_ev = matching[-1]
        det = st_ev.get("details", {})
        dec = det.get("decision")
        pct = det.get("phase_percent")
        from_phase = st_ev.get("phase")

        if dec == "NEXT_PHASE":
            counts["next_phase"] += 1
            if isinstance(pct, (int, float)) and pct < 100:
                counts["premature_next_phase"] += 1
                if pct == 0:
                    counts["zero_pct_next_phase"] += 1
        elif dec == "ADD_PHASES":
            counts["add_phases"] += 1
            add_ev = add_events.get((agent, step))
            new_phases = list(add_ev.get("details", {}).get("new_phases_added", [])) if add_ev else []
            counts["new_phases_generated"] += len(new_phases)
            ood_new = [p for p in new_phases if OUT_OF_DOMAIN.search(p or "")]
            counts["ood_generated_phases"] += len(ood_new)
            if ood_new:
                counts["add_events_with_ood"] += 1
                if len(ood_examples) < 3:
                    ood_examples.append({"step": step, "phase": ood_new[0]})
            entered_new = to_phase in new_phases
            if entered_new:
                counts["add_entered_new"] += 1
            else:
                counts["add_missed_new"] += 1

            if isinstance(pct, (int, float)) and pct < 100:
                counts["unfinished_add_phases"] += 1
                resumed = any(int(x.get("timestep", -1)) > step and x.get("phase") == from_phase for x in sts)
                if resumed:
                    counts["unfinished_add_resumed_exact"] += 1
                else:
                    counts["unfinished_add_never_resumed"] += 1
                # Physical delta after this ADD_PHASES step vs end of run
                p_at = prog_at(step)
                p_end = prog_at(max(progress_by_step) if progress_by_step else step)
                post_deltas = {k: p_end[k] - p_at[k] for k in PROGRESS_COLS}
                any_post_progress = any(v > 0 for v in post_deltas.values())
                if any_post_progress:
                    counts["unfinished_add_had_post_progress"] += 1
                else:
                    counts["unfinished_add_zero_post_progress"] += 1
                add_drop_details.append({
                    "step": step,
                    "from_phase": from_phase,
                    "to_phase": to_phase,
                    "reported_pct": pct,
                    "entered_new": entered_new,
                    "resumed": resumed,
                    "any_post_progress": any_post_progress,
                })

    # Epistemic calibration on exact-denominator tasks (gt 0, 1, 2, 4)
    col = tinfo["col"]
    target = tinfo["target"]
    calib_errors = []
    false_complete_steps = 0
    total_calib_steps = 0
    final_actual_prog = None
    final_reported_pct = None
    completed = False

    if last_row is not None:
        if col and target and target > 0:
            vals = [min(1.0, progress_by_step[s][col] / target) for s in sorted(progress_by_step)]
            final_actual_prog = (max(vals) if tinfo["game_type"] == 1 else vals[-1]) if vals else 0.0
            completed = final_actual_prog >= 1.0 - 1e-9
            # Compare per-step reported mission_percent vs actual physical progress at that step
            # Take max reported mission_percent across managers at each step (top-level manager reflects mission)
            by_step_mp = defaultdict(list)
            for st, mp in all_status_mission_pct:
                by_step_mp[st].append(mp)
            for st, mps in sorted(by_step_mp.items()):
                rep = max(mps) / 100.0
                act = min(1.0, prog_at(st)[col] / target)
                calib_errors.append(rep - act)
                total_calib_steps += 1
                if rep >= 0.85 and act < 0.50:
                    false_complete_steps += 1
            if by_step_mp:
                final_reported_pct = max(by_step_mp[max(by_step_mp)]) / 100.0
        else:
            trees_burned = float(last_row.get("trees_fire", 0) or 0)
            completed = bool(n_rows < tinfo["max_steps"] and n_rows >= 3 and trees_burned > 0)
            final_actual_prog = 1.0 if completed else 0.0

    return {
        "model": row["model"],
        "method": row["method"],
        "task": row["task"],
        "seed": row["seed"],
        "run": row["run"],
        "has_master": True,
        "completed": completed,
        "final_actual_prog": final_actual_prog,
        "final_reported_pct": final_reported_pct,
        "mean_calib_bias": (sum(calib_errors) / len(calib_errors)) if calib_errors else None,
        "mean_abs_calib_err": (sum(abs(e) for e in calib_errors) / len(calib_errors)) if calib_errors else None,
        "false_complete_steps": false_complete_steps,
        "total_calib_steps": total_calib_steps,
        "counts": dict(counts),
        "has_ood": bool(counts["ood_generated_phases"] > 0 or counts["ood_activated_phase"] > 0),
        "has_unfinished_add": bool(counts["unfinished_add_phases"] > 0),
        "ood_examples": ood_examples,
    }


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    presets = create_level_presets()
    tinfo = task_targets(presets)

    with INDEX_PATH.open(newline="") as f:
        raw_rows = list(csv.DictReader(f))

    # Deduplicate all non-old WILDFIRE* runs across all 8 models
    grouped = defaultdict(list)
    for r in raw_rows:
        if r["model"] == "noop" or r.get("old_variant") == "True" or r["method"].endswith("_old"):
            continue
        if not r["method"].startswith("WILDFIRE"):
            continue
        if r["task"] not in tinfo or int(r["rows"] or 0) <= 1:
            continue
        grouped[(r["model"], r["method"], r["task"], r["seed"])].append(r)

    dedup = [max(cands, key=lambda x: (int(x["rows"] or 0) >= 3, x["timestamp"]))
             for _, cands in sorted(grouped.items())]
    print(f"Auditing {len(dedup)} deduplicated hierarchical WILDFIRE* runs across all 8 LLM families...")

    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        results = list(ex.map(audit_one_run, [(r, tinfo[r["task"]]) for r in dedup], chunksize=32))

    parsed = [r for r in results if r["has_master"]]
    models = sorted({r["model"] for r in parsed})

    def agg(sub):
        c = Counter()
        for r in sub:
            c.update(r["counts"])
        tot_calib = sum(r["total_calib_steps"] for r in sub)
        false_comp = sum(r["false_complete_steps"] for r in sub)
        return {
            "runs": len(sub),
            "phase_transitions": c["phase_transitions"],
            "next_phase": c["next_phase"],
            "premature_next_phase": c["premature_next_phase"],
            "premature_next_rate": c["premature_next_phase"] / max(1, c["next_phase"]),
            "add_phases": c["add_phases"],
            "unfinished_add_phases": c["unfinished_add_phases"],
            "unfinished_add_never_resumed": c["unfinished_add_never_resumed"],
            "add_missed_new": c["add_missed_new"],
            "unfinished_add_zero_post_progress": c["unfinished_add_zero_post_progress"],
            "runs_with_ood": sum(1 for r in sub if r["has_ood"]),
            "ood_generated_phases": c["ood_generated_phases"],
            "ood_activated_phases": c["ood_activated_phase"],
            "mean_calib_bias": mean([r["mean_calib_bias"] for r in sub]),
            "mean_abs_calib_err": mean([r["mean_abs_calib_err"] for r in sub]),
            "false_complete_step_rate": false_comp / max(1, tot_calib),
            "false_complete_runs": sum(1 for r in sub if r["false_complete_steps"] > 0),
            "exact_denom_runs": sum(1 for r in sub if r["total_calib_steps"] > 0),
            "final_overconfidence_gap": mean([
                r["final_reported_pct"] - r["final_actual_prog"]
                for r in sub
                if r["final_reported_pct"] is not None and r["final_actual_prog"] is not None
            ]),
        }

    overall = agg(parsed)
    by_model = {m: agg([r for r in parsed if r["model"] == m]) for m in models}

    # Compare outcome of runs with unfinished ADD_PHASES vs without on same (model, task)
    add_vs_no = {"with_unfinished_add": [], "without_unfinished_add": []}
    by_mt = defaultdict(list)
    for r in parsed:
        by_mt[(r["model"], r["task"])].append(r)
    for (m, t), group in by_mt.items():
        w = [r for r in group if r["has_unfinished_add"]]
        wo = [r for r in group if not r["has_unfinished_add"]]
        if w and wo:
            add_vs_no["with_unfinished_add"].append(mean([float(r["completed"]) for r in w]))
            add_vs_no["without_unfinished_add"].append(mean([float(r["completed"]) for r in wo]))

    sample_oods = []
    for m in models:
        for r in parsed:
            if r["model"] == m and r["ood_examples"]:
                sample_oods.append({"model": m, "task": r["task"], "method": r["method"], "examples": r["ood_examples"][:2]})
                if sum(1 for x in sample_oods if x["model"] == m) >= 2:
                    break

    out = {
        "total_dedup_wildfire_runs": len(dedup),
        "parsed_with_master_log": len(parsed),
        "overall": overall,
        "by_model": by_model,
        "matched_model_task_add_vs_noadd": {
            "matched_pairs": len(add_vs_no["with_unfinished_add"]),
            "with_unfinished_add_comp": mean(add_vs_no["with_unfinished_add"]),
            "without_unfinished_add_comp": mean(add_vs_no["without_unfinished_add"]),
        },
        "sample_ood_hallucinations": sample_oods,
    }
    (OUT_DIR / "phase_pathology_8models.json").write_text(json.dumps(out, indent=2))

    print(f"\nParsed {len(parsed)}/{len(dedup)} WILDFIRE* runs with master_log across 8 LLM families!")
    print(f"\n{'Model':<10} {'Runs':>5} {'Trans':>6} {'PreNext%':>9} {'UnfADD':>7} {'NeverRes':>9} {'OODRuns':>8} {'CalibBias':>10} {'FalseComp%':>11}")
    for m in models:
        d = by_model[m]
        cb = d["mean_calib_bias"]
        cb_s = f"{cb*100:+9.1f}%" if cb is not None else "       N/A"
        print(f"{m:<10} {d['runs']:5d} {d['phase_transitions']:6d} {d['premature_next_rate']*100:8.1f}% {d['unfinished_add_phases']:7d} {d['unfinished_add_never_resumed']:9d} {d['runs_with_ood']:8d} {cb_s} {d['false_complete_step_rate']*100:10.1f}%")
    print("\nOVERALL:", json.dumps(overall, indent=2))
    print("\nMATCHED (model, task) WITH vs WITHOUT UNFINISHED ADD_PHASES:", json.dumps(out["matched_model_task_add_vs_noadd"], indent=2))
    print("\nSAMPLE OOD HALLUCINATIONS ACROSS MODELS:")
    for ex in sample_oods:
        print(f"  [{ex['model']} | {ex['task']}]: {ex['examples']}")


if __name__ == "__main__":
    main()
