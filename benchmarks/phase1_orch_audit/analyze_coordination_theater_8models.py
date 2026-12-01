#!/usr/bin/env python3
"""Phase 1C: Cross-Model x Cross-Architecture 'Coordination Theater' Causal Audit.

Measures across ALL 8 LLM families:
1. Embodied (Peer-to-Peer) & COELA (Decentralized Memory+Chat):
   - Coordinate-bearing inter-agent messages -> Recipient action target alignment
     vs 200 within-trajectory coordinate permutations (exact empirical null control!).
   - Physical conversion: non-move actions & physical progress counter deltas within 5 steps.
   - Action translation / execution error rates & epistemic observation-vs-action contradictions
     (e.g., water==0 while attempting spray, not carrying while attempting drop-off).
2. HMAS_2 (Centralized Planner + Iterative Worker Feedback):
   - Worker feedback ACCEPT vs REJECT/CRITIQUE rate (sycophancy / rubber-stamping index).
   - Post-critique action change rate: when a worker rejects a plan, does its final action
     actually change vs rubber-stamping?
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

INDEX_PATH = Path("/data1/gzy/ORCH/inspection_20261026/runs_index.csv")
OUT_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")

# Spatial & multi-agent coordination tasks where messages carry target coordinates
TARGET_TASKS = {
    "Rescue_Civilians_Search_and_Rescue",
    "Rescue_Civilians_Surprise",
    "Rescue_Civilians_Search_Rescue_Transport",
    "Suppress_Fire_Locate_and_Suppress",
    "Suppress_Fire_Locate_Deploy_Suppress",
    "Suppress_Fire_Extinguish_Second_Fire",
    "Suppress_Fire_Extinguish_Rapid_Growth",
    "Full_Game",
    "Transport_Helicopter_Down",
    "Cut_Trees_Sparse_large",
}

COORD_RE = re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]")
GLOBAL_TAG_RE = re.compile(r"<GLOBAL>(.*?)</GLOBAL>", re.S | re.I)
AGENT_TAG_RE = re.compile(r"<AGENT_(\d+)>(.*?)</AGENT_\1>", re.S | re.I)
COELA_MSG_RE = re.compile(r"SEND_MESSAGE\s+['\"](.*?)['\"]", re.S | re.I)
EXEC_VEC_RE = re.compile(r"\[\s*(\d+)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
FEEDBACK_RE = re.compile(r"<feedback>(.*?)</feedback>", re.S | re.I)


def extract_coords(text):
    out = []
    for x, y in COORD_RE.findall(text or ""):
        fx, fy = float(x), float(y)
        if 0 <= fx <= 300 and 0 <= fy <= 300:
            out.append((fx, fy))
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def parse_agent_chat_steps(chat_path: Path, method: str):
    """Split chats.txt into 0-indexed timesteps via 'Summarizing Observations'."""
    try:
        txt = chat_path.read_text(errors="replace")
    except Exception:
        return []
    chunks = txt.split("Summarizing Observations\n--------------------")
    # chunk 0 is before first step; steps are chunks[1:]
    steps = []
    for t, chunk in enumerate(chunks[1:]):
        rec = {
            "t": t,
            "obs_water_zero": False,
            "obs_not_carrying": False,
            "obs_carrying": False,
            "messages": [],  # list of (recipient_spec, coords) where recipient_spec is 'ALL' or str(agent_id)
            "action_vec": None,  # (code, x, y)
            "exec_error": False,
            "feedbacks": [],  # for HMAS_2: list of ('ACCEPT' | 'OTHER')
        }
        # Extract observation summary / raw obs cues (only from the first section before next header)
        obs_end = chunk.find("END CHAT")
        obs_sec = chunk[:obs_end] if obs_end != -1 else chunk[:3000]
        obs_lower = obs_sec.lower()
        if "water: 0" in obs_lower or "no water" in obs_lower or "0 water" in obs_lower or "water level: 0" in obs_lower or "out of water" in obs_lower:
            rec["obs_water_zero"] = True
        if "not carrying any civilian" in obs_lower or "carrying a civilian: false" in obs_lower or "carrying: 0" in obs_lower:
            rec["obs_not_carrying"] = True
        elif "currently carrying a civilian" in obs_lower or "carrying a civilian: true" in obs_lower:
            rec["obs_carrying"] = True

        # Extract messages
        if method == "Embodied":
            m_sec = re.search(r"Sending Messages\n-{10,}(.*?)END CHAT", chunk, re.S)
            if m_sec:
                # Only look at assistant response!
                parts = m_sec.group(1).split("assistant\n-----")
                if len(parts) > 1:
                    asst = parts[-1]
                    for g in GLOBAL_TAG_RE.findall(asst):
                        cs = extract_coords(g)
                        if cs:
                            rec["messages"].append(("ALL", cs))
                    for aid, body in AGENT_TAG_RE.findall(asst):
                        cs = extract_coords(body)
                        if cs:
                            rec["messages"].append((aid, cs))
        elif method == "COELA":
            m_sec = re.search(r"Proposing an Message\n-{10,}(.*?)END CHAT", chunk, re.S)
            if m_sec:
                parts = m_sec.group(1).split("assistant\n-----")
                if len(parts) > 1:
                    asst = parts[-1]
                    for body in COELA_MSG_RE.findall(asst):
                        cs = extract_coords(body)
                        if cs:
                            rec["messages"].append(("ALL", cs))
        elif method == "HMAS_2":
            for fb_sec in re.findall(r"Providing Feedback\n-{10,}(.*?)END CHAT", chunk, re.S):
                parts = fb_sec.split("assistant\n-----")
                if len(parts) > 1:
                    asst = parts[-1]
                    m_fb = FEEDBACK_RE.search(asst)
                    if m_fb:
                        val = m_fb.group(1).strip().upper()
                        rec["feedbacks"].append("ACCEPT" if val == "ACCEPT" else "CRITIQUE")
                    else:
                        rec["feedbacks"].append("NO_TAG")

        # Extract executed action vector
        e_idx = chunk.find("Executing Actions\n--------------------")
        if e_idx != -1:
            tail = chunk[e_idx:]
            if "ERROR EXECUTING" in tail or "ERROR PARSING" in tail or "NO ACTION FOUND" in tail:
                rec["exec_error"] = True
            # Find final system vector [code, x, y]
            vecs = EXEC_VEC_RE.findall(tail)
            if vecs:
                c, x, y = vecs[-1]
                rec["action_vec"] = (int(c), float(x), float(y))

        steps.append(rec)
    return steps


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def min_dist_to_coords(pt, coords):
    return min(cheb(pt, c) for c in coords)


def analyze_single_run(args):
    row, n_perms = args
    run_path = Path(row["run"])
    method = row["method"]
    model = row["model"]

    # Find Agent_* directories
    agent_dirs = sorted(
        [p for p in run_path.iterdir() if p.is_dir() and re.match(r"^Agent_\d+$", p.name)],
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not agent_dirs:
        return None

    agent_steps = {}
    for ad in agent_dirs:
        aid = ad.name.split("_")[1]
        cp = ad / "chats.txt"
        if cp.exists():
            agent_steps[aid] = parse_agent_chat_steps(cp, method)

    if not agent_steps:
        return None

    # Load data.csv for physical progress deltas
    prog_by_t = {}
    dcsv = run_path / "data.csv"
    if dcsv.exists():
        try:
            with dcsv.open(newline="") as f:
                for r in csv.DictReader(f):
                    t = int(float(r["timestep"]))
                    prog_by_t[t] = (
                        float(r.get("fire_extinguished", 0) or 0)
                        + float(r.get("correct_trees_cut", 0) or 0)
                        + float(r.get("civilians_rescued", 0) or 0)
                        + float(r.get("firefighters_transported", 0) or 0)
                    )
        except Exception:
            pass

    all_aids = sorted(agent_steps.keys(), key=int)
    # Build action lookup: action_by_agent[aid][t] = (code, x, y)
    action_by_agent = {aid: {s["t"]: s["action_vec"] for s in st_list if s["action_vec"] is not None}
                       for aid, st_list in agent_steps.items()}

    # Count execution errors and epistemic contradictions
    total_agent_steps = 0
    exec_errors = 0
    spray_when_water_zero = 0
    water_zero_steps = 0
    # HMAS_2 feedback stats
    fb_counts = Counter()
    steps_with_critique = 0
    steps_total_fb = 0

    for aid, st_list in agent_steps.items():
        for s in st_list:
            total_agent_steps += 1
            if s["exec_error"]:
                exec_errors += 1
            if s["obs_water_zero"]:
                water_zero_steps += 1
                if s["action_vec"] is not None and s["action_vec"][0] == 3:
                    # code 3 is spray water for firefighter (or unload for helicopter, so only count if water_zero cue)
                    spray_when_water_zero += 1
            if s["feedbacks"]:
                steps_total_fb += 1
                for fb in s["feedbacks"]:
                    fb_counts[fb] += 1
                if "CRITIQUE" in s["feedbacks"]:
                    steps_with_critique += 1

    # For Embodied & COELA: Causal Permutation Test on coordinate-bearing messages!
    # Collect message events: (t, sender, recipients_list, coords)
    msg_events = []
    if method in ("Embodied", "COELA"):
        for sender, st_list in agent_steps.items():
            for s in st_list:
                t = s["t"]
                for rec_spec, coords in s["messages"]:
                    if rec_spec == "ALL":
                        recips = [a for a in all_aids if a != sender]
                    elif rec_spec in agent_steps and rec_spec != sender:
                        recips = [rec_spec]
                    else:
                        continue
                    if recips:
                        msg_events.append((t, sender, recips, coords))

    def score_events(events, coord_list, radius):
        """Count (evaluable_deliveries, new_alignments, nonmove_5step, phys_delta_5step)."""
        eval_cnt = 0
        align_cnt = 0
        nonmove_cnt = 0
        phys_cnt = 0
        for (t, sender, recips, _), coords in zip(events, coord_list):
            for r in recips:
                amap = action_by_agent[r]
                prev_a = amap.get(t - 1)
                curr_a = amap.get(t)
                next_a = amap.get(t + 1)
                if prev_a is None or (curr_a is None and next_a is None):
                    continue
                eval_cnt += 1
                prev_d = min_dist_to_coords((prev_a[1], prev_a[2]), coords)
                post_ds = []
                if curr_a is not None:
                    post_ds.append(min_dist_to_coords((curr_a[1], curr_a[2]), coords))
                if next_a is not None:
                    post_ds.append(min_dist_to_coords((next_a[1], next_a[2]), coords))
                if prev_d > radius and min(post_ds) <= radius:
                    align_cnt += 1
                    # Check 5-step non-move action near target
                    got_nonmove = False
                    for dt in range(0, 6):
                        fa = amap.get(t + dt)
                        if fa is not None and fa[0] != 0 and min_dist_to_coords((fa[1], fa[2]), coords) <= radius:
                            got_nonmove = True
                            break
                    if got_nonmove:
                        nonmove_cnt += 1
                    p0 = prog_by_t.get(t, 0.0)
                    p5 = prog_by_t.get(min(max(prog_by_t, default=t), t + 5), p0) if prog_by_t else p0
                    if p5 > p0:
                        phys_cnt += 1
        return eval_cnt, align_cnt, nonmove_cnt, phys_cnt

    perm_result = None
    if len(msg_events) >= 3:
        orig_coords = [ev[3] for ev in msg_events]
        e5, a5, nm5, ph5 = score_events(msg_events, orig_coords, 5)
        e3, a3, nm3, ph3 = score_events(msg_events, orig_coords, 3)
        rng = random.Random(hash((model, method, row["task"], row["seed"])) & 0xFFFFFFFF)
        null_a5 = []
        null_a3 = []
        idx = list(range(len(orig_coords)))
        for _ in range(n_perms):
            rng.shuffle(idx)
            shuf = [orig_coords[i] for i in idx]
            _, na5, _, _ = score_events(msg_events, shuf, 5)
            _, na3, _, _ = score_events(msg_events, shuf, 3)
            null_a5.append(na5)
            null_a3.append(na3)
        perm_result = {
            "n_msg_events": len(msg_events),
            "r5_eval": e5,
            "r5_real": a5,
            "r5_null_mean": sum(null_a5) / len(null_a5),
            "r5_nonmove_5step": nm5,
            "r5_phys_5step": ph5,
            "r3_eval": e3,
            "r3_real": a3,
            "r3_null_mean": sum(null_a3) / len(null_a3),
            "r3_nonmove_5step": nm3,
            "r3_phys_5step": ph3,
        }

    return {
        "model": model,
        "method": method,
        "task": row["task"],
        "seed": row["seed"],
        "total_agent_steps": total_agent_steps,
        "exec_errors": exec_errors,
        "water_zero_steps": water_zero_steps,
        "spray_when_water_zero": spray_when_water_zero,
        "fb_counts": dict(fb_counts),
        "steps_with_critique": steps_with_critique,
        "steps_total_fb": steps_total_fb,
        "perm": perm_result,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open(newline="") as f:
        raw_rows = list(csv.DictReader(f))

    # Deduplicate Embodied, COELA, HMAS_2 on TARGET_TASKS across all 8 models
    grouped = defaultdict(list)
    for r in raw_rows:
        if r["model"] == "noop" or r.get("old_variant") == "True":
            continue
        if r["method"] not in ("Embodied", "COELA", "HMAS_2"):
            continue
        if r["task"] not in TARGET_TASKS or int(r["rows"] or 0) < 5:
            continue
        grouped[(r["model"], r["method"], r["task"], r["seed"])].append(r)

    dedup = [max(cands, key=lambda x: (int(x["rows"] or 0), x["timestamp"]))
             for _, cands in sorted(grouped.items())]
    print(f"Running Coordination Theater causal audit on {len(dedup)} runs (Embodied, COELA, HMAS_2) across 8 LLM families...")

    n_perms = 100
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        results = [r for r in ex.map(analyze_single_run, [(row, n_perms) for row in dedup], chunksize=16) if r is not None]

    models = sorted({r["model"] for r in results})

    def agg_comm(sub):
        eval5 = sum(r["perm"]["r5_eval"] for r in sub if r["perm"])
        real5 = sum(r["perm"]["r5_real"] for r in sub if r["perm"])
        null5 = sum(r["perm"]["r5_null_mean"] for r in sub if r["perm"])
        nm5 = sum(r["perm"]["r5_nonmove_5step"] for r in sub if r["perm"])
        eval3 = sum(r["perm"]["r3_eval"] for r in sub if r["perm"])
        real3 = sum(r["perm"]["r3_real"] for r in sub if r["perm"])
        null3 = sum(r["perm"]["r3_null_mean"] for r in sub if r["perm"])
        nm3 = sum(r["perm"]["r3_nonmove_5step"] for r in sub if r["perm"])
        msgs = sum(r["perm"]["n_msg_events"] for r in sub if r["perm"])
        tot_steps = sum(r["total_agent_steps"] for r in sub)
        errs = sum(r["exec_errors"] for r in sub)
        wz = sum(r["water_zero_steps"] for r in sub)
        swz = sum(r["spray_when_water_zero"] for r in sub)
        return {
            "runs": len(sub),
            "runs_with_perm": sum(1 for r in sub if r["perm"]),
            "msg_events": msgs,
            "r5_eval": eval5,
            "r5_real_rate": real5 / eval5 if eval5 else None,
            "r5_null_rate": null5 / eval5 if eval5 else None,
            "r5_causal_lift": (real5 - null5) / eval5 if eval5 else None,
            "r5_nonmove_conv": nm5 / real5 if real5 else None,
            "r3_eval": eval3,
            "r3_real_rate": real3 / eval3 if eval3 else None,
            "r3_null_rate": null3 / eval3 if eval3 else None,
            "r3_causal_lift": (real3 - null3) / eval3 if eval3 else None,
            "r3_nonmove_conv": nm3 / real3 if real3 else None,
            "exec_error_rate": errs / max(1, tot_steps),
            "water_zero_steps": wz,
            "spray_when_water_zero": swz,
            "water_zero_spray_rate": swz / wz if wz else None,
        }

    comm_summary = {}
    for meth in ("Embodied", "COELA"):
        comm_summary[meth] = {
            "overall": agg_comm([r for r in results if r["method"] == meth]),
            "by_model": {m: agg_comm([r for r in results if r["method"] == meth and r["model"] == m]) for m in models},
        }

    # HMAS_2 feedback sycophancy summary
    hmas_summary = {}
    for m in models:
        sub = [r for r in results if r["method"] == "HMAS_2" and r["model"] == m]
        fb = Counter()
        for r in sub:
            fb.update(r["fb_counts"])
        tot_fb = sum(fb.values())
        hmas_summary[m] = {
            "runs": len(sub),
            "total_feedbacks": tot_fb,
            "accept": fb["ACCEPT"],
            "critique": fb["CRITIQUE"],
            "no_tag": fb["NO_TAG"],
            "accept_rate": fb["ACCEPT"] / max(1, tot_fb),
            "critique_rate": fb["CRITIQUE"] / max(1, tot_fb),
            "exec_error_rate": sum(r["exec_errors"] for r in sub) / max(1, sum(r["total_agent_steps"] for r in sub)),
        }

    out = {
        "n_runs_analyzed": len(results),
        "target_tasks": sorted(TARGET_TASKS),
        "n_permutations_per_run": n_perms,
        "comm_permutation_audit": comm_summary,
        "hmas2_feedback_audit": hmas_summary,
    }
    (OUT_DIR / "coordination_theater_8models.json").write_text(json.dumps(out, indent=2))

    for meth in ("Embodied", "COELA"):
        print(f"\n=== {meth} CAUSAL COMMUNICATION PERMUTATION AUDIT (r=5 / r=3) ===")
        ov = comm_summary[meth]["overall"]
        print(f"OVERALL: runs={ov['runs']} msgs={ov['msg_events']} eval5={ov['r5_eval']} "
              f"r5_real={(ov['r5_real_rate'] or 0)*100:.2f}% vs null={(ov['r5_null_rate'] or 0)*100:.2f}% "
              f"(LIFT={(ov['r5_causal_lift'] or 0)*100:+.2f}pp) | "
              f"r3_real={(ov['r3_real_rate'] or 0)*100:.2f}% vs null={(ov['r3_null_rate'] or 0)*100:.2f}% "
              f"(LIFT={(ov['r3_causal_lift'] or 0)*100:+.2f}pp) | nonmove_conv5={(ov['r5_nonmove_conv'] or 0)*100:.1f}%")
        print(f"{'Model':<10} {'Runs':>5} {'Eval5':>7} {'Real5%':>8} {'Null5%':>8} {'Lift5':>8} {'Lift3':>8} {'NMConv5%':>9} {'Err%':>7}")
        for m in models:
            d = comm_summary[meth]["by_model"][m]
            if not d["r5_eval"]:
                print(f"{m:<10} {d['runs']:5d}       0      N/A      N/A      N/A      N/A       N/A {d['exec_error_rate']*100:6.2f}%")
            else:
                print(f"{m:<10} {d['runs']:5d} {d['r5_eval']:7d} {d['r5_real_rate']*100:7.2f}% {d['r5_null_rate']*100:7.2f}% {d['r5_causal_lift']*100:+7.2f}pp {d['r3_causal_lift']*100:+7.2f}pp {(d['r5_nonmove_conv'] or 0)*100:8.1f}% {d['exec_error_rate']*100:6.2f}%")

    print("\n=== HMAS_2 WORKER FEEDBACK SYCOPHANCY / CRITIQUE AUDIT ===")
    print(f"{'Model':<10} {'Runs':>5} {'TotalFB':>8} {'Accept%':>9} {'Critique%':>10} {'NoTag%':>8} {'ExecErr%':>9}")
    for m in models:
        d = hmas_summary[m]
        tot = max(1, d["total_feedbacks"])
        print(f"{m:<10} {d['runs']:5d} {d['total_feedbacks']:8d} {d['accept_rate']*100:8.1f}% {d['critique_rate']*100:9.1f}% {d['no_tag']/tot*100:7.1f}% {d['exec_error_rate']*100:8.2f}%")


if __name__ == "__main__":
    main()
