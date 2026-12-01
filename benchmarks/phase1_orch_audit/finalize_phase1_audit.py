#!/usr/bin/env python3
"""Phase 1D: Targeted verification of:
1. Action execution error rates across ALL 5 core architectures (incl. WILDFIRE & CAMON) x 8 models
   -> Tests if GPT's non-monotonic drop on Embodied/HMAS_2 is an execution-parser confound!
2. Clean COELA causal permutation audit & quote-stripped HMAS_2 feedback audit.
3. Natural experiment on ORCH knowledge_base.json asymmetry (tasks with 0 specific rules vs >=3 rules).
4. Clean 8-model epistemic calibration summary (clipping the 39 >100% outliers).
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

INDEX_PATH = Path("/data1/gzy/ORCH/inspection_20261026/runs_index.csv")
DEDUP_METRICS_PATH = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/dedup_runs_metrics.json")
KB_PATH = Path("/data/gzy/selfevolve/CREW/ORCH/crew-algorithms/crew_algorithms/wildfire_alg/algorithms/ORCH/prompts/management/knowledge_base.json")
OUT_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")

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
EXEC_VEC_RE = re.compile(r"\[\s*(\d+)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
FEEDBACK_RE = re.compile(r"<feedback>(.*?)</feedback>", re.S | re.I)
COELA_MSG_RE = re.compile(r"SEND_MESSAGE\s*[:\s]*['\"](.*?)['\"]", re.S | re.I)
COELA_ACTION_MSG_RE = re.compile(r"<action>[^<]*SEND_MESSAGE(.*?)</action>", re.S | re.I)


def extract_coords(text):
    seen, uniq = set(), []
    for x, y in COORD_RE.findall(text or ""):
        fx, fy = float(x), float(y)
        if 0 <= fx <= 300 and 0 <= fy <= 300 and (fx, fy) not in seen:
            seen.add((fx, fy))
            uniq.append((fx, fy))
    return uniq


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def scan_exec_errors_run(row):
    run_path = Path(row["run"])
    method = row["method"]
    agent_dirs = [p for p in run_path.iterdir() if p.is_dir() and re.match(r"^Agent_\d+$", p.name)]
    total_exec = 0
    err_exec = 0
    err_samples = []
    # Also collect COELA messages & HMAS_2 clean feedback if applicable
    coela_steps = {}
    fb_counts = Counter()

    for ad in sorted(agent_dirs, key=lambda p: int(p.name.split("_")[1])):
        cp = ad / "chats.txt"
        if not cp.exists():
            continue
        aid = ad.name.split("_")[1]
        try:
            txt = cp.read_text(errors="replace")
        except Exception:
            continue
        # Count Executing Actions blocks
        exec_blocks = txt.split("Executing Actions\n--------------------")
        for blk in exec_blocks[1:]:
            end_i = blk.find("END CHAT")
            seg = blk[:end_i] if end_i != -1 else blk[:500]
            total_exec += 1
            if "ERROR EXECUTING" in seg or "ERROR PARSING" in seg or "NO ACTION FOUND" in seg:
                err_exec += 1
                if len(err_samples) < 2:
                    m = re.search(r"description='([^']*)'", seg)
                    err_samples.append(m.group(1) if m else seg.strip()[:80])

        if method == "HMAS_2":
            for fb_sec in re.findall(r"Providing Feedback\n-{10,}(.*?)END CHAT", txt, re.S):
                parts = fb_sec.split("assistant\n-----")
                if len(parts) > 1:
                    m_fb = FEEDBACK_RE.search(parts[-1])
                    if m_fb:
                        cleaned = re.sub(r"[^A-Z]", "", m_fb.group(1).strip().upper())
                        fb_counts["ACCEPT" if cleaned == "ACCEPT" else "CRITIQUE"] += 1
                    else:
                        fb_counts["NO_TAG"] += 1

        if method == "COELA":
            chunks = txt.split("Summarizing Observations\n--------------------")
            st_list = []
            for t, ch in enumerate(chunks[1:]):
                msgs = []
                # Check Choosing an Action for SEND_MESSAGE, or Proposing an Message
                for sec_name in ("Choosing an Action", "Proposing an Message"):
                    msec = re.search(rf"{sec_name}\n-{{10,}}(.*?)END CHAT", ch, re.S)
                    if msec:
                        parts = msec.group(1).split("assistant\n-----")
                        if len(parts) > 1:
                            asst = parts[-1]
                            found_m = COELA_ACTION_MSG_RE.findall(asst) or COELA_MSG_RE.findall(asst)
                            for body in found_m:
                                cs = extract_coords(body)
                                if cs:
                                    msgs.append(cs)
                            if msgs:
                                break
                e_idx = ch.find("Executing Actions\n--------------------")
                avec = None
                if e_idx != -1:
                    vecs = EXEC_VEC_RE.findall(ch[e_idx:])
                    if vecs:
                        c, x, y = vecs[-1]
                        avec = (int(c), float(x), float(y))
                st_list.append((t, msgs, avec))
            coela_steps[aid] = st_list

    # Run COELA permutation test if applicable
    coela_perm = None
    if method == "COELA" and coela_steps:
        aids = sorted(coela_steps.keys(), key=int)
        amap_all = {a: {t: v for t, _, v in sl if v is not None} for a, sl in coela_steps.items()}
        events = []
        for s_aid, sl in coela_steps.items():
            recips = [a for a in aids if a != s_aid]
            for t, mlist, _ in sl:
                for cs in mlist:
                    events.append((t, s_aid, recips, cs))
        if len(events) >= 3:
            def score(evs, clist, r):
                ev_c = al_c = nm_c = 0
                for (t, _, recips, _), coords in zip(evs, clist):
                    for rc in recips:
                        am = amap_all[rc]
                        pa, ca, na = am.get(t - 1), am.get(t), am.get(t + 1)
                        if pa is None or (ca is None and na is None):
                            continue
                        ev_c += 1
                        pd = min(cheb((pa[1], pa[2]), c) for c in coords)
                        pds = [min(cheb((a[1], a[2]), c) for c in coords) for a in (ca, na) if a is not None]
                        if pd > r and min(pds) <= r:
                            al_c += 1
                            if any(am.get(t + dt) is not None and am[t + dt][0] != 0 and
                                   min(cheb((am[t + dt][1], am[t + dt][2]), c) for c in coords) <= r
                                   for dt in range(6)):
                                nm_c += 1
                return ev_c, al_c, nm_c

            orig = [e[3] for e in events]
            e5, a5, nm5 = score(events, orig, 5)
            e3, a3, nm3 = score(events, orig, 3)
            rng = random.Random(hash((row["model"], row["task"], row["seed"])) & 0xFFFFFFFF)
            idx = list(range(len(orig)))
            na5, na3 = [], []
            for _ in range(100):
                rng.shuffle(idx)
                sh = [orig[i] for i in idx]
                na5.append(score(events, sh, 5)[1])
                na3.append(score(events, sh, 3)[1])
            coela_perm = {
                "msgs": len(events),
                "e5": e5, "a5": a5, "n5": sum(na5) / len(na5), "nm5": nm5,
                "e3": e3, "a3": a3, "n3": sum(na3) / len(na3), "nm3": nm3,
            }

    return {
        "model": row["model"],
        "method": method,
        "task": row["task"],
        "seed": row["seed"],
        "completed": row["completed"],
        "final_progress": row["final_progress"],
        "total_exec": total_exec,
        "err_exec": err_exec,
        "err_samples": err_samples,
        "fb_counts": dict(fb_counts),
        "coela_perm": coela_perm,
    }


def main():
    dedup = json.loads(DEDUP_METRICS_PATH.read_text())["runs"]
    kb = json.loads(KB_PATH.read_text())["knowledge_base"]

    # 1. Knowledge-base asymmetry natural experiment on all 1,000 common5 paired triples
    by_mts = defaultdict(dict)
    core5 = ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE"]
    for r in dedup:
        if r["method"] in core5:
            by_mts[(r["model"], r["task"], r["seed"])][r["method"]] = r
    common5 = [k for k, v in by_mts.items() if all(m in v for m in core5)]

    kb_buckets = defaultdict(list)
    for k in common5:
        task = k[1]
        n_rules = len(kb.get(task, {}).get("information", []))
        if n_rules == 0:
            b = "0_task_rules (Cut_Trees)"
        elif n_rules <= 2:
            b = "1-2_task_rules (Scout/Transport/Rescue_S)"
        else:
            b = "3+_task_rules (Fire/Complex_Rescue/Full)"
        kb_buckets[b].append(k)

    print("=== NATURAL EXPERIMENT: ORCH vs BASELINES BY TASK-SPECIFIC KNOWLEDGE_BASE RULES ===")
    kb_summary = {}
    for b, keys in sorted(kb_buckets.items()):
        kb_summary[b] = {"n_triples": len(keys)}
        print(f"\n[{b}] N={len(keys)} paired (model,task,seed) triples:")
        for m in core5:
            sub = [by_mts[k][m] for k in keys]
            comp = sum(r["completed"] for r in sub) / len(sub)
            prog = sum(r["final_progress"] for r in sub) / len(sub)
            kb_summary[b][m] = {"completion": comp, "progress": prog}
            print(f"  {m:<12}: comp={comp*100:5.1f}%  prog={prog*100:5.1f}%")

    # 2. Execution error audit across all 5 core architectures on TARGET_TASKS (2000 runs)
    target_runs = [r for r in dedup if r["method"] in core5 and r["task"] in TARGET_TASKS]
    print(f"\nScanning execution errors & clean COELA/HMAS_2 logs on {len(target_runs)} runs (5 architectures x 8 models)...")
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        scan_res = list(ex.map(scan_exec_errors_run, target_runs, chunksize=16))

    models = sorted({r["model"] for r in scan_res})
    print("\n=== ACTION EXECUTION ERROR RATE (%) BY MODEL x ARCHITECTURE ===")
    err_table = {}
    print(f"{'Model':<10}" + "".join(f"{m:>11}" for m in core5))
    for m in models:
        err_table[m] = {}
        line = f"{m:<10}"
        for meth in core5:
            sub = [r for r in scan_res if r["model"] == m and r["method"] == meth]
            te = sum(r["total_exec"] for r in sub)
            ee = sum(r["err_exec"] for r in sub)
            rate = ee / te if te else 0.0
            err_table[m][meth] = {"exec_steps": te, "errors": ee, "rate": rate}
            line += f"{rate*100:10.2f}%"
        print(line)

    # Check GPT error samples across methods
    print("\n=== SAMPLE EXECUTION ERRORS FOR GPT ===")
    for meth in core5:
        samps = [s for r in scan_res if r["model"] == "gpt" and r["method"] == meth for s in r["err_samples"]]
        if samps:
            print(f"  gpt/{meth}: {Counter(samps).most_common(5)}")

    # Clean HMAS_2 feedback audit
    print("\n=== CLEAN HMAS_2 FEEDBACK AUDIT (QUOTES STRIPPED) ===")
    hmas_clean = {}
    print(f"{'Model':<10} {'TotalFB':>8} {'Accept%':>9} {'Critique%':>10} {'NoTag%':>8}")
    for m in models:
        sub = [r for r in scan_res if r["model"] == m and r["method"] == "HMAS_2"]
        c = Counter()
        for r in sub:
            c.update(r["fb_counts"])
        tot = max(1, sum(c.values()))
        hmas_clean[m] = {"total": sum(c.values()), "accept_rate": c["ACCEPT"] / tot, "critique_rate": c["CRITIQUE"] / tot, "notag_rate": c["NO_TAG"] / tot}
        print(f"{m:<10} {sum(c.values()):8d} {c['ACCEPT']/tot*100:8.1f}% {c['CRITIQUE']/tot*100:9.1f}% {c['NO_TAG']/tot*100:7.1f}%")

    # Clean COELA permutation audit
    print("\n=== CLEAN COELA CAUSAL COMMUNICATION PERMUTATION AUDIT ===")
    coela_clean = {}
    print(f"{'Model':<10} {'Msgs':>7} {'Eval5':>8} {'Real5%':>8} {'Null5%':>8} {'Lift5':>8} {'Lift3':>8} {'NMConv5%':>9}")
    for m in models:
        sub = [r["coela_perm"] for r in scan_res if r["model"] == m and r["method"] == "COELA" and r["coela_perm"]]
        msgs = sum(x["msgs"] for x in sub)
        e5 = sum(x["e5"] for x in sub); a5 = sum(x["a5"] for x in sub); n5 = sum(x["n5"] for x in sub); nm5 = sum(x["nm5"] for x in sub)
        e3 = sum(x["e3"] for x in sub); a3 = sum(x["a3"] for x in sub); n3 = sum(x["n3"] for x in sub)
        if e5:
            coela_clean[m] = {
                "msgs": msgs, "e5": e5, "real5": a5 / e5, "null5": n5 / e5, "lift5": (a5 - n5) / e5,
                "lift3": (a3 - n3) / max(1, e3), "nm_conv5": nm5 / max(1, a5),
            }
            print(f"{m:<10} {msgs:7d} {e5:8d} {a5/e5*100:7.2f}% {n5/e5*100:7.2f}% {(a5-n5)/e5*100:+7.2f}pp {(a3-n3)/max(1,e3)*100:+7.2f}pp {nm5/max(1,a5)*100:8.1f}%")
        else:
            coela_clean[m] = {"msgs": msgs, "e5": 0}
            print(f"{m:<10} {msgs:7d}        0      N/A      N/A      N/A      N/A       N/A")

    all_c = [r["coela_perm"] for r in scan_res if r["method"] == "COELA" and r["coela_perm"]]
    if all_c:
        e5 = sum(x["e5"] for x in all_c); a5 = sum(x["a5"] for x in all_c); n5 = sum(x["n5"] for x in all_c); nm5 = sum(x["nm5"] for x in all_c)
        e3 = sum(x["e3"] for x in all_c); a3 = sum(x["a3"] for x in all_c); n3 = sum(x["n3"] for x in all_c)
        print(f"OVERALL COELA: msgs={sum(x['msgs'] for x in all_c)} eval5={e5} r5_real={a5/e5*100:.2f}% vs null={n5/e5*100:.2f}% (LIFT={(a5-n5)/e5*100:+.2f}pp) | r3_lift={(a3-n3)/max(1,e3)*100:+.2f}pp | nm_conv5={nm5/max(1,a5)*100:.1f}%")

    (OUT_DIR / "phase1d_verification.json").write_text(json.dumps({
        "kb_asymmetry": kb_summary,
        "exec_error_table": err_table,
        "hmas_clean_feedback": hmas_clean,
        "coela_clean_perm": coela_clean,
    }, indent=2))


if __name__ == "__main__":
    main()
