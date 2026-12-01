#!/usr/bin/env python3
"""Stratified & Self-Location-Filtered Causal Permutation Audit (Phase 1F).

Directly tests two critical methodological confounds in v1 Coordination Theater audit:
  1. Broadcast dilution:
     - Separates Embodied Directed (<AGENT_k>, 1-to-1) from Broadcast (<GLOBAL>).
     - For Broadcast (<GLOBAL> and COELA SEND_MESSAGE), computes BOTH:
       (a) per-recipient delivery lift, and
       (b) team-level "at least 1 teammate newly aligns" lift (no 1/(N-1) dilution!).
  2. Self-position coordinate contamination:
     - Extracts each sender's exact ground-truth location `(sx, sy)` at step t from
       "your current location is (x, y)".
     - Filters out any coordinate within Chebyshev distance <= 2 of sender's own position,
       testing External-Target-Only coordinates vs Raw coordinates.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DEDUP_PATH = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/dedup_runs_metrics.json")
OUT_PATH = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/phase1f_stratified_causal_lift.json")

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
LOC_RE = re.compile(r"current location is\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)", re.I)
GLOBAL_TAG_RE = re.compile(r"<GLOBAL>(.*?)</GLOBAL>", re.S | re.I)
AGENT_TAG_RE = re.compile(r"<AGENT_(\d+)>(.*?)</AGENT_\1>", re.S | re.I)
COELA_MSG_RE = re.compile(r"SEND_MESSAGE\s+['\"](.*?)['\"]", re.S | re.I)
EXEC_VEC_RE = re.compile(r"\[\s*(\d+)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def extract_coords(text: str):
    out, seen = [], set()
    for x, y in COORD_RE.findall(text or ""):
        c = (float(x), float(y))
        if 0 <= c[0] <= 300 and 0 <= c[1] <= 300 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def min_d(pt, coords):
    return min(cheb(pt, c) for c in coords)


def parse_agent(chat_path: Path, method: str):
    txt = chat_path.read_text(errors="replace")
    chunks = txt.split("Summarizing Observations\n--------------------")
    steps = []
    for t, chunk in enumerate(chunks[1:]):
        loc = None
        ml = LOC_RE.search(chunk[:600])
        if ml:
            loc = (float(ml.group(1)), float(ml.group(2)))

        msgs = []  # (channel, rec_spec, raw_coords)
        if method == "Embodied":
            m_sec = re.search(r"Sending Messages\n-{10,}(.*?)END CHAT", chunk, re.S)
            if m_sec:
                parts = m_sec.group(1).split("assistant\n-----")
                if len(parts) > 1:
                    asst = parts[-1]
                    for g in GLOBAL_TAG_RE.findall(asst):
                        cs = extract_coords(g)
                        if cs:
                            msgs.append(("GLOBAL", "ALL", cs))
                    for aid, body in AGENT_TAG_RE.findall(asst):
                        cs = extract_coords(body)
                        if cs:
                            msgs.append(("DIRECT", aid, cs))
        elif method == "COELA":
            m_sec = re.search(r"Choosing an Action\n-{10,}(.*?)END CHAT", chunk, re.S)
            if m_sec:
                parts = m_sec.group(1).split("assistant\n-----")
                if len(parts) > 1:
                    asst = parts[-1]
                    for body in COELA_MSG_RE.findall(asst):
                        cs = extract_coords(body)
                        if cs:
                            msgs.append(("COELA_BCAST", "ALL", cs))

        action_vec = None
        e_idx = chunk.find("Executing Actions\n--------------------")
        if e_idx != -1:
            vecs = EXEC_VEC_RE.findall(chunk[e_idx:])
            if vecs:
                c, x, y = vecs[-1]
                action_vec = (int(c), float(x), float(y))

        steps.append({"t": t, "loc": loc, "msgs": msgs, "action_vec": action_vec})
    return steps


def eval_events_perm(events, action_by_agent, radius: int, n_perms: int, seed: int):
    """Evaluate BOTH per-recipient and team-level ('any 1 recipient aligns') with within-run permutation."""
    if len(events) < 3:
        return None

    def score(evs, coord_lists):
        # Per-recipient
        ev_r = al_r = nm_r = 0
        # Team-level (per message event: >=1 evaluable recipient, and >=1 newly aligns)
        ev_m = al_m = nm_m = 0
        for (t, recips, _), coords in zip(evs, coord_lists):
            m_has_eval = False
            m_aligned = False
            m_nonmove = False
            for r in recips:
                am = action_by_agent[r]
                pa, ca, na = am.get(t - 1), am.get(t), am.get(t + 1)
                if pa is None or (ca is None and na is None):
                    continue
                ev_r += 1
                m_has_eval = True
                pd = min_d((pa[1], pa[2]), coords)
                post = [min_d((a[1], a[2]), coords) for a in (ca, na) if a is not None]
                if pd > radius and min(post) <= radius:
                    al_r += 1
                    m_aligned = True
                    if any(
                        am.get(t + dt) is not None
                        and am[t + dt][0] != 0
                        and min_d((am[t + dt][1], am[t + dt][2]), coords) <= radius
                        for dt in range(6)
                    ):
                        nm_r += 1
                        m_nonmove = True
            if m_has_eval:
                ev_m += 1
                if m_aligned:
                    al_m += 1
                if m_nonmove:
                    nm_m += 1
        return ev_r, al_r, nm_r, ev_m, al_m, nm_m

    orig = [e[2] for e in events]
    ev_r, al_r, nm_r, ev_m, al_m, nm_m = score(events, orig)
    rng = random.Random(seed)
    idx = list(range(len(orig)))
    null_r, null_m = [], []
    for _ in range(n_perms):
        rng.shuffle(idx)
        sh = [orig[i] for i in idx]
        _, ar, _, _, am_, _ = score(events, sh)
        null_r.append(ar)
        null_m.append(am_)

    return {
        "n_msgs": len(events),
        "ev_r": ev_r, "al_r": al_r, "null_r": sum(null_r) / len(null_r), "nm_r": nm_r,
        "ev_m": ev_m, "al_m": al_m, "null_m": sum(null_m) / len(null_m), "nm_m": nm_m,
    }


def analyze_run(row):
    run_path = Path(row["run"])
    method = row["method"]
    model = row["model"]
    agent_dirs = sorted(
        [p for p in run_path.iterdir() if p.is_dir() and re.match(r"^Agent_\d+$", p.name)],
        key=lambda p: int(p.name.split("_")[1]),
    )
    if not agent_dirs:
        return None

    agent_steps = {}
    for ad in agent_dirs:
        cp = ad / "chats.txt"
        if cp.exists():
            agent_steps[ad.name.split("_")[1]] = parse_agent(cp, method)
    if not agent_steps:
        return None

    all_aids = sorted(agent_steps.keys(), key=int)
    action_by_agent = {
        aid: {s["t"]: s["action_vec"] for s in st if s["action_vec"] is not None}
        for aid, st in agent_steps.items()
    }

    # Buckets: (channel, filter_mode) -> list of (t, recips, coords)
    buckets = defaultdict(list)
    coord_stats = defaultdict(lambda: {"total_coords": 0, "self_coords": 0, "msgs_raw": 0, "msgs_ext_only": 0})

    for sender, st_list in agent_steps.items():
        for s in st_list:
            t = s["t"]
            loc = s["loc"]
            for chan, rec_spec, raw_coords in s["msgs"]:
                if rec_spec == "ALL":
                    recips = [a for a in all_aids if a != sender]
                elif rec_spec in agent_steps and rec_spec != sender:
                    recips = [rec_spec]
                else:
                    continue
                if not recips:
                    continue

                cs_stat = coord_stats[chan]
                cs_stat["msgs_raw"] += 1
                cs_stat["total_coords"] += len(raw_coords)
                if loc is not None:
                    ext_coords = [c for c in raw_coords if cheb(c, loc) > 2]
                    cs_stat["self_coords"] += len(raw_coords) - len(ext_coords)
                else:
                    ext_coords = raw_coords

                buckets[(chan, "RAW")].append((t, recips, raw_coords))
                if ext_coords:
                    cs_stat["msgs_ext_only"] += 1
                    buckets[(chan, "EXT_ONLY")].append((t, recips, ext_coords))

    seed_base = hash((model, method, row["task"], row["seed"])) & 0xFFFFFFFF
    res = {}
    for (chan, fmode), evs in buckets.items():
        r5 = eval_events_perm(evs, action_by_agent, radius=5, n_perms=100, seed=seed_base + hash((chan, fmode)) % 997)
        if r5:
            res[f"{chan}__{fmode}"] = r5

    return {
        "model": model,
        "method": method,
        "coord_stats": {k: dict(v) for k, v in coord_stats.items()},
        "perm_r5": res,
    }


def main():
    dedup = json.loads(DEDUP_PATH.read_text())["runs"]
    runs = [r for r in dedup if r["method"] in ("Embodied", "COELA") and r["task"] in TARGET_TASKS]
    print(f"Running stratified & self-coord-filtered permutation audit on {len(runs)} runs (R=5, 100 perms)...")

    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        out = [x for x in ex.map(analyze_run, runs, chunksize=8) if x is not None]

    # Aggregate coord stats
    agg_cs = defaultdict(lambda: defaultdict(int))
    for r in out:
        for ch, d in r["coord_stats"].items():
            for k, v in d.items():
                agg_cs[ch][k] += v

    print("\n=== 1. HOW MUCH OF MESSAGES ARE SELF-LOCATION COORDINATES (cheb <= 2 of sender)? ===")
    for ch in ("DIRECT", "GLOBAL", "COELA_BCAST"):
        d = agg_cs[ch]
        tc = max(1, d["total_coords"])
        mr = max(1, d["msgs_raw"])
        dropped = mr - d["msgs_ext_only"]
        print(
            f"  {ch:<12}: msgs_raw={d['msgs_raw']:7d}  self_coords={d['self_coords']:7d}/{d['total_coords']:7d} ({d['self_coords']/tc*100:5.1f}%)  "
            f"pure_self_msgs_dropped={dropped:7d} ({dropped/mr*100:5.1f}%)  ext_only_msgs={d['msgs_ext_only']:7d}"
        )

    # Aggregate perm results overall and per model
    keys = [
        "DIRECT__RAW", "DIRECT__EXT_ONLY",
        "GLOBAL__RAW", "GLOBAL__EXT_ONLY",
        "COELA_BCAST__RAW", "COELA_BCAST__EXT_ONLY",
    ]
    agg_all = {k: defaultdict(float) for k in keys}
    agg_model = defaultdict(lambda: {k: defaultdict(float) for k in keys})

    for r in out:
        m = r["model"]
        for k, d in r["perm_r5"].items():
            for fld, val in d.items():
                agg_all[k][fld] += val
                agg_model[m][k][fld] += val

    print("\n=== 2. OVERALL STRATIFIED CAUSAL LIFT (R=5, 8 MODELS POOLED) ===")
    print(f"{'Stratum':<22} {'Msgs':>7} | {'PerRecip Real':>13} {'Null':>7} {'LIFT':>8} | {'Any1Team Real':>13} {'Null':>7} {'LIFT':>8} | {'NM5%':>6}")
    summary = {"coord_stats": {k: dict(v) for k, v in agg_cs.items()}, "overall": {}, "by_model": {}}
    for k in keys:
        d = agg_all[k]
        ev_r = max(1.0, d["ev_r"]); ev_m = max(1.0, d["ev_m"])
        rr = d["al_r"] / ev_r; nr = d["null_r"] / ev_r; lr = rr - nr
        rm = d["al_m"] / ev_m; nm = d["null_m"] / ev_m; lm = rm - nm
        nm_rate = d["nm_m"] / max(1.0, d["al_m"])
        summary["overall"][k] = {
            "msgs": int(d["n_msgs"]),
            "per_recip": {"eval": int(d["ev_r"]), "real": rr, "null": nr, "lift": lr},
            "team_any1": {"eval": int(d["ev_m"]), "real": rm, "null": nm, "lift": lm, "nm5_conv": nm_rate},
        }
        print(
            f"{k:<22} {int(d['n_msgs']):7d} | {rr*100:12.2f}% {nr*100:6.2f}% {lr*100:+7.2f}pp | "
            f"{rm*100:12.2f}% {nm*100:6.2f}% {lm*100:+7.2f}pp | {nm_rate*100:5.1f}%"
        )

    print("\n=== 3. PER-MODEL CLEAN EXTERNAL-ONLY LIFT (DIRECT 1-to-1 vs GLOBAL Any-1 vs COELA Any-1) ===")
    print(f"{'Model':<10} | {'DIRECT_EXT (1-to-1)':>22} | {'GLOBAL_EXT (Any-1)':>22} | {'COELA_EXT (Any-1)':>22}")
    for m in sorted(agg_model.keys()):
        summary["by_model"][m] = {}
        parts = []
        for k, mode in [("DIRECT__EXT_ONLY", "r"), ("GLOBAL__EXT_ONLY", "m"), ("COELA_BCAST__EXT_ONLY", "m")]:
            d = agg_model[m][k]
            ev = d["ev_r"] if mode == "r" else d["ev_m"]
            al = d["al_r"] if mode == "r" else d["al_m"]
            nu = d["null_r"] if mode == "r" else d["null_m"]
            if ev > 0:
                real_p, null_p, lift_p = al / ev, nu / ev, (al - nu) / ev
                summary["by_model"][m][k] = {"eval": int(ev), "real": real_p, "null": null_p, "lift": lift_p}
                parts.append(f"{real_p*100:5.1f}% ({lift_p*100:+5.2f}pp)")
            else:
                parts.append(f"{'N/A':>18}")
        print(f"{m:<10} | {parts[0]:>22} | {parts[1]:>22} | {parts[2]:>22}")

    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
