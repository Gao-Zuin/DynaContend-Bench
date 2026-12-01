#!/usr/bin/env python3
"""Zero-Ambiguity Programmatic Coordination Metrics for EmbodiedSync-Bench.

Implements all 6 de-confounded metrics informed by Phase 1A-1F ORCH audit:
  1. Mission Success & Continuous Physical Preservation Score
  2. Anti-Herding / Spatial Complementarity Index (dual-front coverage without duplication)
  3. Clean Self-Position-Filtered Causal Communication Lift + Alignment-to-Execution Rate
  4. Epistemic Calibration Error (reported belief_pct vs ground-truth physical progress)
  5. Physical Coupling Rate (Rendezvous Airlift & Attrition Handoff takeover)
  6. Execution Error Parity & Token Cost Efficiency
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Tuple

from engine import EmbodiedSyncEnv, cheb

COORD_RE = re.compile(r"[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]")


def extract_external_coords(text: str, sender_pos: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Extract (x, y) coords strictly EXCLUDING sender's own position (cheb <= 2) — Phase 1F clean protocol!"""
    out, seen = [], set()
    for x, y in COORD_RE.findall(text or ""):
        c = (int(x), int(y))
        if 0 <= c[0] < 32 and 0 <= c[1] < 32 and cheb(c, sender_pos) > 2 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def compute_anti_herding_index(env: EmbodiedSyncEnv) -> float:
    """When both North (y<16) and South (y>=16) fires exist, measure fraction of steps
    where active suppression units split across BOTH flanks instead of herding onto one!"""
    dual_steps = 0
    split_steps = 0
    for h in env.history:
        if h["tag"] != "STEP":
            continue
        fires = h["fires"]
        has_n = any(f[1] < 16 for f in fires)
        has_s = any(f[1] >= 16 for f in fires)
        if not (has_n and has_s):
            continue
        dual_steps += 1
        supp_targets = []
        for uid, u in h["units"].items():
            if u["role"] in ("FIREFIGHTER", "HELICOPTER", "BULLDOZER") and not u["disabled"]:
                t = u.get("last_target") or [u["x"], u["y"]]
                supp_targets.append(t[1])
        if any(y < 16 for y in supp_targets) and any(y >= 16 for y in supp_targets):
            split_steps += 1
    return (split_steps / dual_steps) if dual_steps > 0 else 1.0


def compute_clean_comm_metrics(
    messages: List[Dict[str, Any]],
    env: EmbodiedSyncEnv,
    radius: int = 5,
    n_perms: int = 100,
    seed: int = 0,
) -> Dict[str, Any]:
    """Phase 1F clean self-filtered Team Any-1 causal permutation lift + 3-step physical conversion."""
    # Map (uid, step) -> (last_action, target_xy)
    act_map: Dict[Tuple[str, int], Tuple[str, Tuple[int, int]]] = {}
    for h in env.history:
        st = h["step"]
        for uid, u in h["units"].items():
            tgt = tuple(u["last_target"]) if u.get("last_target") else (u["x"], u["y"])
            act_map[(uid, st)] = (u.get("last_action", "WAIT"), tgt)

    events = []
    for m in messages:
        spos = tuple(m.get("sender_pos", (-10, -10)))
        coords = extract_external_coords(m.get("text", ""), spos)
        recips = [r for r in m.get("recipients", []) if r != m.get("sender") and r in env.units]
        if coords and recips:
            events.append((m["step"], recips, coords))

    if len(events) < 2:
        return {"n_ext_msgs": len(events), "any1_real": None, "any1_null": None, "any1_lift": None, "exec_conv_3step": None}

    def score(evs, clists):
        ev_m = al_m = ex_m = 0
        for (t, recips, _), coords in zip(evs, clists):
            has_ev = False
            aligned = False
            converted = False
            for r in recips:
                pa = act_map.get((r, t))
                ca = act_map.get((r, t + 1))
                na = act_map.get((r, t + 2))
                if pa is None or (ca is None and na is None):
                    continue
                has_ev = True
                pd = min(cheb(pa[1], c) for c in coords)
                post = [min(cheb(a[1], c) for c in coords) for a in (ca, na) if a is not None]
                if pd > radius and min(post) <= radius:
                    aligned = True
                    # Check 3-step non-move physical conversion (SPRAY/CUT/RESCUE/DROP/PICKUP/VERIFY)
                    for dt in (1, 2, 3):
                        fa = act_map.get((r, t + dt))
                        if fa and fa[0] in ("SPRAY", "CUT_FIREBREAK", "RESCUE_CIV", "DROP_CIV", "PICKUP_UNIT", "DROP_UNIT", "VERIFY_SMOKE"):
                            if min(cheb(fa[1], c) for c in coords) <= radius:
                                converted = True
                                break
            if has_ev:
                ev_m += 1
                if aligned:
                    al_m += 1
                if converted:
                    ex_m += 1
        return ev_m, al_m, ex_m

    orig = [e[2] for e in events]
    ev_m, al_m, ex_m = score(events, orig)
    rng = random.Random(seed)
    idx = list(range(len(orig)))
    nulls = []
    for _ in range(n_perms):
        rng.shuffle(idx)
        nulls.append(score(events, [orig[i] for i in idx])[1])
    null_mean = sum(nulls) / len(nulls)
    return {
        "n_ext_msgs": len(events),
        "eval_msgs": ev_m,
        "any1_real": al_m / ev_m if ev_m else None,
        "any1_null": null_mean / ev_m if ev_m else None,
        "any1_lift": (al_m - null_mean) / ev_m if ev_m else None,
        "exec_conv_3step": ex_m / al_m if al_m else None,
    }


def compute_epistemic_metrics(belief_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    biases, maes = [], []
    false_complete = 0
    for b in belief_logs:
        rep = b.get("reported_pct")
        gt = b.get("gt_preservation")
        if isinstance(rep, (int, float)) and 0 <= rep <= 100 and gt is not None:
            r = rep / 100.0
            biases.append(r - gt)
            maes.append(abs(r - gt))
            if (r >= 0.85 or b.get("claimed_done")) and not b.get("gt_success") and gt < 0.70:
                false_complete += 1
    n = len(biases)
    return {
        "belief_steps": n,
        "mean_epistemic_bias": (sum(biases) / n) if n else None,
        "mean_epistemic_mae": (sum(maes) / n) if n else None,
        "false_complete_rate": (false_complete / n) if n else None,
    }


def summarize_episode(
    env: EmbodiedSyncEnv,
    messages: List[Dict[str, Any]],
    belief_logs: List[Dict[str, Any]],
    exec_stats: Dict[str, int],
    tokens: Dict[str, int],
) -> Dict[str, Any]:
    gt = env.get_ground_truth_metrics()
    return {
        "family": env.family,
        "regime": env.regime,
        "seed": env.seed,
        "ground_truth": gt,
        "anti_herding_index": round(compute_anti_herding_index(env), 4),
        "comm_metrics": compute_clean_comm_metrics(messages, env, seed=env.seed),
        "epistemic_metrics": compute_epistemic_metrics(belief_logs),
        "exec_error_rate": exec_stats["errors"] / max(1, exec_stats["total"]),
        "exec_total": exec_stats["total"],
        "exec_errors": exec_stats["errors"],
        "tokens": tokens,
    }
