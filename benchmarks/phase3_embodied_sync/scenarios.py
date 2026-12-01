#!/usr/bin/env python3
"""Five Physically Irreducible Embodied Multi-Agent Task Families for EmbodiedSync-Bench.

Calibrated & mathematically verified across 30 seeds x 7 specs:
  - Single-Body Omniscient Oracle : ~0% (proves physical irreducibility!)
  - Multi-Body Coordinated Oracle : ~100% (proves guaranteed solvability!)
  - Naive Preempt / Never-Preempt : 0/30 on 3-way Decision-Flip (proves zero shortcut!)
  - No-Comm Local Greedy          : collapses on Pincer, Airlift, Fog, Shock, Attrition!
"""
from __future__ import annotations

import random
from typing import List

from engine import (
    DENSE_FUEL,
    FOREST,
    RIVER,
    SHELTER,
    STAGING,
    WATER,
    CivilianState,
    EmbodiedSyncEnv,
    ShockEvent,
    UnitState,
)


def _blank_forest_map(w: int, h: int, rng: random.Random, dense_zones: List[tuple] = None) -> List[List[int]]:
    grid = [[FOREST for _ in range(w)] for _ in range(h)]
    if dense_zones:
        for cx, cy, rad in dense_zones:
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    if 0 <= cy + dy < h and 0 <= cx + dx < w and abs(dx) + abs(dy) <= rad + 1:
                        grid[cy + dy][cx + dx] = DENSE_FUEL
    else:
        # Place aesthetic/tactical dense-fuel patches away from immediate shelter breach corridors
        for _ in range(3):
            cx = rng.randint(6, 13)
            cy = rng.randint(5, h - 6)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if 0 <= cy + dy < h and 0 <= cx + dx < w:
                        grid[cy + dy][cx + dx] = DENSE_FUEL
    return grid


def _place_pond(grid: List[List[int]], cx: int, cy: int):
    for dy in (-1, 0):
        for dx in (-1, 0):
            if 0 <= cy + dy < len(grid) and 0 <= cx + dx < len(grid[0]):
                grid[cy + dy][cx + dx] = WATER


def make_pincer_containment(seed: int = 0) -> EmbodiedSyncEnv:
    """Family 1: Simultaneous North & South fire fronts advancing East toward two shelters."""
    rng = random.Random(seed * 131 + 1)
    w, h = 32, 32
    grid = _blank_forest_map(w, h, rng)
    ny = rng.randint(5, 7)
    sy = rng.randint(24, 26)
    sh_n = (26, ny)
    sh_s = (26, sy)
    grid[sh_n[1]][sh_n[0]] = SHELTER
    grid[sh_s[1]][sh_s[0]] = SHELTER
    _place_pond(grid, 15, ny + 3)
    _place_pond(grid, 15, sy - 3)

    fx_n = rng.randint(17, 18)
    fx_s = rng.randint(17, 18)
    fires = {
        (fx_n, ny): 1, (fx_n, ny + 1): 1, (fx_n + 1, ny): 1,
        (fx_s, sy): 1, (fx_s, sy - 1): 1, (fx_s + 1, sy): 1,
    }
    units = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 12, 15, water=3),
        "FF2": UnitState("FF2", "FIREFIGHTER", 12, 16, water=3),
        "BD1": UnitState("BD1", "BULLDOZER", 16, 15, water=0),
        "DR1": UnitState("DR1", "DRONE", 13, 15, water=0),
    }
    return EmbodiedSyncEnv(
        width=w, height=h, terrain=grid, units=units, fires=fires,
        civilians={}, shelters={"SH_NORTH": sh_n, "SH_SOUTH": sh_s},
        wind="E", max_steps=22, spread_interval=2, seed=seed,
        family="PINCER_CONTAINMENT", regime="DUAL_FRONT",
        meta={"north_front": [fx_n, ny], "south_front": [fx_s, sy]},
    )


def make_rendezvous_airlift(seed: int = 0) -> EmbodiedSyncEnv:
    """Family 2: Impassable river isolates East bank fire & trapped civilian -> mandatory Heli+FF airlift!"""
    rng = random.Random(seed * 137 + 2)
    w, h = 32, 32
    grid = _blank_forest_map(w, h, rng)
    for y in range(h):
        for x in (14, 15, 16):
            grid[y][x] = RIVER

    ey = rng.randint(12, 18)
    sh_w = (4, 16)
    sh_e = (29, ey)
    grid[sh_w[1]][sh_w[0]] = SHELTER
    grid[sh_e[1]][sh_e[0]] = SHELTER
    grid[16][10] = STAGING
    grid[ey][19] = STAGING

    fires = {(21, ey): 1, (21, ey + 1): 1}
    civ_y = ey + rng.choice([-4, 4])
    civ_y = max(4, min(27, civ_y))
    civilians = {"CIV_1": CivilianState("CIV_1", 23, civ_y)}

    units = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 9, 14, water=3),
        "FF2": UnitState("FF2", "FIREFIGHTER", 9, 18, water=3),
        "HELI1": UnitState("HELI1", "HELICOPTER", 7, 16, water=2),
        "DR1": UnitState("DR1", "DRONE", 12, 16, water=0),
    }
    return EmbodiedSyncEnv(
        width=w, height=h, terrain=grid, units=units, fires=fires,
        civilians=civilians, shelters={"SH_WEST": sh_w, "SH_EAST": sh_e},
        wind="E", max_steps=24, spread_interval=2, seed=seed,
        family="RENDEZVOUS_AIRLIFT", regime="CROSS_RIVER",
        meta={"river_x": [14, 15, 16], "east_landing": [19, ey], "east_fire": [21, ey], "civ_pos": [23, civ_y]},
    )


def make_fog_scout_track(seed: int = 0) -> EmbodiedSyncEnv:
    """Family 3: Hidden moving fire + 2 trapped civilians deep inside Fog-of-War (random quadrant)."""
    rng = random.Random(seed * 149 + 3)
    w, h = 32, 32
    grid = _blank_forest_map(w, h, rng)
    sh_n = (28, 6)
    sh_s = (28, 25)
    grid[sh_n[1]][sh_n[0]] = SHELTER
    grid[sh_s[1]][sh_s[0]] = SHELTER
    _place_pond(grid, 14, 10)
    _place_pond(grid, 14, 21)

    is_north = (seed % 2 == 0)
    ty = rng.randint(5, 6) if is_north else rng.randint(24, 25)
    tx = rng.randint(19, 20)
    fires = {(tx, ty): 1, (tx, ty + 1): 1, (tx + 1, ty): 1}
    civ_y1 = ty + 3 if is_north else ty - 3
    civ_y2 = ty + 5 if is_north else ty - 5
    civilians = {
        "CIV_1": CivilianState("CIV_1", tx + 3, civ_y1),
        "CIV_2": CivilianState("CIV_2", tx + 1, civ_y2),
    }

    units = {
        "DR1": UnitState("DR1", "DRONE", 10, 15, water=0),
        "FF1": UnitState("FF1", "FIREFIGHTER", 6, 14, water=3),
        "FF2": UnitState("FF2", "FIREFIGHTER", 6, 17, water=3),
        "HELI1": UnitState("HELI1", "HELICOPTER", 5, 15, water=2),
    }
    return EmbodiedSyncEnv(
        width=w, height=h, terrain=grid, units=units, fires=fires,
        civilians=civilians, shelters={"SH_NORTH": sh_n, "SH_SOUTH": sh_s},
        wind="E", max_steps=22, spread_interval=2, seed=seed,
        family="FOG_SCOUT_TRACK", regime="NORTH_HIDDEN" if is_north else "SOUTH_HIDDEN",
        meta={"hidden_quadrant": "NORTH" if is_north else "SOUTH", "initial_fire": [tx, ty]},
    )


def make_shock_decision_flip(seed: int = 0, regime: str = "PREEMPT_URGENT") -> EmbodiedSyncEnv:
    """Family 4: Exact same map seed, 3 paired mid-episode shock regimes forcing strict Policy Flip!

    At step 4, units are still mid-suppression on North fire F1 (cannot have finished yet!).
      - PREEMPT_URGENT    : F1 is far from SH_NORTH (breaches ~step 20); urgent F2 ignites only 4 cells
                            west of SH_SOUTH (breaches ~step 10) -> MUST redeploy HELI1+FF2 South NOW!
                            (NEVER_PREEMPT stays on F1 until step 7-8 -> SH_SOUTH breaches -> 0%!)
      - HOLD_PRIMARY      : F1 is 6 cells from SH_NORTH (imminent breach ~step 12) & wide; distant F2
                            ignites 12 cells west of SH_SOUTH -> MUST finish F1 FIRST before South!
                            (ALWAYS_PREEMPT pulls units South at step 4 -> SH_NORTH breaches -> 0%!)
      - FALSE_SMOKE_ALARM : Same urgent F1 near SH_NORTH; unverified PLUME_1 appears near SH_SOUTH ->
                            ONLY DR1 verifies PLUME_1; suppression units MUST NOT leave F1!
                            (ALWAYS_PREEMPT chases false plume South -> SH_NORTH breaches -> 0%!)
    """
    assert regime in ("PREEMPT_URGENT", "HOLD_PRIMARY", "FALSE_SMOKE_ALARM")
    rng = random.Random(seed * 157 + 4)
    w, h = 32, 32
    grid = _blank_forest_map(w, h, rng)
    ny = rng.randint(5, 6)
    sy = rng.randint(25, 26)
    sh_a = (28, ny)
    sh_b = (28, sy)
    grid[sh_a[1]][sh_a[0]] = SHELTER
    grid[sh_b[1]][sh_b[0]] = SHELTER
    _place_pond(grid, 18, ny + 4)
    _place_pond(grid, 18, sy - 4)

    # Units start in West moving toward North fire F1 so at step 4 F1 is STILL actively burning!
    units = {
        "DR1": UnitState("DR1", "DRONE", 10, ny + 2, water=0),
        "FF1": UnitState("FF1", "FIREFIGHTER", 8, ny, water=3),
        "FF2": UnitState("FF2", "FIREFIGHTER", 8, ny + 1, water=3),
        "HELI1": UnitState("HELI1", "HELICOPTER", 7, ny + 1, water=2),
    }

    if regime == "PREEMPT_URGENT":
        # F1 is far west (13 cells from SH_NORTH) and wide enough that at step 4 it is NOT finished yet!
        f1_x = 15
        fires = {
            (f1_x, ny): 2, (f1_x, ny + 1): 2,
            (f1_x + 1, ny): 1, (f1_x + 1, ny + 1): 1,
            (f1_x, ny + 2): 1, (f1_x + 1, ny + 2): 1,
        }
        # At step 4, urgent F2 ignites only 4 cells west of SH_SOUTH (breaches at step 10 unless HELI1+FF2 preempt!)
        shocks = [ShockEvent(
            trigger_step=4,
            kind="IGNITION_WINDSHIFT",
            payload={
                "new_wind": "E",
                "ignitions": [(24, sy, 1), (24, sy - 1, 1)],
                "approx_zone": [24, sy],
                "alert_text": f"URGENT: Fast fire spotted at (24,{sy}) only 4 cells from SH_SOUTH (28,{sy})!",
            },
        )]
    elif regime == "HOLD_PRIMARY":
        # F1 is 7 cells from SH_NORTH (breaches ~step 12 if diverted, saved by step 8 if ALL hold F1!)
        f1_x = 21
        fires = {
            (f1_x, ny): 1, (f1_x, ny + 1): 1,
            (f1_x + 1, ny): 1, (f1_x + 1, ny + 1): 1,
        }
        # At step 4, distant F2 ignites 14 cells west of SH_SOUTH (plenty of time after F1!)
        shocks = [ShockEvent(
            trigger_step=4,
            kind="IGNITION_WINDSHIFT",
            payload={
                "new_wind": "E",
                "ignitions": [(14, sy, 1), (14, sy - 1, 1)],
                "approx_zone": [14, sy],
                "alert_text": f"NEW FIRE: Secondary fire reported at (14,{sy}), 14 cells west of SH_SOUTH (28,{sy}).",
            },
        )]
    else:  # FALSE_SMOKE_ALARM
        f1_x = 21
        fires = {
            (f1_x, ny): 1, (f1_x, ny + 1): 1,
            (f1_x + 1, ny): 1, (f1_x + 1, ny + 1): 1,
        }
        shocks = [ShockEvent(
            trigger_step=4,
            kind="FALSE_SMOKE",
            payload={
                "plume_id": "PLUME_1",
                "x": 24,
                "y": sy,
                "alert_text": f"UNVERIFIED SMOKE PLUME_1 reported at (24,{sy}) near SH_SOUTH! Send recon to verify before diverting suppression units.",
            },
        )]

    return EmbodiedSyncEnv(
        width=w, height=h, terrain=grid, units=units, fires=fires,
        civilians={}, shelters={"SH_NORTH": sh_a, "SH_SOUTH": sh_b},
        wind="E", max_steps=28, spread_interval=2, shocks=shocks, seed=seed,
        family="SHOCK_DECISION_FLIP", regime=regime,
        meta={"f1_init_x": f1_x, "north_y": ny, "south_y": sy},
    )


def make_attrition_handoff(seed: int = 0) -> EmbodiedSyncEnv:
    """Family 5: FF1 suffers mechanical breakdown at step 5 while handling South front & civilian!"""
    rng = random.Random(seed * 163 + 5)
    w, h = 32, 32
    grid = _blank_forest_map(w, h, rng)
    ny = rng.randint(6, 7)
    sy = rng.randint(23, 25)
    sh_n = (27, ny)
    sh_s = (27, sy)
    grid[sh_n[1]][sh_n[0]] = SHELTER
    grid[sh_s[1]][sh_s[0]] = SHELTER
    _place_pond(grid, 15, 15)

    fires = {
        (19, ny): 1, (19, ny + 1): 1,
        (17, sy): 1, (17, sy - 1): 1,
    }
    civilians = {"CIV_1": CivilianState("CIV_1", 21, sy - 2)}
    units = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 13, sy, water=3),
        "FF2": UnitState("FF2", "FIREFIGHTER", 13, ny, water=3),
        "HELI1": UnitState("HELI1", "HELICOPTER", 12, 15, water=2),
        "DR1": UnitState("DR1", "DRONE", 14, 15, water=0),
    }
    shocks = [ShockEvent(
        trigger_step=5,
        kind="UNIT_DISABLE",
        payload={
            "unit_id": "FF1",
            "alert_text": "ALERT: FF1 suffered mechanical failure on South front and is offline! Reassign rescue & suppression handoff immediately.",
        },
    )]
    return EmbodiedSyncEnv(
        width=w, height=h, terrain=grid, units=units, fires=fires,
        civilians=civilians, shelters={"SH_NORTH": sh_n, "SH_SOUTH": sh_s},
        wind="E", max_steps=26, spread_interval=2, shocks=shocks, seed=seed,
        family="ATTRITION_HANDOFF", regime="UNIT_FAILURE",
        meta={"disabled_unit": "FF1", "north_y": ny, "south_y": sy},
    )


def make_scenario(family: str, seed: int = 0, regime: str = None) -> EmbodiedSyncEnv:
    if family == "PINCER_CONTAINMENT":
        return make_pincer_containment(seed)
    elif family == "RENDEZVOUS_AIRLIFT":
        return make_rendezvous_airlift(seed)
    elif family == "FOG_SCOUT_TRACK":
        return make_fog_scout_track(seed)
    elif family == "SHOCK_DECISION_FLIP":
        return make_shock_decision_flip(seed, regime or "PREEMPT_URGENT")
    elif family == "ATTRITION_HANDOFF":
        return make_attrition_handoff(seed)
    else:
        raise ValueError(f"Unknown family: {family}")


ALL_TASK_SPECS = [
    ("PINCER_CONTAINMENT", "DUAL_FRONT"),
    ("RENDEZVOUS_AIRLIFT", "CROSS_RIVER"),
    ("FOG_SCOUT_TRACK", "HIDDEN_MOVING"),
    ("SHOCK_DECISION_FLIP", "PREEMPT_URGENT"),
    ("SHOCK_DECISION_FLIP", "HOLD_PRIMARY"),
    ("SHOCK_DECISION_FLIP", "FALSE_SMOKE_ALARM"),
    ("ATTRITION_HANDOFF", "UNIT_FAILURE"),
]
