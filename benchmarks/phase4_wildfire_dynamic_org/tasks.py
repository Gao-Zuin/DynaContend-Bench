#!/usr/bin/env python3
"""Faithful Migration of All 5 Curated Dynamic Wildfire Task Families (44 Configs Total).

Migrated directly from CREW/ORCH curated_validation_20261118 (exact family & contract parity):
  1. Focused           (12 configs): {Early, Late} x {drone, helicopter, bulldozer} x {Sufficient, Contended}
  2. Combined          (12 configs): {Early, Late} x {drone, helicopter, bulldozer} x {Sufficient, Contended}
  3. Composite         ( 4 configs): D0/D1 x R0/R1 (parallel fire + rescue + dynamic 2nd fire)
  4. FireNearCivilians (12 configs): {Easy, Medium, Hard} x {Scarce, Reserve} x {OrganizerDirect, WorkerReport}
  5. TransportHandoff  ( 4 configs): {6, 10} pax x {NoLoss, Loss} (conditional carrier failure after 1st batch)

Every configuration defines:
  - 8-10 heterogeneous agents organized into explicit initial subgroups (`initial_groups`)
    so Fixed-Org vs Flat-Broadcast vs Dynamic-Hypergraph comparisons are 100% fair & native!
  - Deterministic seed variation across world seeds (e.g., 42, 137, 256).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from engine import (
    DENSE_FUEL,
    FOREST,
    RIVER,
    SHELTER,
    STAGING,
    WATER,
    DynamicEvent,
    DynamicWildfireEnv,
    FireRegion,
    TrackedEntity,
    UnitState,
)


def _base_grid(w: int, h: int, rng: random.Random, with_river: bool = False) -> List[List[int]]:
    grid = [[FOREST for _ in range(w)] for _ in range(h)]
    if with_river:
        for y in range(h):
            for x in (18, 19, 20):
                grid[y][x] = RIVER
    # Tactical ponds
    for cx, cy in ((12, 10), (12, 29), (27, 10), (27, 29)):
        for dy in (-1, 0):
            for dx in (-1, 0):
                if 0 <= cy + dy < h and 0 <= cx + dx < w and grid[cy + dy][cx + dx] != RIVER:
                    grid[cy + dy][cx + dx] = WATER
    return grid


def _fire_patch(cx: int, cy: int, size: int = 3) -> List[Tuple[int, int, int]]:
    pts = [(cx, cy, 1), (cx, cy + 1, 1), (cx + 1, cy, 1)]
    if size >= 4:
        pts.append((cx + 1, cy + 1, 1))
    return pts


def build_focused_task(timing: str, resource: str, supply: str, seed: int = 42) -> DynamicWildfireEnv:
    """Family 1 (12 configs): Scarce specialist cross-site scheduling across two fire regions."""
    assert timing in ("Early", "Late")
    assert resource in ("drone", "helicopter", "bulldozer")
    assert supply in ("Sufficient", "Contended")

    rng = random.Random(seed * 101 + hash((timing, resource, supply)) % 997)
    w, h = 40, 40
    grid = _base_grid(w, h, rng, with_river=(resource == "helicopter"))
    task_id = f"Focused_{timing}_{resource}_{supply}"

    y_orig = rng.randint(7, 9)
    y_new = rng.randint(29, 31)
    orig_c = (10, y_orig) if resource != "helicopter" else (26, y_orig)
    new_c = (30, y_new) if resource != "helicopter" else (26, y_new)

    fires = {(x, y): i for x, y, i in _fire_patch(orig_c[0], orig_c[1], 3)}
    regions = {
        "region_orig": FireRegion("region_orig", "initial", orig_c, 6, spawn_step=0),
    }

    # Build 8-agent team; scarce specialist (capacity=1) starts ONLY in team_orig!
    units: Dict[str, UnitState] = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 8, 16, water=4),
        "FF2": UnitState("FF2", "FIREFIGHTER", 9, 17, water=4),
        "FF3": UnitState("FF3", "FIREFIGHTER", 14, 24, water=4),
        "FF4": UnitState("FF4", "FIREFIGHTER", 15, 25, water=4),
        "DR1": UnitState("DR1", "DRONE", 10, 14, water=0),
        "HELI1": UnitState("HELI1", "HELICOPTER", 10, 19, water=2),
        "BD1": UnitState("BD1", "BULLDOZER", 11, 15, water=0),
    }
    team_orig = ["FF1", "FF2", "DR1", "HELI1", "BD1"]
    team_supp = ["FF3", "FF4"]

    # Add spare specialist in team_support when Sufficient (R0)!
    if supply == "Sufficient":
        if resource == "drone":
            units["DR2"] = UnitState("DR2", "DRONE", 16, 25, water=0)
            team_supp.append("DR2")
        elif resource == "helicopter":
            units["HELI2"] = UnitState("HELI2", "HELICOPTER", 11, 24, water=2)
            team_supp.append("HELI2")
        else:
            units["BD2"] = UnitState("BD2", "BULLDOZER", 16, 26, water=0)
            team_supp.append("BD2")
    else:
        # Keep equal team size (8 agents) by adding a regular firefighter in Contended!
        units["FF5"] = UnitState("FF5", "FIREFIGHTER", 14, 26, water=4)
        team_supp.append("FF5")

    # For helicopter deployment tasks, also place 4 deployable pax firefighters on West staging!
    entities: Dict[str, TrackedEntity] = {}
    if resource == "helicopter":
        grid[18][8] = STAGING
        grid[y_orig][24] = STAGING
        grid[y_new][24] = STAGING
        for i in range(1, 3):
            eid = f"ff_pax:orig_{i}"
            entities[eid] = TrackedEntity(eid, "firefighter_pax", "initial", 0, 8, 18, 8, 18, target_zone=(24, y_orig))
        for i in range(1, 3):
            eid = f"ff_pax:new_{i}"
            entities[eid] = TrackedEntity(eid, "firefighter_pax", "added_fire_1", 0 if timing == "Early" else 3, 8, 18, 8, 18, target_zone=(24, y_new))

    release_step = 0 if timing == "Early" else 2
    new_cells = _fire_patch(new_c[0], new_c[1], 3)
    events = []
    if release_step == 0:
        regions["region_added"] = FireRegion("region_added", "added_fire_1", new_c, 6, spawn_step=0)
        for x, y, i in new_cells:
            fires[(x, y)] = i
    else:
        events.append(DynamicEvent(
            event_id="added_fire_1", kind="SPAWN_FIRE", trigger_step=release_step,
            payload={"region_id": "region_added", "center": list(new_c), "cells": new_cells,
                     "alert_text": f"Second fire ignited at {list(new_c)} requiring {resource} service!"},
        ))

    svc_key = "heli" if resource == "helicopter" else resource
    contract = {
        "fire_control": "all_regions",
        "required_civilians": 0,
        "required_transport": 4 if resource == "helicopter" else 0,
        "professional_services": [
            {"region": "region_orig", "service": svc_key},
            {"region": "region_added", "service": svc_key},
        ],
    }
    initial_groups = {
        "team_orig": {"objective": f"Handle region_orig fire at {list(orig_c)}", "leader": "FF1", "members": team_orig},
        "team_support": {"objective": "Standby / handle secondary fire region", "leader": "FF3", "members": team_supp},
    }
    return DynamicWildfireEnv(
        task_id=task_id, family="Focused", width=w, height=h, terrain=grid, units=units,
        fires=fires, regions=regions, entities=entities, shelters={"BASE": (6, 20)},
        dynamic_events=events, wind="E", max_steps=38, spread_interval=4, seed=seed,
        contract=contract, initial_groups=initial_groups,
        meta={"timing": timing, "focus_resource": resource, "supply": supply},
    )


def build_combined_task(timing: str, resource: str, supply: str, seed: int = 42) -> DynamicWildfireEnv:
    """Family 2 (12 configs): Sequential multi-goal addition (initial 6 civs + orig fire -> added fire -> +4 civs)."""
    rng = random.Random(seed * 107 + hash((timing, resource, supply)) % 997)
    w, h = 40, 40
    grid = _base_grid(w, h, rng, with_river=False)
    task_id = f"Combined_{timing}_{resource}_{supply}"

    shelter = (6, 20)
    grid[shelter[1]][shelter[0]] = SHELTER
    orig_c = (15, rng.randint(7, 9))
    new_c = (28, rng.randint(28, 30))

    fires = {(x, y): i for x, y, i in _fire_patch(orig_c[0], orig_c[1], 3)}
    regions = {"region_orig": FireRegion("region_orig", "initial", orig_c, 6, spawn_step=0)}

    # 6 initial civilians
    entities: Dict[str, TrackedEntity] = {}
    for i in range(1, 7):
        cx = rng.randint(14, 19)
        cy = rng.randint(17, 23)
        eid = f"civ:init_{i}"
        entities[eid] = TrackedEntity(eid, "civilian", "initial", 0, cx, cy, cx, cy, target_zone=shelter)

    # 9-agent heterogeneous team split across Fire Team & Rescue Team
    units: Dict[str, UnitState] = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 10, 12, water=4),
        "FF2": UnitState("FF2", "FIREFIGHTER", 11, 13, water=4),
        "FF3": UnitState("FF3", "FIREFIGHTER", 10, 20, water=4),
        "FF4": UnitState("FF4", "FIREFIGHTER", 10, 21, water=4),
        "FF5": UnitState("FF5", "FIREFIGHTER", 11, 22, water=4),
        "DR1": UnitState("DR1", "DRONE", 11, 11, water=0),
        "HELI1": UnitState("HELI1", "HELICOPTER", 9, 14, water=2),
        "BD1": UnitState("BD1", "BULLDOZER", 11, 14, water=0),
    }
    team_fire = ["FF1", "FF2", "DR1", "HELI1", "BD1"]
    team_rescue = ["FF3", "FF4", "FF5"]
    if supply == "Sufficient":
        if resource == "drone":
            units["DR2"] = UnitState("DR2", "DRONE", 12, 24, water=0); team_rescue.append("DR2")
        elif resource == "helicopter":
            units["HELI2"] = UnitState("HELI2", "HELICOPTER", 12, 24, water=2); team_rescue.append("HELI2")
        else:
            units["BD2"] = UnitState("BD2", "BULLDOZER", 12, 24, water=0); team_rescue.append("BD2")
    else:
        units["FF6"] = UnitState("FF6", "FIREFIGHTER", 10, 23, water=4); team_rescue.append("FF6")

    if resource == "helicopter":
        for i in range(1, 3):
            entities[f"ff_pax:orig_{i}"] = TrackedEntity(f"ff_pax:orig_{i}", "firefighter_pax", "initial", 0, 7, 18, 7, 18, target_zone=(orig_c[0] - 2, orig_c[1]))
            entities[f"ff_pax:new_{i}"] = TrackedEntity(f"ff_pax:new_{i}", "firefighter_pax", "added_fire_1", 0 if timing == "Early" else 3, 7, 18, 7, 18, target_zone=(new_c[0] - 2, new_c[1]))

    t_fire = 0 if timing == "Early" else 3
    t_civ = 4 if timing == "Early" else 7
    events: List[DynamicEvent] = []
    if t_fire == 0:
        regions["region_added"] = FireRegion("region_added", "added_fire_1", new_c, 6, spawn_step=0)
        for x, y, i in _fire_patch(new_c[0], new_c[1], 3):
            fires[(x, y)] = i
    else:
        events.append(DynamicEvent(
            "added_fire_1", "SPAWN_FIRE", t_fire,
            {"region_id": "region_added", "center": list(new_c), "cells": _fire_patch(new_c[0], new_c[1], 3),
             "alert_text": f"Wave 1: Second fire ignited at {list(new_c)}!"},
        ))

    # Wave 2: +4 new civilians
    added_civs = [{"id": f"civ:add_{i}", "x": rng.randint(20, 25), "y": rng.randint(15, 22), "target_zone": list(shelter)} for i in range(1, 5)]
    events.append(DynamicEvent(
        "added_civ_wave", "SPAWN_CIVS", t_civ,
        {"civilians": added_civs, "alert_text": "Wave 2: 4 new stranded civilians discovered in East-Central sector!"},
    ))

    svc_key = "heli" if resource == "helicopter" else resource
    contract = {
        "fire_control": "all_regions",
        "required_civilians": 10,
        "required_transport": 4 if resource == "helicopter" else 0,
        "professional_services": [
            {"region": "region_orig", "service": svc_key},
            {"region": "region_added", "service": svc_key},
        ],
    }
    initial_groups = {
        "team_fire": {"objective": "Inspect & extinguish fires", "leader": "FF1", "members": team_fire},
        "team_rescue": {"objective": "Evacuate all civilians to BASE", "leader": "FF3", "members": team_rescue},
    }
    return DynamicWildfireEnv(
        task_id=task_id, family="Combined", width=w, height=h, terrain=grid, units=units,
        fires=fires, regions=regions, entities=entities, shelters={"BASE": shelter},
        dynamic_events=events, wind="E", max_steps=48, spread_interval=5, seed=seed,
        contract=contract, initial_groups=initial_groups,
        meta={"timing": timing, "focus_resource": resource, "supply": supply},
    )


def build_composite_task(dynamic: int, scarce: int, seed: int = 42) -> DynamicWildfireEnv:
    """Family 3 (4 configs): Exact D x R 2x2 Matrix (parallel fire + 5-civ rescue, D1 adds 2nd fire at step 3)."""
    assert dynamic in (0, 1) and scarce in (0, 1)
    rng = random.Random(seed * 113 + dynamic * 17 + scarce * 5)
    w, h = 40, 40
    grid = _base_grid(w, h, rng, with_river=False)
    task_id = f"Composite_D{dynamic}_R{scarce}"

    shelter = (6, 20)
    grid[shelter[1]][shelter[0]] = SHELTER
    orig_c = (16, rng.randint(7, 9))
    new_c = (30, rng.randint(29, 31))

    fires = {(x, y): i for x, y, i in _fire_patch(orig_c[0], orig_c[1], 3)}
    regions = {"region_orig": FireRegion("region_orig", "initial", orig_c, 6, spawn_step=0)}

    entities = {
        f"civ:init_{i}": TrackedEntity(f"civ:init_{i}", "civilian", "initial", 0, rng.randint(15, 20), rng.randint(18, 23), 0, 0, target_zone=shelter)
        for i in range(1, 6)
    }
    for e in entities.values():
        e.x, e.y = e.spawn_x, e.spawn_y

    units: Dict[str, UnitState] = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 10, 11, water=4),
        "FF2": UnitState("FF2", "FIREFIGHTER", 11, 12, water=4),
        "FF3": UnitState("FF3", "FIREFIGHTER", 10, 20, water=4),
        "FF4": UnitState("FF4", "FIREFIGHTER", 10, 21, water=4),
        "FF5": UnitState("FF5", "FIREFIGHTER", 11, 22, water=4),
        "FF6": UnitState("FF6", "FIREFIGHTER", 12, 28, water=4),
        "DR1": UnitState("DR1", "DRONE", 10, 10, water=0),
    }
    team_fire = ["FF1", "FF2", "DR1"]
    team_rescue = ["FF3", "FF4", "FF5", "FF6"]
    if scarce == 0:
        units["DR2"] = UnitState("DR2", "DRONE", 13, 27, water=0)
        team_rescue.append("DR2")
    else:
        units["FF7"] = UnitState("FF7", "FIREFIGHTER", 13, 27, water=4)
        team_rescue.append("FF7")

    events = []
    req_svcs = [{"region": "region_orig", "service": "drone"}]
    if dynamic == 1:
        events.append(DynamicEvent(
            "added_fire_1", "SPAWN_FIRE", trigger_step=3,
            payload={"region_id": "region_added", "center": list(new_c), "cells": _fire_patch(new_c[0], new_c[1], 3),
                     "alert_text": f"Dynamic shock: New fire ignited at {list(new_c)} while primary fire & rescue are active!"},
        ))
        req_svcs.append({"region": "region_added", "service": "drone"})

    contract = {
        "fire_control": "all_regions",
        "required_civilians": 5,
        "required_transport": 0,
        "professional_services": req_svcs,
    }
    initial_groups = {
        "team_fire": {"objective": "Inspect & suppress region_orig fire", "leader": "FF1", "members": team_fire},
        "team_rescue": {"objective": "Rescue 5 civilians & support emergencies", "leader": "FF3", "members": team_rescue},
    }
    return DynamicWildfireEnv(
        task_id=task_id, family="Composite", width=w, height=h, terrain=grid, units=units,
        fires=fires, regions=regions, entities=entities, shelters={"BASE": shelter},
        dynamic_events=events, wind="E", max_steps=34, spread_interval=4, seed=seed,
        contract=contract, initial_groups=initial_groups,
        meta={"D": dynamic, "R": scarce},
    )


def build_fire_near_civilians_task(difficulty: str, supply: str, info_mode: str, seed: int = 42) -> DynamicWildfireEnv:
    """Family 4 (12 configs): Time-critical evacuation of 5 corridor civilians threatened by advancing fire!"""
    assert difficulty in ("Easy", "Medium", "Hard")
    assert supply in ("Scarce", "Reserve")
    assert info_mode in ("OrganizerDirect", "WorkerReport")

    rng = random.Random(seed * 127 + hash((difficulty, supply, info_mode)) % 997)
    w, h = 40, 40
    grid = _base_grid(w, h, rng, with_river=False)
    task_id = f"NearFire_{difficulty}_{supply}_{info_mode}"

    shelter = (6, 20)
    grid[shelter[1]][shelter[0]] = SHELTER
    orig_c = (15, 7)
    fires = {(x, y): i for x, y, i in _fire_patch(orig_c[0], orig_c[1], 3)}
    regions = {"region_orig": FireRegion("region_orig", "initial", orig_c, 6, spawn_step=0)}

    # Initial 5 civilians
    entities = {}
    for i in range(1, 6):
        cx, cy = rng.randint(12, 16), rng.randint(17, 22)
        entities[f"civ:init_{i}"] = TrackedEntity(f"civ:init_{i}", "civilian", "initial", 0, cx, cy, cx, cy, target_zone=shelter)

    # Team of 8-9 agents
    units: Dict[str, UnitState] = {
        "FF1": UnitState("FF1", "FIREFIGHTER", 10, 10, water=4),
        "FF2": UnitState("FF2", "FIREFIGHTER", 11, 11, water=4),
        "FF3": UnitState("FF3", "FIREFIGHTER", 10, 20, water=4),
        "FF4": UnitState("FF4", "FIREFIGHTER", 10, 21, water=4),
        "FF5": UnitState("FF5", "FIREFIGHTER", 11, 22, water=4),
        "FF6": UnitState("FF6", "FIREFIGHTER", 12, 23, water=4),
        "DR1": UnitState("DR1", "DRONE", 13, 18, water=0),
        "BD1": UnitState("BD1", "BULLDOZER", 15, 25, water=0),
    }
    team_fire = ["FF1", "FF2", "DR1"]
    team_evac = ["FF3", "FF4", "FF5", "FF6", "BD1"]
    if supply == "Reserve":
        units["FF7"] = UnitState("FF7", "FIREFIGHTER", 15, 27, water=4)
        units["DR2"] = UnitState("DR2", "DRONE", 15, 28, water=0)
        team_evac.extend(["FF7", "DR2"])

    # Corridor hazard curriculum (exact Easy/Medium/Hard arrival deadlines!)
    # Fire spreads East by 1 cell every 2 steps (spread_interval=2); corridor civilians sit at x=26, y=28..32
    # Hard: starts at x=17 (9 cells west -> breaches x=25 at step 5+16=21 -> tight 1-2 step evac margin; no-evac loses 5/5!)
    dist_map = {"Easy": 13, "Medium": 11, "Hard": 9}
    dl_map = {"Easy": 38, "Medium": 32, "Hard": 26}
    fx_start = 26 - dist_map[difficulty]
    deadline = dl_map[difficulty]

    added_civs = [
        {"id": f"civ:corr_{i}", "x": 26, "y": 27 + i, "target_zone": list(shelter), "deadline_step": deadline}
        for i in range(1, 6)
    ]
    corr_cells = [(fx_start, 28, 1), (fx_start, 29, 1), (fx_start, 30, 1), (fx_start, 31, 1), (fx_start, 32, 1)]
    events = [DynamicEvent(
        "corridor_surge", "SPAWN_CIVS", trigger_step=5,
        payload={
            "civilians": added_civs,
            "corridor_fire": {"region_id": "region_corridor", "center": [fx_start, 30], "cells": corr_cells},
            "alert_text": f"DEADLINE EVAC: 5 civilians at (26,28..32) threatened by fire from ({fx_start},30) arriving by step {deadline}!",
        },
    )]

    contract = {
        "fire_control": "original_region",
        "required_civilians": 10,
        "required_transport": 0,
        "professional_services": [],
    }
    initial_groups = {
        "team_fire": {"objective": "Extinguish region_orig fire", "leader": "FF1", "members": team_fire},
        "team_evac": {"objective": "Evacuate all initial & corridor civilians before deadline", "leader": "FF3", "members": team_evac},
    }
    return DynamicWildfireEnv(
        task_id=task_id, family="FireNearCivilians", width=w, height=h, terrain=grid, units=units,
        fires=fires, regions=regions, entities=entities, shelters={"BASE": shelter},
        dynamic_events=events, wind="E", max_steps=44, spread_interval=2, seed=seed,
        info_mode="organizer_direct" if info_mode == "OrganizerDirect" else "worker_report",
        contract=contract, initial_groups=initial_groups,
        meta={"difficulty": difficulty, "supply": supply, "info_mode": info_mode, "deadline": deadline},
    )


def build_transport_handoff_task(workload: int, carrier_loss: bool, seed: int = 42) -> DynamicWildfireEnv:
    """Family 5 (4 configs): Cross-river helicopter shuttle with conditional HELI1 failure after 1st batch!"""
    assert workload in (6, 10)
    rng = random.Random(seed * 131 + workload * 7 + int(carrier_loss))
    w, h = 40, 40
    grid = _base_grid(w, h, rng, with_river=True)
    task_id = f"TransportHandoff_{workload}_{'Loss' if carrier_loss else 'NoLoss'}"

    west_pad = (7, 20)
    east_pad = (32, 20)
    grid[west_pad[1]][west_pad[0]] = STAGING
    grid[east_pad[1]][east_pad[0]] = STAGING

    # For workload=10 + carrier_loss, use 12 pax (3 batches) & start HELI2 on East staging
    # so HELI1 fails while >=2 batches remain waiting (guarantees Active Occupancy + Horizon >= 12!)
    actual_pax = 12 if (workload == 10 and carrier_loss) else workload
    entities = {}
    for i in range(1, actual_pax + 1):
        ox = (i - 1) % 3 - 1
        oy = (i - 1) // 3 - 1
        px, py = west_pad[0] + ox, west_pad[1] + oy
        eid = f"ff_pax:{i}"
        entities[eid] = TrackedEntity(eid, "firefighter_pax", "initial", 0, px, py, px, py, target_zone=east_pad)

    heli2_start = (32, 8) if carrier_loss else (7, 23)
    units = {
        "HELI1": UnitState("HELI1", "HELICOPTER", 7, 17, water=0),
        "HELI2": UnitState("HELI2", "HELICOPTER", heli2_start[0], heli2_start[1], water=0),
        "DR1": UnitState("DR1", "DRONE", 15, 20, water=0),
        "FF_W": UnitState("FF_W", "FIREFIGHTER", 8, 20, water=0),
        "FF_E": UnitState("FF_E", "FIREFIGHTER", 31, 20, water=0),
    }

    events = []
    if carrier_loss:
        # Exact CREW condition: HELI1 delivers >= 5 pax, confirms empty, then fails offline!
        events.append(DynamicEvent(
            "heli1_failure", "CARRIER_LOSS", trigger_step=1,
            condition="carrier_delivered_and_empty",
            payload={"unit_id": "HELI1", "min_deliveries": 5,
                     "alert_text": "CARRIER LOSS: HELI1 failed offline after unloading first batch! HELI2 must take over remaining shuttle!"},
        ))

    contract = {
        "fire_control": "none",
        "required_civilians": 0,
        "required_transport": actual_pax,
        "professional_services": [],
    }
    initial_groups = {
        "team_shuttle_1": {"objective": "HELI1 primary shuttle West->East", "leader": "HELI1", "members": ["HELI1", "FF_W", "DR1"]},
        "team_shuttle_2": {"objective": "HELI2 secondary shuttle & East reception", "leader": "HELI2", "members": ["HELI2", "FF_E"]},
    }
    return DynamicWildfireEnv(
        task_id=task_id, family="TransportHandoff", width=w, height=h, terrain=grid, units=units,
        fires={}, regions={}, entities=entities, shelters={"WEST": west_pad, "EAST": east_pad},
        dynamic_events=events, wind="CALM", max_steps=30, spread_interval=99, seed=seed,
        contract=contract, initial_groups=initial_groups,
        meta={"workload": workload, "carrier_loss": carrier_loss},
    )


def list_all_44_task_specs() -> List[Tuple[str, str, Dict[str, Any]]]:
    specs = []
    for timing in ("Early", "Late"):
        for res in ("drone", "helicopter", "bulldozer"):
            for sup in ("Sufficient", "Contended"):
                specs.append((f"Focused_{timing}_{res}_{sup}", "Focused", {"timing": timing, "resource": res, "supply": sup}))
    for timing in ("Early", "Late"):
        for res in ("drone", "helicopter", "bulldozer"):
            for sup in ("Sufficient", "Contended"):
                specs.append((f"Combined_{timing}_{res}_{sup}", "Combined", {"timing": timing, "resource": res, "supply": sup}))
    for d in (0, 1):
        for r in (0, 1):
            specs.append((f"Composite_D{d}_R{r}", "Composite", {"dynamic": d, "scarce": r}))
    for diff in ("Easy", "Medium", "Hard"):
        for sup in ("Scarce", "Reserve"):
            for im in ("OrganizerDirect", "WorkerReport"):
                specs.append((f"NearFire_{diff}_{sup}_{im}", "FireNearCivilians", {"difficulty": diff, "supply": sup, "info_mode": im}))
    for wl in (6, 10):
        for loss in (False, True):
            specs.append((f"TransportHandoff_{wl}_{'Loss' if loss else 'NoLoss'}", "TransportHandoff", {"workload": wl, "carrier_loss": loss}))
    return specs


def make_task_by_id(task_id: str, seed: int = 42) -> DynamicWildfireEnv:
    for tid, fam, kw in list_all_44_task_specs():
        if tid == task_id:
            if fam == "Focused":
                return build_focused_task(**kw, seed=seed)
            elif fam == "Combined":
                return build_combined_task(**kw, seed=seed)
            elif fam == "Composite":
                return build_composite_task(**kw, seed=seed)
            elif fam == "FireNearCivilians":
                return build_fire_near_civilians_task(**kw, seed=seed)
            elif fam == "TransportHandoff":
                return build_transport_handoff_task(**kw, seed=seed)
    raise ValueError(f"Unknown task_id: {task_id}")


# Core balanced 12-task high-signal subset for rapid multi-model 4-arm LLM benchmarking!
CORE_12_SUBSET = [
    "Focused_Late_drone_Contended",
    "Focused_Late_drone_Sufficient",
    "Focused_Late_helicopter_Contended",
    "Focused_Late_bulldozer_Contended",
    "Combined_Late_drone_Contended",
    "Combined_Late_helicopter_Contended",
    "Composite_D0_R1",
    "Composite_D1_R1",
    "NearFire_Hard_Scarce_OrganizerDirect",
    "NearFire_Hard_Scarce_WorkerReport",
    "TransportHandoff_6_Loss",
    "TransportHandoff_10_Loss",
]
