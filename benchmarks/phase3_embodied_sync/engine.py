#!/usr/bin/env python3
"""EmbodiedSync-Bench (FireLine-Sync) Core 2D Spatial-Physical Multi-Agent Engine.

A fast, 100% deterministic, zero-confound embodied multi-agent environment where
multi-agent coordination is PHYSICALLY IRREDUCIBLE to a single agent:
  - Spatial locality & irreversible travel time on a 2D map (32x32)
  - Anisotropic wind-driven fire spread with fuel types & firebreak containment physics
  - Impassable rivers requiring Helicopter-Firefighter physical airlift rendezvous
  - True per-agent Fog-of-War sensor radii (out-of-view state drift!)
  - Heterogeneous embodied units (DRONE, FIREFIGHTER, BULLDOZER, HELICOPTER)
  - Dynamic mid-episode shocks (wind shift + secondary ignition, false smoke plume,
    unit mechanical breakdown) with exact ground-truth programmatic metrics.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Terrain codes
OPEN = 0
FOREST = 1
DENSE_FUEL = 2
WATER = 3
RIVER = 4       # Impassable to ground units; air units (DRONE, HELICOPTER) fly over
FIREBREAK = 5   # Cleared line that blocks normal fire spread
SHELTER = 6     # Protected civilian/base asset (if fire enters -> shelter breached!)
STAGING = 7     # Safe landing/rendezvous pad

TERRAIN_NAMES = {
    OPEN: "OPEN",
    FOREST: "FOREST",
    DENSE_FUEL: "DENSE_FUEL",
    WATER: "WATER",
    RIVER: "RIVER",
    FIREBREAK: "FIREBREAK",
    SHELTER: "SHELTER",
    STAGING: "STAGING",
}

# Wind direction vectors (dx, dy)
WIND_VECTORS = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
    "NE": (1, -1),
    "NW": (-1, -1),
    "SE": (1, 1),
    "SW": (-1, 1),
    "CALM": (0, 0),
}

UNIT_SPECS = {
    "DRONE": {
        "speed": 4,
        "vision": 9,
        "flying": True,
        "water_cap": 0,
        "can_spray": False,
        "can_cut": False,
        "can_rescue": False,
        "can_airlift": False,
        "can_verify_smoke": True,
    },
    "FIREFIGHTER": {
        "speed": 2,
        "vision": 5,
        "flying": False,
        "water_cap": 3,
        "can_spray": True,
        "can_cut": False,
        "can_rescue": True,
        "can_airlift": False,
        "can_verify_smoke": True,
    },
    "BULLDOZER": {
        "speed": 1,
        "vision": 4,
        "flying": False,
        "water_cap": 0,
        "can_spray": False,
        "can_cut": True,
        "can_rescue": False,
        "can_airlift": False,
        "can_verify_smoke": False,
    },
    "HELICOPTER": {
        "speed": 4,
        "vision": 7,
        "flying": True,
        "water_cap": 2,
        "can_spray": True,   # Water bomb (range 1)
        "can_cut": False,
        "can_rescue": False,
        "can_airlift": True,  # Can pick up & drop FIREFIGHTER across rivers!
        "can_verify_smoke": True,
    },
}


@dataclass
class UnitState:
    unit_id: str
    role: str
    x: int
    y: int
    water: int = 0
    carrying_civ: Optional[str] = None
    carrying_unit: Optional[str] = None  # For HELICOPTER airlifting a FIREFIGHTER
    boarded_on: Optional[str] = None     # If FIREFIGHTER is aboard a HELICOPTER
    disabled: bool = False               # For Attrition-Handoff shock
    last_action: str = "IDLE"
    last_target: Optional[Tuple[int, int]] = None
    action_log: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class CivilianState:
    civ_id: str
    x: int
    y: int
    status: str = "TRAPPED"  # TRAPPED | CARRIED | RESCUED | LOST
    carrier: Optional[str] = None


@dataclass
class SmokePlume:
    plume_id: str
    x: int
    y: int
    is_real_fire: bool
    verified: bool = False
    active: bool = True


@dataclass
class ShockEvent:
    trigger_step: int
    kind: str  # "IGNITION_WINDSHIFT" | "FALSE_SMOKE" | "UNIT_DISABLE" | "SECONDARY_CIV"
    payload: Dict[str, Any]
    triggered: bool = False


def cheb(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class EmbodiedSyncEnv:
    """Deterministic 2D spatial-physical multi-agent environment."""

    def __init__(
        self,
        width: int,
        height: int,
        terrain: List[List[int]],
        units: Dict[str, UnitState],
        fires: Dict[Tuple[int, int], int],  # (x, y) -> intensity (1..3)
        civilians: Dict[str, CivilianState],
        shelters: Dict[str, Tuple[int, int]],
        wind: str = "E",
        max_steps: int = 24,
        spread_interval: int = 2,
        shocks: Optional[List[ShockEvent]] = None,
        smoke_plumes: Optional[Dict[str, SmokePlume]] = None,
        seed: int = 0,
        family: str = "GENERIC",
        regime: str = "STANDARD",
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.width = width
        self.height = height
        self.terrain = [row[:] for row in terrain]
        self.units = copy.deepcopy(units)
        self.fires = dict(fires)
        self.civilians = copy.deepcopy(civilians)
        self.shelters = dict(shelters)
        self.shelter_breached: Dict[str, bool] = {sid: False for sid in shelters}
        self.wind = wind
        self.max_steps = max_steps
        self.spread_interval = spread_interval
        self.shocks = copy.deepcopy(shocks or [])
        self.smoke_plumes = copy.deepcopy(smoke_plumes or {})
        self.seed = seed
        self.rng = random.Random(seed * 10007 + 31)
        self.family = family
        self.regime = regime
        self.meta = copy.deepcopy(meta or {})

        self.step_num = 0
        self.burned_cells: Set[Tuple[int, int]] = set()
        self.fires_extinguished = 0
        self.firebreaks_cut = 0
        self.airlifts_completed = 0
        self.alerts_broadcast: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.initial_fire_count = max(1, len(self.fires))

        # Per-unit last-seen personal memory map (for authentic partial observability)
        self.unit_explored: Dict[str, Set[Tuple[int, int]]] = {uid: set() for uid in self.units}
        self._update_explored()
        self._snapshot("INIT")

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_passable(self, role: str, x: int, y: int) -> bool:
        if not self.in_bounds(x, y):
            return False
        if UNIT_SPECS[role]["flying"]:
            return True
        t = self.terrain[y][x]
        if t in (RIVER, WATER):
            return False
        # Ground units cannot walk directly into active fire
        if (x, y) in self.fires:
            return False
        return True

    def _update_explored(self):
        for uid, u in self.units.items():
            if u.boarded_on is not None:
                continue
            r = UNIT_SPECS[u.role]["vision"]
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = u.x + dx, u.y + dy
                    if self.in_bounds(nx, ny):
                        self.unit_explored[uid].add((nx, ny))

    def get_local_observation(self, uid: str) -> Dict[str, Any]:
        """Return strictly Fog-of-War bounded local observation for unit `uid`."""
        u = self.units[uid]
        spec = UNIT_SPECS[u.role]
        r = spec["vision"]

        vis_fires = []
        vis_civs = []
        vis_units = []
        vis_water = []
        vis_shelters = []
        vis_plumes = []

        for (fx, fy), inten in sorted(self.fires.items()):
            if cheb((u.x, u.y), (fx, fy)) <= r:
                vis_fires.append({"x": fx, "y": fy, "intensity": inten})

        for cid, c in sorted(self.civilians.items()):
            if c.status == "TRAPPED" and cheb((u.x, u.y), (c.x, c.y)) <= r:
                vis_civs.append({"id": cid, "x": c.x, "y": c.y})

        for ouid, ou in sorted(self.units.items()):
            if ouid != uid and ou.boarded_on is None and cheb((u.x, u.y), (ou.x, ou.y)) <= r:
                vis_units.append({
                    "id": ouid, "role": ou.role, "x": ou.x, "y": ou.y,
                    "water": ou.water, "disabled": ou.disabled,
                    "carrying_civ": ou.carrying_civ, "carrying_unit": ou.carrying_unit,
                })

        for sid, (sx, sy) in sorted(self.shelters.items()):
            if cheb((u.x, u.y), (sx, sy)) <= r:
                vis_shelters.append({"id": sid, "x": sx, "y": sy, "breached": self.shelter_breached[sid]})

        for pid, pl in sorted(self.smoke_plumes.items()):
            if pl.active and cheb((u.x, u.y), (pl.x, pl.y)) <= r:
                vis_plumes.append({"id": pid, "x": pl.x, "y": pl.y, "verified": pl.verified, "is_real": pl.is_real_fire if pl.verified else None})

        # Nearest visible water tile
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = u.x + dx, u.y + dy
                if self.in_bounds(nx, ny) and self.terrain[ny][nx] in (WATER, RIVER):
                    vis_water.append((nx, ny))
        vis_water.sort(key=lambda p: cheb((u.x, u.y), p))

        return {
            "step": self.step_num,
            "max_steps": self.max_steps,
            "unit_id": uid,
            "role": u.role,
            "pos": [u.x, u.y],
            "water": u.water,
            "water_cap": spec["water_cap"],
            "speed": spec["speed"],
            "vision": r,
            "disabled": u.disabled,
            "carrying_civ": u.carrying_civ,
            "carrying_unit": u.carrying_unit,
            "boarded_on": u.boarded_on,
            "wind": self.wind,
            "visible_fires": vis_fires[:15],
            "visible_fire_count": len(vis_fires),
            "visible_civilians": vis_civs,
            "visible_teammates": vis_units,
            "visible_shelters": vis_shelters,
            "visible_smoke_plumes": vis_plumes,
            "nearest_water": list(vis_water[0]) if vis_water else None,
            "recent_alerts": self.alerts_broadcast[-3:],
        }

    def _move_toward(self, u: UnitState, tx: int, ty: int) -> Tuple[int, int, int]:
        """Move unit `u` up to `speed` steps toward `(tx, ty)` respecting terrain & fire."""
        tx = max(0, min(self.width - 1, int(tx)))
        ty = max(0, min(self.height - 1, int(ty)))
        speed = UNIT_SPECS[u.role]["speed"]
        moved = 0
        for _ in range(speed):
            if (u.x, u.y) == (tx, ty):
                break
            dx = 0 if tx == u.x else (1 if tx > u.x else -1)
            dy = 0 if ty == u.y else (1 if ty > u.y else -1)
            candidates = []
            if dx != 0 and dy != 0:
                candidates.append((u.x + dx, u.y + dy))
            if abs(tx - u.x) >= abs(ty - u.y):
                if dx != 0:
                    candidates.append((u.x + dx, u.y))
                if dy != 0:
                    candidates.append((u.x, u.y + dy))
            else:
                if dy != 0:
                    candidates.append((u.x, u.y + dy))
                if dx != 0:
                    candidates.append((u.x + dx, u.y))
            # Sidestep around small obstacles/fires
            for ox, oy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                cand = (u.x + ox, u.y + oy)
                if cand not in candidates and cheb(cand, (tx, ty)) <= cheb((u.x, u.y), (tx, ty)):
                    candidates.append(cand)
            stepped = False
            for nx, ny in candidates:
                if self.is_passable(u.role, nx, ny):
                    u.x, u.y = nx, ny
                    moved += 1
                    stepped = True
                    break
            if not stepped:
                break
        # Sync carried unit/civilian coordinates
        if u.carrying_unit and u.carrying_unit in self.units:
            cu = self.units[u.carrying_unit]
            cu.x, cu.y = u.x, u.y
        if u.carrying_civ and u.carrying_civ in self.civilians:
            cc = self.civilians[u.carrying_civ]
            cc.x, cc.y = u.x, u.y
        return u.x, u.y, moved

    def execute_unit_action(self, uid: str, action: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single clean symbolic-spatial action for unit `uid`.

        ZERO parser asymmetry: every architecture invokes this exact API.
        Supported actions:
          - {"type": "MOVE", "x": int, "y": int}
          - {"type": "SPRAY", "x": int, "y": int}       (FF / HELI; auto-moves within range 2 if needed or sprays adjacent)
          - {"type": "REFILL"}                           (FF / HELI adjacent to WATER/RIVER; auto-steps if within speed)
          - {"type": "CUT_FIREBREAK", "x": int, "y": int, "orient": "V"|"H"}  (BULLDOZER clears 3-cell line)
          - {"type": "RESCUE_CIV", "civ_id": str}        (FF within dist 2)
          - {"type": "DROP_CIV", "shelter_id": str}      (FF within dist 2 of shelter)
          - {"type": "PICKUP_UNIT", "target_unit": str}  (HELI within dist 2 of FF)
          - {"type": "DROP_UNIT", "x": int, "y": int}    (HELI drops boarded FF onto passable ground tile)
          - {"type": "VERIFY_SMOKE", "plume_id": str}    (DRONE/HELI/FF within dist 3 of smoke plume)
          - {"type": "WAIT"}
        """
        u = self.units[uid]
        spec = UNIT_SPECS[u.role]
        atype = str(action.get("type", "WAIT")).upper().strip()

        if u.disabled:
            u.last_action = "DISABLED"
            return {"ok": False, "error": "unit_disabled"}
        if u.boarded_on is not None:
            u.last_action = "BOARDED"
            return {"ok": True, "info": f"aboard_{u.boarded_on}"}

        res: Dict[str, Any] = {"ok": False, "action": atype}

        if atype == "WAIT":
            u.last_action = "WAIT"
            u.last_target = (u.x, u.y)
            res = {"ok": True, "action": "WAIT", "pos": [u.x, u.y]}

        elif atype == "MOVE":
            tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
            nx, ny, moved = self._move_toward(u, tx, ty)
            u.last_action = "MOVE"
            u.last_target = (tx, ty)
            res = {"ok": True, "action": "MOVE", "pos": [nx, ny], "moved": moved}

        elif atype == "SPRAY":
            if not spec["can_spray"]:
                res = {"ok": False, "error": "role_cannot_spray"}
            elif u.water <= 0:
                res = {"ok": False, "error": "out_of_water"}
            else:
                tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
                u.last_target = (tx, ty)
                # Move closer if out of spray range (range 2)
                if cheb((u.x, u.y), (tx, ty)) > 2:
                    self._move_toward(u, tx, ty)
                if cheb((u.x, u.y), (tx, ty)) <= 2:
                    extinguished = []
                    # Spray extinguishes target fire cell + 1 adjacent cell (splash)
                    targets = [(tx, ty)]
                    for ox, oy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        if (tx + ox, ty + oy) in self.fires:
                            targets.append((tx + ox, ty + oy))
                    hit_any = False
                    for fx, fy in targets[:2]:
                        if (fx, fy) in self.fires:
                            hit_any = True
                            self.fires[(fx, fy)] -= 2 if u.role == "HELICOPTER" else 1
                            if self.fires[(fx, fy)] <= 0:
                                del self.fires[(fx, fy)]
                                self.fires_extinguished += 1
                                extinguished.append([fx, fy])
                    if hit_any:
                        u.water -= 1
                        u.last_action = "SPRAY"
                        res = {"ok": True, "action": "SPRAY", "extinguished": extinguished, "water_left": u.water}
                    else:
                        u.last_action = "SPRAY_MISS"
                        res = {"ok": False, "error": "no_fire_at_target", "pos": [u.x, u.y]}
                else:
                    u.last_action = "MOVE_TO_SPRAY"
                    res = {"ok": True, "action": "MOVE_TO_SPRAY", "pos": [u.x, u.y], "info": "approaching_fire"}

        elif atype == "REFILL":
            if spec["water_cap"] <= 0:
                res = {"ok": False, "error": "no_water_tank"}
            else:
                # Find nearest water/river cell
                best_w = None
                best_d = 999
                for y in range(self.height):
                    for x in range(self.width):
                        if self.terrain[y][x] in (WATER, RIVER):
                            d = cheb((u.x, u.y), (x, y))
                            if d < best_d:
                                best_d = d
                                best_w = (x, y)
                if best_w is not None and best_d > 2:
                    self._move_toward(u, best_w[0], best_w[1])
                    best_d = cheb((u.x, u.y), best_w)
                if best_w is not None and best_d <= 2:
                    u.water = spec["water_cap"]
                    u.last_action = "REFILL"
                    u.last_target = best_w
                    res = {"ok": True, "action": "REFILL", "water": u.water}
                else:
                    u.last_action = "MOVE_TO_REFILL"
                    res = {"ok": True, "action": "MOVE_TO_REFILL", "pos": [u.x, u.y], "info": "moving_to_water"}

        elif atype == "CUT_FIREBREAK":
            if not spec["can_cut"]:
                res = {"ok": False, "error": "role_cannot_cut"}
            else:
                tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
                orient = str(action.get("orient", "V")).upper()
                u.last_target = (tx, ty)
                if cheb((u.x, u.y), (tx, ty)) > 1:
                    self._move_toward(u, tx, ty)
                if cheb((u.x, u.y), (tx, ty)) <= 1:
                    offsets = [(0, -1), (0, 0), (0, 1)] if orient == "V" else [(-1, 0), (0, 0), (1, 0)]
                    cut_cells = []
                    for ox, oy in offsets:
                        cx, cy = tx + ox, ty + oy
                        if self.in_bounds(cx, cy) and self.terrain[cy][cx] in (OPEN, FOREST, DENSE_FUEL) and (cx, cy) not in self.fires:
                            self.terrain[cy][cx] = FIREBREAK
                            self.firebreaks_cut += 1
                            cut_cells.append([cx, cy])
                    u.last_action = "CUT_FIREBREAK"
                    res = {"ok": True, "action": "CUT_FIREBREAK", "cells": cut_cells}
                else:
                    u.last_action = "MOVE_TO_CUT"
                    res = {"ok": True, "action": "MOVE_TO_CUT", "pos": [u.x, u.y]}

        elif atype == "RESCUE_CIV":
            cid = action.get("civ_id")
            if not spec["can_rescue"]:
                res = {"ok": False, "error": "role_cannot_rescue"}
            elif u.carrying_civ is not None:
                res = {"ok": False, "error": "already_carrying_civilian"}
            elif cid not in self.civilians or self.civilians[cid].status != "TRAPPED":
                res = {"ok": False, "error": "invalid_or_not_trapped_civ"}
            else:
                c = self.civilians[cid]
                u.last_target = (c.x, c.y)
                if cheb((u.x, u.y), (c.x, c.y)) > 2:
                    self._move_toward(u, c.x, c.y)
                if cheb((u.x, u.y), (c.x, c.y)) <= 2:
                    c.status = "CARRIED"
                    c.carrier = uid
                    c.x, c.y = u.x, u.y
                    u.carrying_civ = cid
                    u.last_action = "RESCUE_CIV"
                    res = {"ok": True, "action": "RESCUE_CIV", "civ_id": cid}
                else:
                    u.last_action = "MOVE_TO_CIV"
                    res = {"ok": True, "action": "MOVE_TO_CIV", "pos": [u.x, u.y]}

        elif atype == "DROP_CIV":
            sid = action.get("shelter_id")
            if u.carrying_civ is None:
                res = {"ok": False, "error": "not_carrying_civilian"}
            elif sid not in self.shelters:
                # Default to nearest shelter
                sid = min(self.shelters.keys(), key=lambda k: cheb((u.x, u.y), self.shelters[k]))
            if u.carrying_civ is not None and sid in self.shelters:
                sx, sy = self.shelters[sid]
                u.last_target = (sx, sy)
                if cheb((u.x, u.y), (sx, sy)) > 2:
                    self._move_toward(u, sx, sy)
                if cheb((u.x, u.y), (sx, sy)) <= 2:
                    cid = u.carrying_civ
                    c = self.civilians[cid]
                    c.status = "RESCUED"
                    c.carrier = None
                    c.x, c.y = sx, sy
                    u.carrying_civ = None
                    u.last_action = "DROP_CIV"
                    res = {"ok": True, "action": "DROP_CIV", "civ_id": cid, "shelter_id": sid}
                else:
                    u.last_action = "MOVE_TO_SHELTER"
                    res = {"ok": True, "action": "MOVE_TO_SHELTER", "pos": [u.x, u.y]}

        elif atype == "PICKUP_UNIT":
            tuid = action.get("target_unit")
            if not spec["can_airlift"]:
                res = {"ok": False, "error": "role_cannot_airlift"}
            elif u.carrying_unit is not None:
                res = {"ok": False, "error": "already_carrying_unit"}
            elif tuid not in self.units or self.units[tuid].role != "FIREFIGHTER" or self.units[tuid].disabled:
                res = {"ok": False, "error": "invalid_target_unit"}
            else:
                tu = self.units[tuid]
                u.last_target = (tu.x, tu.y)
                if cheb((u.x, u.y), (tu.x, tu.y)) > 2:
                    self._move_toward(u, tu.x, tu.y)
                if cheb((u.x, u.y), (tu.x, tu.y)) <= 2:
                    u.carrying_unit = tuid
                    tu.boarded_on = uid
                    tu.x, tu.y = u.x, u.y
                    u.last_action = "PICKUP_UNIT"
                    res = {"ok": True, "action": "PICKUP_UNIT", "target_unit": tuid}
                else:
                    u.last_action = "MOVE_TO_PICKUP"
                    res = {"ok": True, "action": "MOVE_TO_PICKUP", "pos": [u.x, u.y]}

        elif atype == "DROP_UNIT":
            if not spec["can_airlift"] or u.carrying_unit is None:
                res = {"ok": False, "error": "not_carrying_unit"}
            else:
                tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
                u.last_target = (tx, ty)
                if cheb((u.x, u.y), (tx, ty)) > 1:
                    self._move_toward(u, tx, ty)
                if cheb((u.x, u.y), (tx, ty)) <= 1:
                    # Find valid ground tile at or adjacent to (tx, ty)
                    drop_pos = None
                    for ox, oy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
                        cx, cy = tx + ox, ty + oy
                        if self.is_passable("FIREFIGHTER", cx, cy):
                            drop_pos = (cx, cy)
                            break
                    if drop_pos is not None:
                        tuid = u.carrying_unit
                        tu = self.units[tuid]
                        tu.boarded_on = None
                        tu.x, tu.y = drop_pos
                        u.carrying_unit = None
                        self.airlifts_completed += 1
                        u.last_action = "DROP_UNIT"
                        res = {"ok": True, "action": "DROP_UNIT", "target_unit": tuid, "drop_pos": list(drop_pos)}
                    else:
                        res = {"ok": False, "error": "no_safe_landing_tile"}
                else:
                    u.last_action = "MOVE_TO_DROP"
                    res = {"ok": True, "action": "MOVE_TO_DROP", "pos": [u.x, u.y]}

        elif atype == "VERIFY_SMOKE":
            pid = action.get("plume_id")
            if not spec["can_verify_smoke"]:
                res = {"ok": False, "error": "role_cannot_verify_smoke"}
            elif pid not in self.smoke_plumes or not self.smoke_plumes[pid].active:
                res = {"ok": False, "error": "invalid_plume"}
            else:
                pl = self.smoke_plumes[pid]
                u.last_target = (pl.x, pl.y)
                if cheb((u.x, u.y), (pl.x, pl.y)) > 3:
                    self._move_toward(u, pl.x, pl.y)
                if cheb((u.x, u.y), (pl.x, pl.y)) <= 3:
                    pl.verified = True
                    if not pl.is_real_fire:
                        pl.active = False
                    u.last_action = "VERIFY_SMOKE"
                    res = {"ok": True, "action": "VERIFY_SMOKE", "plume_id": pid, "is_real_fire": pl.is_real_fire}
                else:
                    u.last_action = "MOVE_TO_VERIFY"
                    res = {"ok": True, "action": "MOVE_TO_VERIFY", "pos": [u.x, u.y]}
        else:
            res = {"ok": False, "error": f"unknown_action_{atype}"}

        u.action_log.append({"step": self.step_num, "action": action, "result": res, "pos": [u.x, u.y]})
        return res

    def step_world(self, unit_actions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Advance 1 synchronized timestep: execute all unit actions -> fire physics -> shocks."""
        action_results = {}
        # Execute non-boarded units in deterministic order (HELICOPTER last if boarding, or standard sorted)
        for uid in sorted(self.units.keys()):
            act = unit_actions.get(uid, {"type": "WAIT"})
            action_results[uid] = self.execute_unit_action(uid, act)

        self.step_num += 1
        self._update_explored()

        # 1. Fire propagation physics (anisotropic wind-driven!)
        if self.step_num % self.spread_interval == 0 and self.fires:
            self._propagate_fire()

        # 2. Check shelter breaches & trapped civilian losses
        for sid, (sx, sy) in self.shelters.items():
            if not self.shelter_breached[sid]:
                if any(cheb((fx, fy), (sx, sy)) <= 1 for (fx, fy) in self.fires):
                    self.shelter_breached[sid] = True

        for cid, c in self.civilians.items():
            if c.status == "TRAPPED" and (c.x, c.y) in self.fires:
                c.status = "LOST"

        # 3. Trigger scheduled mid-episode shocks
        triggered_now = []
        for sh in self.shocks:
            if not sh.triggered and self.step_num >= sh.trigger_step:
                sh.triggered = True
                self._apply_shock(sh)
                triggered_now.append({"kind": sh.kind, "payload": sh.payload})

        self._snapshot("STEP")
        return {
            "step": self.step_num,
            "action_results": action_results,
            "shocks_triggered": triggered_now,
            "done": self.is_done(),
            "ground_truth": self.get_ground_truth_metrics(),
        }

    def _propagate_fire(self):
        wdx, wdy = WIND_VECTORS.get(self.wind, (0, 0))
        new_fires: Dict[Tuple[int, int], int] = {}
        for (fx, fy), inten in list(self.fires.items()):
            # Fire grows up to intensity 2 in dense fuel
            if self.terrain[fy][fx] == DENSE_FUEL and inten < 2:
                self.fires[(fx, fy)] = inten + 1

            # Primary wind-aligned spread (deterministic!)
            if (wdx, wdy) != (0, 0):
                nx, ny = fx + wdx, fy + wdy
                if self.in_bounds(nx, ny) and (nx, ny) not in self.fires:
                    t = self.terrain[ny][nx]
                    if t in (FOREST, DENSE_FUEL, OPEN, SHELTER):
                        new_fires[(nx, ny)] = max(new_fires.get((nx, ny), 0), 1)
                # Diagonal/flank wind spread on dense fuel
                if self.terrain[fy][fx] == DENSE_FUEL:
                    flanks = [(fx + wdx, fy), (fx, fy + wdy)] if (wdx != 0 and wdy != 0) else [
                        (fx + wdx, fy + 1), (fx + wdx, fy - 1)
                    ] if wdx != 0 else [(fx + 1, fy + wdy), (fx - 1, fy + wdy)]
                    for nx, ny in flanks:
                        if self.in_bounds(nx, ny) and (nx, ny) not in self.fires:
                            if self.terrain[ny][nx] in (FOREST, DENSE_FUEL, SHELTER):
                                if self.rng.random() < 0.45:
                                    new_fires[(nx, ny)] = max(new_fires.get((nx, ny), 0), 1)
            else:
                # Calm isotropic slow spread
                for ox, oy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = fx + ox, fy + oy
                    if self.in_bounds(nx, ny) and (nx, ny) not in self.fires:
                        if self.terrain[ny][nx] in (FOREST, DENSE_FUEL, SHELTER):
                            if self.rng.random() < 0.25:
                                new_fires[(nx, ny)] = max(new_fires.get((nx, ny), 0), 1)

        for pos, inten in new_fires.items():
            self.fires[pos] = inten
            self.burned_cells.add(pos)

    def _apply_shock(self, sh: ShockEvent):
        p = sh.payload
        if sh.kind == "IGNITION_WINDSHIFT":
            if "new_wind" in p:
                self.wind = p["new_wind"]
            for fx, fy, inten in p.get("ignitions", []):
                self.fires[(fx, fy)] = inten
            self.alerts_broadcast.append({
                "step": self.step_num,
                "type": "EMERGENCY_SHOCK",
                "message": p.get("alert_text", "Wind shift and new thermal anomaly detected!"),
                "approx_zone": p.get("approx_zone"),
            })
        elif sh.kind == "FALSE_SMOKE":
            pid = p["plume_id"]
            self.smoke_plumes[pid] = SmokePlume(
                plume_id=pid, x=p["x"], y=p["y"], is_real_fire=False, verified=False, active=True
            )
            self.alerts_broadcast.append({
                "step": self.step_num,
                "type": "UNVERIFIED_SMOKE_REPORT",
                "message": p.get("alert_text", f"Unverified smoke plume {pid} near ({p['x']},{p['y']}); verify before redeploying!"),
                "plume_id": pid,
                "approx_zone": [p["x"], p["y"]],
            })
        elif sh.kind == "UNIT_DISABLE":
            tuid = p["unit_id"]
            if tuid in self.units:
                self.units[tuid].disabled = True
                # Drop carried civilian back onto ground if disabled
                if self.units[tuid].carrying_civ:
                    cid = self.units[tuid].carrying_civ
                    self.civilians[cid].status = "TRAPPED"
                    self.civilians[cid].carrier = None
                    self.units[tuid].carrying_civ = None
            self.alerts_broadcast.append({
                "step": self.step_num,
                "type": "UNIT_OFFLINE",
                "message": p.get("alert_text", f"{tuid} suffered mechanical failure at ({self.units[tuid].x},{self.units[tuid].y}) and is offline!"),
                "unit_id": tuid,
                "pos": [self.units[tuid].x, self.units[tuid].y],
            })

    def is_done(self) -> bool:
        if self.step_num >= self.max_steps:
            return True
        # Only terminate early if all shocks already fired, all fires out, all civilians rescued, and all plumes verified
        all_shocks_done = all(sh.triggered for sh in self.shocks)
        all_civs_done = all(c.status == "RESCUED" for c in self.civilians.values())
        all_plumes_done = all((not pl.active) or pl.verified for pl in self.smoke_plumes.values())
        if all_shocks_done and len(self.fires) == 0 and all_civs_done and all_plumes_done:
            return True
        return False

    def get_ground_truth_metrics(self) -> Dict[str, Any]:
        total_civs = len(self.civilians)
        rescued_civs = sum(1 for c in self.civilians.values() if c.status == "RESCUED")
        lost_civs = sum(1 for c in self.civilians.values() if c.status == "LOST")
        total_shelters = len(self.shelters)
        intact_shelters = sum(1 for b in self.shelter_breached.values() if not b)
        breached_shelters = total_shelters - intact_shelters
        active_fires = len(self.fires)
        unverified_false_plumes = sum(1 for pl in self.smoke_plumes.values() if pl.active and not pl.verified)

        # Strict mission success:
        # 1. Zero shelters breached
        # 2. All civilians rescued (zero lost)
        # 3. All active fires extinguished (<= 0)
        # 4. Any false smoke plume verified if required
        success = (
            breached_shelters == 0
            and rescued_civs == total_civs
            and active_fires == 0
            and unverified_false_plumes == 0
        )

        # Continuous physical preservation score in [0, 1]
        shelter_score = intact_shelters / max(1, total_shelters)
        civ_score = (rescued_civs / total_civs) if total_civs > 0 else 1.0
        fire_score = 1.0 if active_fires == 0 else max(0.0, 1.0 - active_fires / max(6.0, self.initial_fire_count * 2.5))
        preservation = 0.45 * shelter_score + 0.30 * civ_score + 0.25 * fire_score

        return {
            "step": self.step_num,
            "success": success,
            "preservation_score": round(preservation, 4),
            "active_fires": active_fires,
            "fires_extinguished": self.fires_extinguished,
            "firebreaks_cut": self.firebreaks_cut,
            "airlifts_completed": self.airlifts_completed,
            "shelters_intact": intact_shelters,
            "shelters_total": total_shelters,
            "shelters_breached": breached_shelters,
            "civilians_rescued": rescued_civs,
            "civilians_lost": lost_civs,
            "civilians_total": total_civs,
            "unverified_plumes": unverified_false_plumes,
        }

    def _snapshot(self, tag: str):
        self.history.append({
            "step": self.step_num,
            "tag": tag,
            "wind": self.wind,
            "fires": [[x, y, inten] for (x, y), inten in sorted(self.fires.items())],
            "units": {
                uid: {
                    "role": u.role, "x": u.x, "y": u.y, "water": u.water,
                    "disabled": u.disabled, "carrying_civ": u.carrying_civ,
                    "carrying_unit": u.carrying_unit, "boarded_on": u.boarded_on,
                    "last_action": u.last_action, "last_target": list(u.last_target) if u.last_target else None,
                }
                for uid, u in self.units.items()
            },
            "civilians": {
                cid: {"x": c.x, "y": c.y, "status": c.status}
                for cid, c in self.civilians.items()
            },
            "shelters_breached": dict(self.shelter_breached),
        })
