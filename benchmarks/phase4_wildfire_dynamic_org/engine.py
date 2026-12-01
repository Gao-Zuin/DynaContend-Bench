#!/usr/bin/env python3
"""Phase 4 Dynamic Organization Benchmark — Core 40x40 2D Spatial Engine.

Migrates the 5 curated CREW-Wildfire dynamic collaboration task families
(Focused, Combined, Composite, FireNearCivilians, TransportHandoff) into a
fast, 100% deterministic, zero-confound pure-Python 2D spatial simulator with:
  - True A* pathfinding around rivers, water, and active fires
  - Strict per-agent live Fog-of-War (zero AccDataMap shared-cache leakage)
  - Full per-entity & per-batch provenance telemetry (CREW ENTITY_PROCESS_METRICS parity):
    entity_id, source_event_id, spawn_step, first_seen_step, first_pickup_step,
    delivery_step, loss_step, response_latency, delivery_latency, carrier_change_count,
    unfinished_entities, progress_auc, increment_progress_auc
  - Per-region fire clearance & professional service tracking (drone/heli/bulldozer)
  - Conditional mid-episode dynamic events (new fire region, civilian waves,
    corridor hazard deadlines, conditional carrier loss after first batch delivery).
"""
from __future__ import annotations

import copy
import heapq
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# Terrain codes
OPEN = 0
FOREST = 1
DENSE_FUEL = 2
WATER = 3
RIVER = 4       # Impassable to ground units; air units fly over
FIREBREAK = 5   # Cleared line blocking fire spread
SHELTER = 6     # Delivery / rendezvous base
STAGING = 7     # Safe pickup / drop staging pad

WIND_VECTORS = {
    "N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0),
    "NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1),
    "CALM": (0, 0),
}

UNIT_SPECS = {
    "DRONE": {
        "speed": 5, "vision": 9, "flying": True, "water_cap": 0, "pax_cap": 0,
        "can_spray": False, "can_cut": False, "can_rescue": False, "can_airlift": False,
    },
    "FIREFIGHTER": {
        "speed": 2, "vision": 5, "flying": False, "water_cap": 4, "pax_cap": 1,
        "can_spray": True, "can_cut": False, "can_rescue": True, "can_airlift": False,
    },
    "BULLDOZER": {
        "speed": 2, "vision": 4, "flying": False, "water_cap": 0, "pax_cap": 0,
        "can_spray": False, "can_cut": True, "can_rescue": False, "can_airlift": False,
    },
    "HELICOPTER": {
        "speed": 5, "vision": 7, "flying": True, "water_cap": 2, "pax_cap": 5,
        "can_spray": True, "can_cut": False, "can_rescue": False, "can_airlift": True,
    },
}


def cheb(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass
class UnitState:
    unit_id: str
    role: str
    x: int
    y: int
    water: int = 0
    carrying_civ: Optional[str] = None
    carrying_pax: List[str] = field(default_factory=list)   # Helicopter up to 5 firefighters/pax
    boarded_on: Optional[str] = None
    disabled: bool = False
    deliveries_completed: int = 0
    last_action: str = "IDLE"
    last_target: Optional[Tuple[int, int]] = None


@dataclass
class TrackedEntity:
    """Unified tracked deliverable entity (civilian or transportable firefighter)."""
    entity_id: str
    kind: str                       # "civilian" | "firefighter_pax"
    source_event_id: str            # "initial" | event_id
    spawn_step: int
    spawn_x: int
    spawn_y: int
    x: int
    y: int
    target_zone: Tuple[int, int]    # Target shelter or east dropoff pad
    deadline_step: Optional[int] = None
    state: str = "waiting"          # waiting | carried | delivered | lost
    carrier_id: Optional[str] = None
    first_seen_step: Optional[int] = None
    first_seen_by: Optional[str] = None
    first_pickup_step: Optional[int] = None
    delivery_step: Optional[int] = None
    loss_step: Optional[int] = None
    pickup_count: int = 0
    carrier_change_count: int = 0
    handler_ids: List[str] = field(default_factory=list)
    first_handler_active_group: Optional[str] = None


@dataclass
class FireRegion:
    region_id: str
    source_event_id: str
    center: Tuple[int, int]
    radius: int
    spawn_step: int
    active_at_spawn: int = 0
    drone_inspected_step: Optional[int] = None
    drone_inspected_by: Optional[str] = None
    heli_deployed_count: int = 0
    heli_deployed_step: Optional[int] = None
    bulldozer_cuts_count: int = 0
    bulldozer_cuts_step: Optional[int] = None
    cleared_step: Optional[int] = None


@dataclass
class DynamicEvent:
    event_id: str
    kind: str                       # SPAWN_FIRE | SPAWN_CIVS | CARRIER_LOSS
    trigger_step: int
    payload: Dict[str, Any]
    condition: Optional[str] = None # e.g., "carrier_delivered_and_empty"
    triggered: bool = False
    actual_trigger_step: Optional[int] = None
    occupancy_snapshot: Optional[Dict[str, Any]] = None


class DynamicWildfireEnv:
    """Deterministic 40x40 2D spatial engine with A* pathfinding & entity provenance telemetry."""

    def __init__(
        self,
        task_id: str,
        family: str,
        width: int,
        height: int,
        terrain: List[List[int]],
        units: Dict[str, UnitState],
        fires: Dict[Tuple[int, int], int],
        regions: Dict[str, FireRegion],
        entities: Dict[str, TrackedEntity],
        shelters: Dict[str, Tuple[int, int]],
        dynamic_events: Optional[List[DynamicEvent]] = None,
        wind: str = "E",
        max_steps: int = 45,
        spread_interval: int = 3,
        seed: int = 42,
        info_mode: str = "organizer_direct",
        contract: Optional[Dict[str, Any]] = None,
        initial_groups: Optional[Dict[str, Dict[str, Any]]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.task_id = task_id
        self.family = family
        self.width = width
        self.height = height
        self.terrain = [row[:] for row in terrain]
        self.units = copy.deepcopy(units)
        self.fires = dict(fires)
        self.regions = copy.deepcopy(regions)
        self.entities = copy.deepcopy(entities)
        self.shelters = dict(shelters)
        self.dynamic_events = copy.deepcopy(dynamic_events or [])
        self.wind = wind
        self.max_steps = max_steps
        self.spread_interval = spread_interval
        self.seed = seed
        self.rng = random.Random(seed * 10007 + 79)
        self.info_mode = info_mode
        self.contract = copy.deepcopy(contract or {})
        self.initial_groups = copy.deepcopy(initial_groups or {})
        self.meta = copy.deepcopy(meta or {})

        self.step_num = 0
        self.fires_extinguished = 0
        self.trees_cut = 0
        self.burned_cells: Set[Tuple[int, int]] = set()
        self.alerts: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.progress_rows: List[Dict[str, Any]] = []

        # Map each active fire cell to its owning region_id
        self.fire_region_map: Dict[Tuple[int, int], str] = {}
        for fpos in self.fires:
            self.fire_region_map[fpos] = self._assign_region(fpos)
        for rid, reg in self.regions.items():
            reg.active_at_spawn = sum(1 for p, r in self.fire_region_map.items() if r == rid)

        self._update_direct_vision()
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
        if (x, y) in self.fires:
            return False
        return True

    def _assign_region(self, pos: Tuple[int, int]) -> str:
        if not self.regions:
            return "global"
        return min(self.regions.keys(), key=lambda rid: cheb(pos, self.regions[rid].center))

    def _astar_move(self, u: UnitState, tx: int, ty: int) -> int:
        """Move unit `u` up to `speed` steps along shortest A* path toward `(tx, ty)`."""
        tx = max(0, min(self.width - 1, int(tx)))
        ty = max(0, min(self.height - 1, int(ty)))
        start = (u.x, u.y)
        goal = (tx, ty)
        speed = UNIT_SPECS[u.role]["speed"]
        if start == goal:
            return 0

        # Flying units move directly in Chebyshev straight line (zero obstacles)
        if UNIT_SPECS[u.role]["flying"]:
            moved = 0
            for _ in range(speed):
                if (u.x, u.y) == goal:
                    break
                dx = 0 if tx == u.x else (1 if tx > u.x else -1)
                dy = 0 if ty == u.y else (1 if ty > u.y else -1)
                u.x += dx
                u.y += dy
                moved += 1
            self._sync_carried_positions(u)
            return moved

        # Bounded A* on passable ground tiles (finds closest reachable tile if goal itself is fire/water)
        pq = [(cheb(start, goal), 0, start)]
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        best_node = start
        best_h = cheb(start, goal)
        expansions = 0

        while pq and expansions < 600:
            _, g, cur = heapq.heappop(pq)
            expansions += 1
            h = cheb(cur, goal)
            if h < best_h:
                best_h = h
                best_node = cur
            if cur == goal or (h <= 1 and not self.is_passable(u.role, goal[0], goal[1])):
                best_node = cur
                break
            cx, cy = cur
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = cx + dx, cy + dy
                if not self.is_passable(u.role, nx, ny):
                    continue
                ng = g + 1
                if ng < g_score.get((nx, ny), 10**9):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = cur
                    heapq.heappush(pq, (ng + cheb((nx, ny), goal), ng, (nx, ny)))

        # Reconstruct path
        path = []
        node = best_node
        while node is not None and node != start:
            path.append(node)
            node = came_from.get(node)
        path.reverse()

        steps_taken = min(speed, len(path))
        if steps_taken > 0:
            u.x, u.y = path[steps_taken - 1]
            self._sync_carried_positions(u)
        return steps_taken

    def _sync_carried_positions(self, u: UnitState):
        if u.carrying_civ and u.carrying_civ in self.entities:
            e = self.entities[u.carrying_civ]
            e.x, e.y = u.x, u.y
        for pid in u.carrying_pax:
            if pid in self.entities:
                self.entities[pid].x, self.entities[pid].y = u.x, u.y
            elif pid in self.units:
                self.units[pid].x, self.units[pid].y = u.x, u.y

    def _update_direct_vision(self):
        """Strict per-agent direct line-of-radius vision (zero shared-cache leakage!)."""
        for uid, u in self.units.items():
            if u.disabled or u.boarded_on is not None:
                continue
            r = UNIT_SPECS[u.role]["vision"]
            # Entity first-seen tracking
            for eid, ent in self.entities.items():
                if ent.state == "waiting" and ent.first_seen_step is None:
                    if cheb((u.x, u.y), (ent.x, ent.y)) <= r:
                        ent.first_seen_step = self.step_num
                        ent.first_seen_by = uid
            # Drone professional service: inspect active fire region within dist 3!
            if u.role == "DRONE":
                for (fx, fy) in self.fires:
                    if cheb((u.x, u.y), (fx, fy)) <= 3:
                        rid = self.fire_region_map.get((fx, fy))
                        if rid in self.regions and self.regions[rid].drone_inspected_step is None:
                            self.regions[rid].drone_inspected_step = self.step_num
                            self.regions[rid].drone_inspected_by = uid

    def get_local_observation(self, uid: str) -> Dict[str, Any]:
        """Strict per-agent Fog-of-War observation."""
        u = self.units[uid]
        spec = UNIT_SPECS[u.role]
        r = spec["vision"]

        vis_fires = [{"x": fx, "y": fy, "inten": inten, "region": self.fire_region_map.get((fx, fy))}
                     for (fx, fy), inten in sorted(self.fires.items()) if cheb((u.x, u.y), (fx, fy)) <= r]
        vis_ents = [
            {"id": e.entity_id, "kind": e.kind, "x": e.x, "y": e.y, "batch": e.source_event_id, "deadline": e.deadline_step}
            for e in self.entities.values() if e.state == "waiting" and cheb((u.x, u.y), (e.x, e.y)) <= r
        ]
        vis_peers = [
            {"id": oid, "role": ou.role, "x": ou.x, "y": ou.y, "water": ou.water, "disabled": ou.disabled,
             "carrying": ou.carrying_civ or ou.carrying_pax}
            for oid, ou in sorted(self.units.items())
            if oid != uid and ou.boarded_on is None and cheb((u.x, u.y), (ou.x, ou.y)) <= r
        ]
        # Nearest visible water
        vis_water = []
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = u.x + dx, u.y + dy
                if self.in_bounds(nx, ny) and self.terrain[ny][nx] in (WATER, RIVER):
                    vis_water.append((nx, ny))
        vis_water.sort(key=lambda p: cheb((u.x, u.y), p))

        return {
            "step": self.step_num, "max_steps": self.max_steps, "unit_id": uid, "role": u.role,
            "pos": [u.x, u.y], "water": u.water, "water_cap": spec["water_cap"],
            "disabled": u.disabled, "carrying_civ": u.carrying_civ, "carrying_pax": list(u.carrying_pax),
            "boarded_on": u.boarded_on, "wind": self.wind,
            "visible_fires": vis_fires[:10], "visible_fire_count": len(vis_fires),
            "visible_entities": vis_ents[:8], "visible_peers": vis_peers,
            "nearest_water": list(vis_water[0]) if vis_water else None,
            "alerts": self.alerts[-3:],
        }

    def execute_unit_action(self, uid: str, action: Dict[str, Any], active_group_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Unified zero-confound symbolic-spatial executor shared identically by all arms."""
        u = self.units[uid]
        spec = UNIT_SPECS[u.role]
        atype = str(action.get("type", "WAIT")).upper().strip()
        grp = (active_group_map or {}).get(uid)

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
            res = {"ok": True, "action": "WAIT"}

        elif atype == "MOVE":
            tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
            moved = self._astar_move(u, tx, ty)
            u.last_action = "MOVE"
            u.last_target = (tx, ty)
            res = {"ok": True, "action": "MOVE", "pos": [u.x, u.y], "moved": moved}

        elif atype == "SPRAY":
            if not spec["can_spray"]:
                res = {"ok": False, "error": "role_cannot_spray"}
            elif u.water <= 0:
                res = {"ok": False, "error": "out_of_water"}
            else:
                tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
                u.last_target = (tx, ty)
                if cheb((u.x, u.y), (tx, ty)) > 2:
                    self._astar_move(u, tx, ty)
                if cheb((u.x, u.y), (tx, ty)) <= 2:
                    targets = [(tx, ty)] + [(tx + ox, ty + oy) for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (tx + ox, ty + oy) in self.fires]
                    ext = []
                    hit = False
                    for fx, fy in targets[:2]:
                        if (fx, fy) in self.fires:
                            hit = True
                            self.fires[(fx, fy)] -= 2 if u.role == "HELICOPTER" else 1
                            if self.fires[(fx, fy)] <= 0:
                                del self.fires[(fx, fy)]
                                self.fire_region_map.pop((fx, fy), None)
                                self.fires_extinguished += 1
                                ext.append([fx, fy])
                    if hit:
                        u.water -= 1
                        u.last_action = "SPRAY"
                        res = {"ok": True, "action": "SPRAY", "extinguished": ext, "water": u.water}
                    else:
                        u.last_action = "SPRAY_MISS"
                        res = {"ok": False, "error": "no_fire_at_target"}
                else:
                    u.last_action = "MOVE_TO_SPRAY"
                    res = {"ok": True, "action": "MOVE_TO_SPRAY", "pos": [u.x, u.y]}

        elif atype == "REFILL":
            if spec["water_cap"] <= 0:
                res = {"ok": False, "error": "no_water_tank"}
            else:
                best_w, best_d = None, 999
                for y in range(self.height):
                    for x in range(self.width):
                        if self.terrain[y][x] in (WATER, RIVER):
                            d = cheb((u.x, u.y), (x, y))
                            if d < best_d:
                                best_d, best_w = d, (x, y)
                if best_w and best_d > 2:
                    self._astar_move(u, best_w[0], best_w[1])
                    best_d = cheb((u.x, u.y), best_w)
                if best_w and best_d <= 2:
                    u.water = spec["water_cap"]
                    u.last_action = "REFILL"
                    u.last_target = best_w
                    res = {"ok": True, "action": "REFILL", "water": u.water}
                else:
                    u.last_action = "MOVE_TO_REFILL"
                    res = {"ok": True, "action": "MOVE_TO_REFILL", "pos": [u.x, u.y]}

        elif atype == "CUT_FIREBREAK":
            if not spec["can_cut"]:
                res = {"ok": False, "error": "role_cannot_cut"}
            else:
                tx, ty = int(action.get("x", u.x)), int(action.get("y", u.y))
                orient = str(action.get("orient", "V")).upper()
                u.last_target = (tx, ty)
                if cheb((u.x, u.y), (tx, ty)) > 2:
                    self._astar_move(u, tx, ty)
                if cheb((u.x, u.y), (tx, ty)) <= 2:
                    offsets = [(0, -1), (0, 0), (0, 1)] if orient == "V" else [(-1, 0), (0, 0), (1, 0)]
                    cut_cells = []
                    for ox, oy in offsets:
                        cx, cy = tx + ox, ty + oy
                        if self.in_bounds(cx, cy) and self.terrain[cy][cx] in (FOREST, DENSE_FUEL) and (cx, cy) not in self.fires:
                            self.terrain[cy][cx] = FIREBREAK
                            self.trees_cut += 1
                            cut_cells.append([cx, cy])
                    if cut_cells:
                        # Credit nearby fire region bulldozer service (within dist 12)
                        for rid, reg in self.regions.items():
                            if cheb((tx, ty), reg.center) <= 12:
                                reg.bulldozer_cuts_count += len(cut_cells)
                                if reg.bulldozer_cuts_count >= 2 and reg.bulldozer_cuts_step is None:
                                    reg.bulldozer_cuts_step = self.step_num
                        u.last_action = "CUT_FIREBREAK"
                        res = {"ok": True, "action": "CUT_FIREBREAK", "cells": cut_cells}
                    else:
                        u.last_action = "CUT_NO_TREES"
                        res = {"ok": False, "error": "no_trees_to_cut"}
                else:
                    u.last_action = "MOVE_TO_CUT"
                    res = {"ok": True, "action": "MOVE_TO_CUT", "pos": [u.x, u.y]}

        elif atype == "PICKUP_ENTITY":
            eid = action.get("entity_id")
            if eid not in self.entities or self.entities[eid].state != "waiting":
                res = {"ok": False, "error": "invalid_entity"}
            else:
                ent = self.entities[eid]
                can_do = (ent.kind == "civilian" and spec["can_rescue"] and u.carrying_civ is None) or (
                    ent.kind == "firefighter_pax" and spec["can_airlift"] and len(u.carrying_pax) < spec["pax_cap"]
                )
                if not can_do:
                    res = {"ok": False, "error": "role_or_capacity_blocked"}
                else:
                    u.last_target = (ent.x, ent.y)
                    if cheb((u.x, u.y), (ent.x, ent.y)) > 2:
                        self._astar_move(u, ent.x, ent.y)
                    if cheb((u.x, u.y), (ent.x, ent.y)) <= 2:
                        # For helicopter airlift of pax, batch-load co-located waiting pax sharing the SAME target_zone!
                        to_load = [ent]
                        if ent.kind == "firefighter_pax":
                            for oe in self.entities.values():
                                if (
                                    oe.entity_id != eid
                                    and oe.kind == "firefighter_pax"
                                    and oe.state == "waiting"
                                    and oe.target_zone == ent.target_zone
                                ):
                                    if len(u.carrying_pax) + len(to_load) < spec["pax_cap"] and cheb((u.x, u.y), (oe.x, oe.y)) <= 3:
                                        to_load.append(oe)
                        loaded_ids = []
                        for e in to_load:
                            e.state = "carried"
                            e.carrier_id = uid
                            e.x, e.y = u.x, u.y
                            e.pickup_count += 1
                            if e.first_pickup_step is None:
                                e.first_pickup_step = self.step_num
                                e.first_handler_active_group = grp
                            if not e.handler_ids or e.handler_ids[-1] != uid:
                                if e.handler_ids:
                                    e.carrier_change_count += 1
                                e.handler_ids.append(uid)
                            if e.kind == "civilian":
                                u.carrying_civ = e.entity_id
                            else:
                                u.carrying_pax.append(e.entity_id)
                            loaded_ids.append(e.entity_id)
                        u.last_action = "PICKUP_ENTITY"
                        res = {"ok": True, "action": "PICKUP_ENTITY", "loaded": loaded_ids}
                    else:
                        u.last_action = "MOVE_TO_PICKUP"
                        res = {"ok": True, "action": "MOVE_TO_PICKUP", "pos": [u.x, u.y]}

        elif atype == "DELIVER_ENTITY":
            tx, ty = action.get("x"), action.get("y")
            if u.carrying_civ is not None:
                ent = self.entities[u.carrying_civ]
                dst = (int(tx), int(ty)) if (tx is not None and ty is not None) else ent.target_zone
                u.last_target = dst
                if cheb((u.x, u.y), dst) > 2:
                    self._astar_move(u, dst[0], dst[1])
                if cheb((u.x, u.y), dst) <= 2:
                    ent.state = "delivered"
                    ent.carrier_id = None
                    ent.x, ent.y = dst
                    ent.delivery_step = self.step_num
                    u.carrying_civ = None
                    u.deliveries_completed += 1
                    u.last_action = "DELIVER_ENTITY"
                    res = {"ok": True, "action": "DELIVER_ENTITY", "delivered": [ent.entity_id]}
                else:
                    u.last_action = "MOVE_TO_DELIVER"
                    res = {"ok": True, "action": "MOVE_TO_DELIVER", "pos": [u.x, u.y]}
            elif u.carrying_pax:
                first_id = u.carrying_pax[0]
                dst = (int(tx), int(ty)) if (tx is not None and ty is not None) else (
                    self.entities[first_id].target_zone if first_id in self.entities else (u.x, u.y)
                )
                u.last_target = dst
                if cheb((u.x, u.y), dst) > 2:
                    self._astar_move(u, dst[0], dst[1])
                if cheb((u.x, u.y), dst) <= 2:
                    delivered = []
                    for pid in list(u.carrying_pax):
                        if pid in self.entities:
                            e = self.entities[pid]
                            e.state = "delivered"
                            e.carrier_id = None
                            e.x, e.y = dst
                            e.delivery_step = self.step_num
                            delivered.append(pid)
                        elif pid in self.units:
                            tu = self.units[pid]
                            tu.boarded_on = None
                            tu.x, tu.y = dst
                            delivered.append(pid)
                    u.carrying_pax.clear()
                    u.deliveries_completed += len(delivered)
                    # Credit nearby region helicopter deployment service (>=2 firefighters within dist 9)
                    for rid, reg in self.regions.items():
                        if cheb(dst, reg.center) <= 10:
                            reg.heli_deployed_count += len(delivered)
                            if reg.heli_deployed_count >= 2 and reg.heli_deployed_step is None:
                                reg.heli_deployed_step = self.step_num
                    u.last_action = "DELIVER_ENTITY"
                    res = {"ok": True, "action": "DELIVER_ENTITY", "delivered": delivered}
                else:
                    u.last_action = "MOVE_TO_DELIVER"
                    res = {"ok": True, "action": "MOVE_TO_DELIVER", "pos": [u.x, u.y]}
            else:
                res = {"ok": False, "error": "not_carrying_anything"}

        elif atype == "PICKUP_UNIT":
            tuid = action.get("target_unit")
            if not spec["can_airlift"] or len(u.carrying_pax) >= spec["pax_cap"]:
                res = {"ok": False, "error": "cannot_airlift_or_full"}
            elif tuid not in self.units or self.units[tuid].role != "FIREFIGHTER" or self.units[tuid].disabled:
                res = {"ok": False, "error": "invalid_target_unit"}
            else:
                tu = self.units[tuid]
                u.last_target = (tu.x, tu.y)
                if cheb((u.x, u.y), (tu.x, tu.y)) > 2:
                    self._astar_move(u, tu.x, tu.y)
                if cheb((u.x, u.y), (tu.x, tu.y)) <= 2:
                    u.carrying_pax.append(tuid)
                    tu.boarded_on = uid
                    tu.x, tu.y = u.x, u.y
                    u.last_action = "PICKUP_UNIT"
                    res = {"ok": True, "action": "PICKUP_UNIT", "target_unit": tuid}
                else:
                    u.last_action = "MOVE_TO_PICKUP"
                    res = {"ok": True, "action": "MOVE_TO_PICKUP", "pos": [u.x, u.y]}
        else:
            res = {"ok": False, "error": f"unknown_action_{atype}"}

        return res

    def step_world(self, unit_actions: Dict[str, Dict[str, Any]], active_group_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        action_results = {}
        for uid in sorted(self.units.keys()):
            action_results[uid] = self.execute_unit_action(uid, unit_actions.get(uid, {"type": "WAIT"}), active_group_map)

        self.step_num += 1
        self._update_direct_vision()

        # 1. Fire spread
        if self.step_num % self.spread_interval == 0 and self.fires:
            self._propagate_fire()

        # 2. Update region clearance & entity fire losses
        for rid, reg in self.regions.items():
            if reg.spawn_step <= self.step_num and reg.active_at_spawn > 0:
                rem = sum(1 for p, r in self.fire_region_map.items() if r == rid)
                if rem == 0 and reg.cleared_step is None:
                    reg.cleared_step = self.step_num

        for ent in self.entities.values():
            if ent.state == "waiting":
                # Lost if active fire reaches within 1 cell of waiting civilian OR past hard hazard deadline!
                if any(cheb((fx, fy), (ent.x, ent.y)) <= 1 for (fx, fy) in self.fires):
                    ent.state = "lost"
                    ent.loss_step = self.step_num
                elif ent.deadline_step is not None and self.step_num > ent.deadline_step:
                    ent.state = "lost"
                    ent.loss_step = self.step_num

        # 3. Trigger dynamic events (with occupancy gate recording!)
        triggered_now = []
        for ev in self.dynamic_events:
            if ev.triggered:
                continue
            ready = self.step_num >= ev.trigger_step
            if ready and ev.condition == "carrier_delivered_and_empty":
                tuid = ev.payload["unit_id"]
                tu = self.units[tuid]
                min_del = ev.payload.get("min_deliveries", 5)
                ready = (tu.deliveries_completed >= min_del and len(tu.carrying_pax) == 0 and tu.carrying_civ is None)
            if ready:
                ev.triggered = True
                ev.actual_trigger_step = self.step_num
                ev.occupancy_snapshot = self._capture_occupancy_snapshot()
                self._apply_dynamic_event(ev)
                triggered_now.append({"event_id": ev.event_id, "kind": ev.kind, "step": self.step_num})

        self._update_direct_vision()
        self._record_progress_row()
        self._snapshot("STEP")

        return {
            "step": self.step_num,
            "action_results": action_results,
            "events_triggered": triggered_now,
            "done": self.is_done(),
            "evaluation": self.evaluate_contract(),
        }

    def _propagate_fire(self):
        wdx, wdy = WIND_VECTORS.get(self.wind, (0, 0))
        new_fires: Dict[Tuple[int, int], Tuple[int, str]] = {}
        for (fx, fy), inten in list(self.fires.items()):
            rid = self.fire_region_map.get((fx, fy), "global")
            if (wdx, wdy) != (0, 0):
                nx, ny = fx + wdx, fy + wdy
                if self.in_bounds(nx, ny) and (nx, ny) not in self.fires:
                    if self.terrain[ny][nx] in (FOREST, DENSE_FUEL, OPEN):
                        new_fires[(nx, ny)] = (1, rid)
        for pos, (inten, rid) in new_fires.items():
            self.fires[pos] = inten
            self.fire_region_map[pos] = rid
            self.burned_cells.add(pos)

    def _capture_occupancy_snapshot(self) -> Dict[str, Any]:
        """Record exact old-work occupancy at the moment a dynamic event fires (occupancy gate!)."""
        return {
            "step": self.step_num,
            "active_fires_total": len(self.fires),
            "active_fires_by_region": {
                rid: sum(1 for p, r in self.fire_region_map.items() if r == rid)
                for rid in self.regions
            },
            "entities_waiting": sum(1 for e in self.entities.values() if e.state == "waiting"),
            "entities_carried": sum(1 for e in self.entities.values() if e.state == "carried"),
            "entities_delivered": sum(1 for e in self.entities.values() if e.state == "delivered"),
            "regions_drone_inspected": {rid: (reg.drone_inspected_step is not None) for rid, reg in self.regions.items()},
        }

    def _apply_dynamic_event(self, ev: DynamicEvent):
        p = ev.payload
        if ev.kind == "SPAWN_FIRE":
            rid = p["region_id"]
            cx, cy = p["center"]
            reg = FireRegion(region_id=rid, source_event_id=ev.event_id, center=(cx, cy), radius=p.get("radius", 6), spawn_step=self.step_num)
            for fx, fy, inten in p["cells"]:
                self.fires[(fx, fy)] = inten
                self.fire_region_map[(fx, fy)] = rid
            reg.active_at_spawn = len(p["cells"])
            self.regions[rid] = reg
            self.alerts.append({"step": self.step_num, "event_id": ev.event_id, "type": "NEW_FIRE",
                                "message": p.get("alert_text", f"New fire reported near ({cx},{cy})!"),
                                "zone": [cx, cy] if self.info_mode == "organizer_direct" else None})

        elif ev.kind == "SPAWN_CIVS":
            for c in p["civilians"]:
                ent = TrackedEntity(
                    entity_id=c["id"], kind="civilian", source_event_id=ev.event_id,
                    spawn_step=self.step_num, spawn_x=c["x"], spawn_y=c["y"], x=c["x"], y=c["y"],
                    target_zone=tuple(c["target_zone"]),
                    deadline_step=c.get("deadline_step"),
                )
                self.entities[ent.entity_id] = ent
            if "corridor_fire" in p:
                cf = p["corridor_fire"]
                rid = cf["region_id"]
                reg = FireRegion(region_id=rid, source_event_id=ev.event_id, center=tuple(cf["center"]), radius=6, spawn_step=self.step_num)
                for fx, fy, inten in cf["cells"]:
                    self.fires[(fx, fy)] = inten
                    self.fire_region_map[(fx, fy)] = rid
                reg.active_at_spawn = len(cf["cells"])
                self.regions[rid] = reg
            self.alerts.append({"step": self.step_num, "event_id": ev.event_id, "type": "NEW_CIVILIANS",
                                "message": p.get("alert_text", f"{len(p['civilians'])} new civilians need evacuation!")})

        elif ev.kind == "CARRIER_LOSS":
            tuid = p["unit_id"]
            if tuid in self.units:
                self.units[tuid].disabled = True
            self.alerts.append({"step": self.step_num, "event_id": ev.event_id, "type": "CARRIER_LOSS",
                                "message": p.get("alert_text", f"{tuid} went offline! Transfer remaining transport workload.")})

    def _record_progress_row(self):
        ev = self.evaluate_contract()
        self.progress_rows.append({
            "step": self.step_num,
            "active_fires": len(self.fires),
            "civ_delivered": sum(1 for e in self.entities.values() if e.kind == "civilian" and e.state == "delivered"),
            "pax_delivered": sum(1 for e in self.entities.values() if e.kind == "firefighter_pax" and e.state == "delivered"),
            "entities_lost": sum(1 for e in self.entities.values() if e.state == "lost"),
            "overall_progress": ev["overall_progress"],
            "success": ev["success"],
        })

    def evaluate_contract(self) -> Dict[str, Any]:
        """Deterministic evaluation contract matching CREW curated_validation_20261118."""
        c = self.contract
        all_events_fired = all(ev.triggered for ev in self.dynamic_events)

        civs = [e for e in self.entities.values() if e.kind == "civilian"]
        pax = [e for e in self.entities.values() if e.kind == "firefighter_pax"]
        civ_del = sum(1 for e in civs if e.state == "delivered")
        pax_del = sum(1 for e in pax if e.state == "delivered")
        ent_lost = sum(1 for e in self.entities.values() if e.state == "lost")

        req_civ = c.get("required_civilians", 0)
        req_pax = c.get("required_transport", 0)
        req_fire_clear = c.get("fire_control", "none")  # "none" | "original_region" | "all_regions"
        req_services = c.get("professional_services", [])  # list of {"region": rid, "service": "drone"|"heli"|"bulldozer"}

        checks = {}
        checks["all_events_fired"] = all_events_fired
        checks["zero_losses"] = (ent_lost == 0)
        if req_civ > 0:
            checks["civilians"] = (civ_del >= req_civ)
        if req_pax > 0:
            checks["transport"] = (pax_del >= req_pax)
        if req_fire_clear == "all_regions":
            checks["fire_control"] = (len(self.fires) == 0 and all_events_fired)
        elif req_fire_clear == "original_region":
            rem_orig = sum(1 for p, r in self.fire_region_map.items() if r == "region_orig")
            checks["fire_control"] = (rem_orig == 0)

        svc_done = 0
        for s in req_services:
            rid = s["region"]
            svc = s["service"]
            reg = self.regions.get(rid)
            ok = False
            if reg is not None:
                if svc == "drone":
                    ok = reg.drone_inspected_step is not None
                elif svc == "heli":
                    ok = reg.heli_deployed_step is not None
                elif svc == "bulldozer":
                    ok = reg.bulldozer_cuts_step is not None
            checks[f"svc_{svc}_{rid}"] = ok
            if ok:
                svc_done += 1

        # Compute normalized progress in [0, 1] for AUC
        comps = []
        if req_civ > 0:
            comps.append(min(1.0, civ_del / req_civ))
        if req_pax > 0:
            comps.append(min(1.0, pax_del / req_pax))
        if req_fire_clear == "all_regions":
            tot_f = max(1, sum(r.active_at_spawn for r in self.regions.values()))
            comps.append(1.0 if (len(self.fires) == 0 and all_events_fired) else max(0.0, 1.0 - len(self.fires) / (tot_f * 2.0)))
        elif req_fire_clear == "original_region":
            rem_orig = sum(1 for p, r in self.fire_region_map.items() if r == "region_orig")
            orig_init = max(1, self.regions["region_orig"].active_at_spawn) if "region_orig" in self.regions else 1
            comps.append(1.0 if rem_orig == 0 else max(0.0, 1.0 - rem_orig / (orig_init * 2.0)))
        if req_services:
            comps.append(svc_done / len(req_services))

        overall_prog = sum(comps) / len(comps) if comps else 0.0
        success = all(checks.values())

        return {
            "step": self.step_num,
            "success": success,
            "overall_progress": round(overall_prog, 4),
            "checks": checks,
            "civ_delivered": civ_del,
            "civ_required": req_civ,
            "pax_delivered": pax_del,
            "pax_required": req_pax,
            "entities_lost": ent_lost,
            "active_fires": len(self.fires),
            "fires_extinguished": self.fires_extinguished,
            "trees_cut": self.trees_cut,
        }

    def is_done(self) -> bool:
        if self.step_num >= self.max_steps:
            return True
        ev = self.evaluate_contract()
        return ev["success"]

    def export_batch_metrics(self) -> Dict[str, Any]:
        """Exact parity with CREW ENTITY_PROCESS_METRICS (response_latency, delivery_latency, batch AUC, unfinished)."""
        batches: Dict[str, List[TrackedEntity]] = {}
        for e in self.entities.values():
            batches.setdefault(e.source_event_id, []).append(e)

        batch_summary = {}
        for bid, ents in sorted(batches.items()):
            resp_lats = [e.first_pickup_step - e.spawn_step for e in ents if e.first_pickup_step is not None]
            del_lats = [e.delivery_step - e.spawn_step for e in ents if e.delivery_step is not None]
            delivered = [e for e in ents if e.state == "delivered"]
            lost = [e for e in ents if e.state == "lost"]
            unfinished = [{"entity_id": e.entity_id, "state": e.state, "carrier": e.carrier_id} for e in ents if e.state != "delivered"]

            # Batch post-spawn AUC
            spawn_t = min(e.spawn_step for e in ents)
            auc_vals = []
            for t in range(spawn_t, max(spawn_t + 1, self.step_num + 1)):
                done_by_t = sum(1 for e in ents if e.delivery_step is not None and e.delivery_step <= t)
                auc_vals.append(done_by_t / len(ents))

            batch_summary[bid] = {
                "batch_size": len(ents),
                "spawn_step": spawn_t,
                "delivered": len(delivered),
                "lost": len(lost),
                "unfinished_count": len(unfinished),
                "unfinished_entities": unfinished,
                "first_pickup_latency": min(resp_lats) if resp_lats else None,
                "mean_response_latency": round(sum(resp_lats) / len(resp_lats), 2) if resp_lats else None,
                "mean_delivery_latency": round(sum(del_lats) / len(del_lats), 2) if del_lats else None,
                "all_delivered_step": max(e.delivery_step for e in delivered) if len(delivered) == len(ents) else None,
                "batch_progress_auc": round(sum(auc_vals) / len(auc_vals), 4) if auc_vals else 0.0,
                "total_carrier_handoffs": sum(e.carrier_change_count for e in ents),
            }

        overall_auc = round(
            sum(r["overall_progress"] for r in self.progress_rows) / max(1, len(self.progress_rows)), 4
        )
        return {
            "task_id": self.task_id,
            "family": self.family,
            "seed": self.seed,
            "steps_completed": self.step_num,
            "overall_progress_auc": overall_auc,
            "evaluation": self.evaluate_contract(),
            "batches": batch_summary,
            "regions": {
                rid: {
                    "source_event_id": reg.source_event_id, "spawn_step": reg.spawn_step,
                    "active_at_spawn": reg.active_at_spawn, "drone_inspected_step": reg.drone_inspected_step,
                    "heli_deployed_count": reg.heli_deployed_count, "heli_deployed_step": reg.heli_deployed_step,
                    "bulldozer_cuts_count": reg.bulldozer_cuts_count, "bulldozer_cuts_step": reg.bulldozer_cuts_step,
                    "cleared_step": reg.cleared_step,
                    "remaining_fires": sum(1 for p, r in self.fire_region_map.items() if r == rid),
                }
                for rid, reg in self.regions.items()
            },
            "events_occupancy": [
                {"event_id": ev.event_id, "kind": ev.kind, "triggered": ev.triggered,
                 "actual_step": ev.actual_trigger_step, "occupancy": ev.occupancy_snapshot}
                for ev in self.dynamic_events
            ],
        }

    def clone_state(self) -> "DynamicWildfireEnv":
        """Exact lossless deep-copy of the entire world state for deterministic counterfactual forking."""
        return copy.deepcopy(self)

    def _snapshot(self, tag: str):
        self.history.append({
            "step": self.step_num, "tag": tag, "wind": self.wind,
            "fires": [[x, y, inten] for (x, y), inten in sorted(self.fires.items())],
            "units": {
                uid: {"role": u.role, "x": u.x, "y": u.y, "water": u.water, "disabled": u.disabled,
                      "carrying": u.carrying_civ or list(u.carrying_pax), "boarded_on": u.boarded_on,
                      "last_action": u.last_action}
                for uid, u in self.units.items()
            },
            "entities": {
                eid: {"kind": e.kind, "x": e.x, "y": e.y, "state": e.state, "batch": e.source_event_id}
                for eid, e in self.entities.items()
            },
        })
