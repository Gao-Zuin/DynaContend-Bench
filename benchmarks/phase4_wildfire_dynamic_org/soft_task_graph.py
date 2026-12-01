#!/usr/bin/env python3
"""SoftTaskGraph Organizational Layer for 4-Arm Decoupled Evaluation.

Implements exact structural parity with CREW's SoftTaskGraph & METRICS.zh-CN.md:
  - Arm 1: Fixed_Org_Reassign         (fixed subgroups, multi-hop routing, NL reports only)
  - Arm 2: Fixed_Org_Ledger           (fixed subgroups, multi-hop routing, grounded closure ledger)
  - Arm 3: Flat_Broadcast_Ledger      (no subgroup boundaries, O(N^2) all-to-all broadcast + ledger)
  - Arm 4: Dynamic_Hypergraph_Ledger  (dynamic edge split/merge, scarce-specialist overlapping bridge + ledger)

Tracks exact topology metrics:
  - graph_commits, structure_changes (ignoring edge-ID renames!), edge_identity_only_changes
  - active_assignment_changes, overlapping_bridge_steps
  - shortest_hop_distance(u, v) under current topology + multi-hop delivery counts.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class Hyperedge:
    edge_id: str
    objective: str
    leader: str
    members: List[str] = field(default_factory=list)


class SoftTaskGraph:
    """Versioned collaboration hypergraph with overlapping bridge membership & routing audit."""

    def __init__(self, initial_edges: Dict[str, Dict[str, Any]], allow_restructure: bool = False, flat_mode: bool = False):
        self.allow_restructure = allow_restructure
        self.flat_mode = flat_mode
        self.edges: Dict[str, Hyperedge] = {}
        for eid, spec in initial_edges.items():
            self.edges[eid] = Hyperedge(
                edge_id=eid,
                objective=spec["objective"],
                leader=spec["leader"],
                members=sorted(set(spec["members"])),
            )
        # Each agent has one primary active_edge (but can belong to multiple edges as an overlapping bridge!)
        self.active_edge: Dict[str, str] = {}
        for eid, e in self.edges.items():
            for m in e.members:
                self.active_edge.setdefault(m, eid)

        self.valid_units: Set[str] = {m for e in self.edges.values() for m in e.members}
        self.version = 0
        self.graph_commits = 0
        self.structure_changes = 0
        self.edge_identity_only_changes = 0
        self.active_assignment_changes = 0
        self.commit_log: List[Dict[str, Any]] = []
        self.total_messages_sent = 0
        self.total_recipient_deliveries = 0
        self.cross_group_relays = 0
        self.routing_mode_counts: Dict[str, int] = {"all": 0, "edge": 0, "direct": 0, "multi_target": 0, "fallback": 0}

    def _canonical_signature(self) -> Set[Tuple[str, Tuple[str, ...]]]:
        """Canonical structural signature ignoring edge_id names (CREW METRICS.zh-CN.md parity)."""
        return {(e.leader, tuple(sorted(e.members))) for e in self.edges.values()}

    def get_overlapping_members(self) -> List[str]:
        counts: Dict[str, int] = {}
        for e in self.edges.values():
            for m in e.members:
                counts[m] = counts.get(m, 0) + 1
        return sorted(m for m, c in counts.items() if c >= 2)

    def commit_update(
        self,
        step: int,
        new_edges_spec: Dict[str, Dict[str, Any]],
        new_active: Optional[Dict[str, str]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Apply organizer update; in fixed mode, ONLY objective text updates are allowed (no membership/leader changes!)."""
        self.graph_commits += 1
        before_sig = self._canonical_signature()
        before_ids = set(self.edges.keys())
        before_active = dict(self.active_edge)

        if not self.allow_restructure:
            # Fixed org: preserve exact members & leaders, only allow updating objective descriptions!
            for eid, spec in new_edges_spec.items():
                if eid in self.edges and "objective" in spec:
                    self.edges[eid].objective = str(spec["objective"])
            entry = {
                "step": step, "version": self.version, "applied_restructure": False,
                "reason": reason, "note": "fixed_org_objective_reassign_only",
            }
            self.commit_log.append(entry)
            return entry

        # Dynamic hypergraph mode: allow full member migration, overlapping bridges, new/merged edges, leader swap!
        updated: Dict[str, Hyperedge] = {}
        for eid, spec in new_edges_spec.items():
            mems = sorted({m for m in spec.get("members", []) if m in self.valid_units})
            if not mems:
                continue
            ldr = spec.get("leader") if spec.get("leader") in mems else mems[0]
            updated[eid] = Hyperedge(edge_id=eid, objective=str(spec.get("objective", "")), leader=ldr, members=mems)
        if updated:
            self.edges = updated

        if new_active:
            for uid, eid in new_active.items():
                if eid in self.edges and uid in self.edges[eid].members:
                    self.active_edge[uid] = eid
        # Ensure every member has a valid active edge
        for eid, e in self.edges.items():
            for m in e.members:
                if self.active_edge.get(m) not in self.edges or m not in self.edges[self.active_edge[m]].members:
                    self.active_edge[m] = eid

        after_sig = self._canonical_signature()
        after_ids = set(self.edges.keys())
        struct_changed = (after_sig != before_sig)
        id_only_changed = (not struct_changed) and (after_ids != before_ids)
        active_changed = (self.active_edge != before_active)

        if struct_changed:
            self.structure_changes += 1
            self.version += 1
        elif id_only_changed:
            self.edge_identity_only_changes += 1
        if active_changed:
            self.active_assignment_changes += 1

        entry = {
            "step": step, "version": self.version, "applied_restructure": struct_changed,
            "id_only_change": id_only_changed, "active_changed": active_changed,
            "overlapping_members": self.get_overlapping_members(), "reason": reason,
        }
        self.commit_log.append(entry)
        return entry

    def direct_neighbors(self, uid: str, all_units: List[str]) -> List[str]:
        """Return legal 1-hop communication recipients for `uid` under current topology."""
        if self.flat_mode:
            return [u for u in all_units if u != uid]
        nbrs: Set[str] = set()
        # 1. All members of any hyperedge containing `uid` (this is how overlapping bridge shrinks 3 hops -> 1 hop!)
        for e in self.edges.values():
            if uid in e.members:
                nbrs.update(e.members)
        # 2. Leaders can talk to other hyperedge leaders (cross-group LEADER channel)
        leaders = {e.leader for e in self.edges.values()}
        if uid in leaders:
            nbrs.update(leaders)
        nbrs.discard(uid)
        return sorted(nbrs)

    def shortest_hops(self, src: str, dst: str, all_units: List[str]) -> int:
        """Graph-theoretic shortest hop distance from `src` to `dst` under current topology."""
        if src == dst:
            return 0
        if self.flat_mode:
            return 1
        q = deque([(src, 0)])
        seen = {src}
        while q:
            cur, d = q.popleft()
            for nb in self.direct_neighbors(cur, all_units):
                if nb == dst:
                    return d + 1
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, d + 1))
        return 99

    def route_message_detailed(self, sender: str, channel: Any, all_units: List[str]) -> Tuple[List[str], str]:
        """Route message supporting ALL, group/edge ID, single UID, or list/comma-separated targets.

        Returns (recipients, route_mode) where route_mode in {'all', 'edge', 'direct', 'multi_target', 'fallback'}.
        Group/edge routing restricts delivery strictly to members of that edge (preventing bridge spillover!).
        """
        self.total_messages_sent += 1
        nbrs = self.direct_neighbors(sender, all_units)
        nbr_set = set(nbrs)

        if self.flat_mode:
            self.routing_mode_counts["all"] += 1
            self.total_recipient_deliveries += len(nbrs)
            return nbrs, "all"

        # Normalize target token(s)
        if isinstance(channel, list):
            tokens = [str(x).strip() for x in channel if str(x).strip()]
        else:
            raw = str(channel or "ALL").strip()
            tokens = [t.strip() for t in raw.split(",") if t.strip()]

        if not tokens or any(t.upper() == "ALL" for t in tokens):
            self.routing_mode_counts["all"] += 1
            self.total_recipient_deliveries += len(nbrs)
            return nbrs, "all"

        # Case-insensitive lookup for sender's own edges & legal neighbor UIDs
        my_edge_map = {eid.lower(): e for eid, e in self.edges.items() if sender in e.members}
        uid_map = {u.upper(): u for u in nbrs}

        resolved: Set[str] = set()
        used_edge = False
        used_direct = False
        for tok in tokens:
            tl = tok.lower()
            tu = tok.upper()
            if tl in my_edge_map:
                e = my_edge_map[tl]
                resolved.update(m for m in e.members if m != sender and m in nbr_set)
                used_edge = True
            elif tu in uid_map:
                resolved.add(uid_map[tu])
                used_direct = True

        if resolved:
            recips = sorted(resolved)
            if len(tokens) > 1 or (used_edge and used_direct):
                mode = "multi_target"
            elif used_edge:
                mode = "edge"
            else:
                mode = "direct"
            self.routing_mode_counts[mode] += 1
            self.total_recipient_deliveries += len(recips)
            return recips, mode

        # Explicit tracked fallback if model named an invalid/non-neighbor recipient
        self.routing_mode_counts["fallback"] += 1
        self.total_recipient_deliveries += len(nbrs)
        return nbrs, "fallback"

    def route_message(self, sender: str, channel: Any, all_units: List[str]) -> List[str]:
        """Backward-compatible wrapper returning legal recipients & updating delivery stats."""
        recips, _ = self.route_message_detailed(sender, channel, all_units)
        return recips

    def valid_msg_targets(self, uid: str, all_units: List[str]) -> List[str]:
        if self.flat_mode:
            return ["ALL"] + [u for u in all_units if u != uid]
        my_eids = sorted(eid for eid, e in self.edges.items() if uid in e.members)
        nbrs = self.direct_neighbors(uid, all_units)
        return ["ALL"] + my_eids + nbrs

    def render_for_agent(self, uid: str, all_units: List[str]) -> str:
        if self.flat_mode:
            return (
                f"Topology=FLAT_ALL_TO_ALL (can message all {len(all_units)-1} peers directly). "
                f"ValidMsgTo=['ALL', <any UID>]"
            )
        my_edges = [f"{e.edge_id}(leader={e.leader}, members={e.members}, obj='{e.objective}')"
                    for e in self.edges.values() if uid in e.members]
        ov = self.get_overlapping_members()
        leaders = {e.leader for e in self.edges.values()}
        peer_leaders = sorted(leaders - {uid}) if uid in leaders else []
        ldr_note = f" | CrossGroupLeaderLinks={peer_leaders}" if peer_leaders else ""
        return (
            f"Topology={'DYNAMIC_HYPERGRAPH' if self.allow_restructure else 'FIXED_GROUPS'} (v{self.version}): "
            f"YourEdges=[{'; '.join(my_edges)}] | DirectContacts={self.direct_neighbors(uid, all_units)}{ldr_note} | "
            f"BridgeMembers={ov} | ValidMsgTo={self.valid_msg_targets(uid, all_units)}"
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "allow_restructure": self.allow_restructure,
            "flat_mode": self.flat_mode,
            "final_version": self.version,
            "graph_commits": self.graph_commits,
            "structure_changes": self.structure_changes,
            "edge_identity_only_changes": self.edge_identity_only_changes,
            "active_assignment_changes": self.active_assignment_changes,
            "final_overlapping_members": self.get_overlapping_members(),
            "total_messages_sent": self.total_messages_sent,
            "total_recipient_deliveries": self.total_recipient_deliveries,
            "routing_mode_counts": dict(self.routing_mode_counts),
        }
