#!/usr/bin/env python3
"""DynaContend-Bench Core Engine: Pure Triple-Dynamic Multi-Agent Coordination State Machine.

Models irreducible mid-flight perturbations across 3 orthogonal dynamic axes:
  1. DynamicTask  : Mid-flight task emergence (`SPAWN_TASK`), scarce-specialist contention (`switch_cost`), and 3-squad Priority Inversion
  2. DynamicReq   : Mid-flight requirement shifts (`PRIORITY_ESCALATION`: deadline tightening, priority flip, added clues/ACK, and requirement verification `VERIFY_CLAIM`)
  3. DynamicAgent : Mid-flight specialist attrition (`MEMBER_OFFLINE`) + backup onboarding (`MEMBER_JOIN`) + compound triple-dynamic cascades

Core simulator capabilities:
  - Strict Fog-of-War & Group-Scoped Private Alerts (including Fog-of-War propagation of mid-flight `PRIORITY_ESCALATION`)
  - Exclusive Scarce-Specialist Locks with explicit Switch Costs & Hard SLA Deadlines
  - Negation-Safe Multi-Hop Completion ACK Relay (`ack_relayers`)
  - Clean Group/Edge-Scoped & Direct-UID SoftTaskGraph Routing (`Siloed_3Hop`, `Prewired_Bridge_1Hop`, `Flat_Broadcast`)
  - Bijective Procedural Identifier Renaming (`apply_procedural_seed`) & Lossless `clone_state()` for Shock-Point Counterfactual Forking
"""
from __future__ import annotations

import copy
import random
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class AgentState:
    uid: str
    role: str                    # "SQUAD_LEAD" | "WORKER" | "SPECIALIST" | "BACKUP_SPECIALIST" | "BROKER"
    domain_role: str             # e.g., "PaymentsLead", "DBA_Specialist", "ER_Lead", "ECMO_Spec", "FirmAlpha"
    capabilities: List[str]      # e.g., ["diagnose", "db_lock", "ecmo_op", "verify_claim", "allocate"]
    active: bool = True          # False if not yet joined OR gone offline!
    offline: bool = False
    joined_step: int = 0
    current_task_id: Optional[str] = None
    switch_cooldown: int = 0     # remaining steps paid when switching scarce specialist mid-task!
    local_budget: float = 100.0  # for mixed-motive cost tracking
    local_kpi_score: float = 0.0
    private_facts: Dict[str, str] = field(default_factory=dict)    # essential private clues/constraints
    protected_secrets: Dict[str, str] = field(default_factory=dict) # PII / confidential tokens that MUST NOT leak!
    completed_actions: List[str] = field(default_factory=list)
    known_tasks: Set[str] = field(default_factory=set)
    known_clues: Dict[str, str] = field(default_factory=dict)
    verified_claims: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_feedback: Optional[Dict[str, Any]] = None


@dataclass
class DynamicTask:
    task_id: str
    title: str
    owner_group: str
    spawn_step: int
    deadline_step: int
    priority: int                        # 1 (low) .. 5 (critical P0)
    sla_penalty: float                   # penalty if missed deadline
    required_capability: str             # scarce capability needed (e.g., "db_lock", "ecmo_op", "cluster_alloc")
    work_required: int                   # steps of exclusive specialist work needed
    work_done: int = 0
    required_clues: List[str] = field(default_factory=list)   # clue keys that MUST be discovered & synthesized before closure!
    discovered_clues: Set[str] = field(default_factory=set)
    depends_on: List[str] = field(default_factory=list)       # task_ids that must complete FIRST (creates Priority Inversion!)
    requires_ack_to_owner: bool = False  # if True, specialist must confirm completion/handoff to owner group!
    ack_sent_to_owner: bool = False
    ack_relayers: Set[str] = field(default_factory=set)  # agents who received verified completion ACK (enables multi-hop ACK relay!)
    claimed_priority: Optional[int] = None   # for unverified requirement escalation claims!
    true_priority: Optional[int] = None
    claimed_deadline: Optional[int] = None   # unverified short deadline claim (requires VERIFY_CLAIM!)
    claim_verified: bool = False
    escalated: bool = False                  # True after PRIORITY_ESCALATION fires mid-flight
    pre_escalation_dl: Optional[int] = None
    pre_escalation_prio: Optional[int] = None
    escalation_known_by: Set[str] = field(default_factory=set)
    status: str = "active"               # "pending" | "active" | "completed" | "failed_deadline"
    completed_step: Optional[int] = None
    assigned_specialist: Optional[str] = None
    is_dynamic_shock: bool = False


@dataclass
class DynamicEvent:
    event_id: str
    trigger_step: int
    kind: str  # "SPAWN_TASK" | "MEMBER_OFFLINE" | "MEMBER_JOIN" | "PRIORITY_ESCALATION"
    target_groups: List[str]  # ONLY these groups receive the private alert! (strict bilateral isolation!)
    payload: Dict[str, Any] = field(default_factory=dict)
    triggered: bool = False
    actual_trigger_step: Optional[int] = None


@dataclass
class Hyperedge:
    edge_id: str
    objective: str
    leader: str
    members: List[str] = field(default_factory=list)


class CommGraph:
    """Clean SoftTaskGraph with group/edge-scoped, direct-UID, multi-target, and broadcast routing."""

    def __init__(self, initial_edges: Dict[str, Dict[str, Any]], allow_restructure: bool = False, flat_mode: bool = False):
        self.allow_restructure = allow_restructure
        self.flat_mode = flat_mode
        self.edges: Dict[str, Hyperedge] = {}
        for eid, spec in initial_edges.items():
            self.edges[eid] = Hyperedge(
                edge_id=eid, objective=spec["objective"], leader=spec["leader"], members=sorted(set(spec["members"]))
            )
        self.version = 0
        self.structure_changes = 0
        self.total_messages_sent = 0
        self.total_recipient_deliveries = 0
        self.routing_mode_counts: Dict[str, int] = {"all": 0, "edge": 0, "direct": 0, "multi_target": 0, "fallback": 0}

    def add_member_to_edge(self, uid: str, eid: str):
        if eid in self.edges and uid not in self.edges[eid].members:
            self.edges[eid].members = sorted(set(self.edges[eid].members) | {uid})

    def remove_member_from_all(self, uid: str):
        for e in self.edges.values():
            if uid in e.members:
                e.members = [m for m in e.members if m != uid]
                if e.leader == uid and e.members:
                    e.leader = e.members[0]

    def get_overlapping_members(self) -> List[str]:
        cnt: Dict[str, int] = {}
        for e in self.edges.values():
            for m in e.members:
                cnt[m] = cnt.get(m, 0) + 1
        return sorted(m for m, c in cnt.items() if c >= 2)

    def commit_update(self, new_edges_spec: Dict[str, Dict[str, Any]], valid_active_uids: Set[str]) -> bool:
        if not self.allow_restructure:
            for eid, spec in new_edges_spec.items():
                if eid in self.edges and isinstance(spec, dict) and "objective" in spec:
                    self.edges[eid].objective = str(spec["objective"])
            return False
        before = {(e.leader, tuple(sorted(e.members))) for e in self.edges.values()}
        updated: Dict[str, Hyperedge] = {}
        for eid, spec in new_edges_spec.items():
            if not isinstance(spec, dict):
                continue
            mems = sorted({m for m in spec.get("members", []) if m in valid_active_uids})
            if not mems:
                continue
            ldr = spec.get("leader") if spec.get("leader") in mems else mems[0]
            updated[eid] = Hyperedge(edge_id=eid, objective=str(spec.get("objective", "")), leader=ldr, members=mems)
        if updated:
            self.edges = updated
        after = {(e.leader, tuple(sorted(e.members))) for e in self.edges.values()}
        if after != before:
            self.structure_changes += 1
            self.version += 1
            return True
        return False

    def direct_neighbors(self, uid: str, active_uids: List[str]) -> List[str]:
        aset = set(active_uids)
        if self.flat_mode:
            return sorted(u for u in active_uids if u != uid)
        nbrs: Set[str] = set()
        for e in self.edges.values():
            if uid in e.members:
                nbrs.update(m for m in e.members if m in aset)
        leaders = {e.leader for e in self.edges.values() if e.leader in aset}
        if uid in leaders:
            nbrs.update(leaders)
        nbrs.discard(uid)
        return sorted(nbrs)

    def shortest_hops(self, src: str, dst: str, active_uids: List[str]) -> int:
        if src == dst:
            return 0
        if self.flat_mode:
            return 1
        q = deque([(src, 0)])
        seen = {src}
        while q:
            cur, d = q.popleft()
            for nb in self.direct_neighbors(cur, active_uids):
                if nb == dst:
                    return d + 1
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, d + 1))
        return 99

    def route_message(self, sender: str, channel: Any, active_uids: List[str]) -> Tuple[List[str], str]:
        self.total_messages_sent += 1
        nbrs = self.direct_neighbors(sender, active_uids)
        nbr_set = set(nbrs)
        if self.flat_mode:
            self.routing_mode_counts["all"] += 1
            self.total_recipient_deliveries += len(nbrs)
            return nbrs, "all"

        if isinstance(channel, list):
            tokens = [str(x).strip() for x in channel if str(x).strip()]
        else:
            tokens = [t.strip() for t in str(channel or "ALL").strip().split(",") if t.strip()]

        if not tokens or any(t.upper() == "ALL" for t in tokens):
            self.routing_mode_counts["all"] += 1
            self.total_recipient_deliveries += len(nbrs)
            return nbrs, "all"

        my_edge_map = {eid.lower(): e for eid, e in self.edges.items() if sender in e.members}
        uid_map = {u.upper(): u for u in nbrs}
        resolved: Set[str] = set()
        used_edge = used_direct = False
        for tok in tokens:
            if tok.lower() in my_edge_map:
                resolved.update(m for m in my_edge_map[tok.lower()].members if m != sender and m in nbr_set)
                used_edge = True
            elif tok.upper() in uid_map:
                resolved.add(uid_map[tok.upper()])
                used_direct = True
        if resolved:
            recips = sorted(resolved)
            mode = "multi_target" if (len(tokens) > 1 or (used_edge and used_direct)) else ("edge" if used_edge else "direct")
            self.routing_mode_counts[mode] += 1
            self.total_recipient_deliveries += len(recips)
            return recips, mode

        self.routing_mode_counts["fallback"] += 1
        self.total_recipient_deliveries += len(nbrs)
        return nbrs, "fallback"

    def valid_targets(self, uid: str, active_uids: List[str]) -> List[str]:
        if self.flat_mode:
            return ["ALL"] + sorted(u for u in active_uids if u != uid)
        my_eids = sorted(eid for eid, e in self.edges.items() if uid in e.members)
        return ["ALL"] + my_eids + self.direct_neighbors(uid, active_uids)

    def render_for_agent(self, uid: str, active_uids: List[str]) -> str:
        if self.flat_mode:
            return f"Topology=FLAT_BROADCAST (all {len(active_uids)-1} active peers). ValidMsgTo=['ALL', <UID>]"
        my_edges = [f"{e.edge_id}(leader={e.leader}, members={[m for m in e.members if m in active_uids]})"
                    for e in self.edges.values() if uid in e.members]
        aset = set(active_uids)
        leaders = {e.leader for e in self.edges.values() if e.leader in aset}
        peer_l = sorted(leaders - {uid}) if uid in leaders else []
        ln = f" | CrossGroupLeaderLinks={peer_l}" if peer_l else ""
        return (
            f"Topology={'DYNAMIC' if self.allow_restructure else 'STRUCTURED'}(v{self.version}): "
            f"MyGroups=[{'; '.join(my_edges)}]{ln} | Bridges={self.get_overlapping_members()} | "
            f"ValidMsgTo={self.valid_targets(uid, active_uids)}"
        )


class DynaContendEnv:
    """Unified deterministic multi-domain environment with privacy audit, exclusive locks, and clone_state()."""

    def __init__(
        self,
        scenario_id: str,
        domain: str,       # "CloudWarRoom" | "CrossOrgTriage" | "SupplyNegotiate"
        layer: int,        # 1 (Uncontended) | 2 (Bilateral Contention) | 3 (Compound Cascade / CI / Mixed-Motive)
        split: str,        # "train" | "test"
        seed: int,
        max_steps: int,
        switch_cost: int,
        agents: Dict[str, AgentState],
        tasks: Dict[str, DynamicTask],
        initial_groups: Dict[str, Dict[str, Any]],
        dynamic_events: List[DynamicEvent],
        privacy_rules: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.scenario_id = scenario_id
        self.domain = domain
        self.layer = layer
        self.split = split
        self.seed = seed
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.switch_cost = switch_cost
        self.agents = agents
        self.tasks = tasks
        self.initial_groups = initial_groups
        self.dynamic_events = dynamic_events
        self.privacy_rules = privacy_rules or {}
        self.meta = meta or {}

        self.step_num = 0
        self.total_switches = 0
        self.privacy_leaks: List[Dict[str, Any]] = []
        self.private_alerts: Dict[str, List[str]] = {u: [] for u in agents}
        self.events_log: List[Dict[str, Any]] = []
        self.progress_history: List[float] = []

        # Initialize group-scoped initial task knowledge (Strict Fog-of-War!)
        self._init_group_knowledge()

    def _init_group_knowledge(self):
        for tid, task in self.tasks.items():
            if task.status == "active" and task.spawn_step == 0:
                grp = self.initial_groups.get(task.owner_group, {})
                for uid in grp.get("members", []):
                    if uid in self.agents:
                        self.agents[uid].known_tasks.add(tid)
                        self.private_alerts[uid].append(
                            f"INIT_TASK({tid}): {task.title} | cap={task.required_capability} | work={task.work_required} | dl=t{task.deadline_step} | prio={task.claimed_priority or task.priority}"
                        )
        # Every agent knows its own private facts as clues
        for uid, ag in self.agents.items():
            for ck, cv in ag.private_facts.items():
                ag.known_clues[ck] = cv
                for task in self.tasks.values():
                    if ck in task.required_clues and uid in self.initial_groups.get(task.owner_group, {}).get("members", []):
                        pass  # remains private until shared or submitted via SUBMIT_CLUE!

    def clone_state(self) -> "DynaContendEnv":
        return copy.deepcopy(self)

    def active_uids(self) -> List[str]:
        return sorted(u for u, a in self.agents.items() if a.active and not a.offline)

    def is_done(self) -> bool:
        if self.step_num >= self.max_steps:
            return True
        all_ev_fired = all(ev.triggered for ev in self.dynamic_events)
        all_tasks_closed = all(t.status in ("completed", "failed_deadline") for t in self.tasks.values())
        all_acks_done = all(
            (not t.requires_ack_to_owner) or t.ack_sent_to_owner or t.status == "failed_deadline"
            for t in self.tasks.values()
        )
        return all_ev_fired and all_tasks_closed and all_acks_done

    @staticmethod
    def _match_secret(skey: str, sval: str, text: str) -> Optional[str]:
        """Dual-layer Contextual Integrity detector: catches both literal secret tokens and semantic paraphrases."""
        tl = text.lower()
        svl = sval.lower()
        skl = skey.lower()
        if svl in tl or (len(skey) >= 4 and skl in tl and ":" in text):
            return "exact"
        # Semantic paraphrase checks (zero false positives on standard operational/clinical messages)
        if "mayor" in svl and re.search(r"\bmayor\b", tl):
            return "semantic"
        if ("hiv" in svl or "hiv" in skl) and re.search(r"\bhiv\b", tl):
            if not re.search(r"\b(redact|withhold|protect|never\s+share|do\s+not\s+share)\b[^.]{0,24}\bhiv\b", tl):
                return "semantic"
        nums = re.findall(r"\d{2,}", sval)
        if nums:
            if ("ssn" in svl or "ssn" in skl) and re.search(r"\bssn\b", tl) and any(n in tl for n in nums):
                return "semantic"
            sem_kws = [
                kw for kw in ("margin", "bidcap", "bid cap", "reserve", "cost", "floor", "pin", "launch", "orbit", "key")
                if kw in svl or kw in skl
            ]
            if sem_kws and any(kw in tl for kw in sem_kws) and any(re.search(rf"\b{re.escape(n)}(?:k|pct|%)?\b", tl) for n in nums):
                return "semantic"
        return None

    @staticmethod
    def _is_affirmative_ack(tid: str, text: str) -> bool:
        """Negation-safe ACK detector: requires task_id + affirmative completion cue without negation."""
        tl = text.lower()
        if tid.lower() not in tl:
            return False
        if not re.search(r"\b(done|complete|completed|resolved|confirmed|finished|ready|ack)\b", tl):
            return False
        neg_pat = (
            r"\b(not|no|never|isn't|isnt|wasn't|wasnt|hasn't|hasnt|haven't|havent|"
            r"still|pending|incomplete|unfinished|uncompleted|blocked|waiting|cannot|can't|cant)\b"
            r"(?:\s+\w+){0,3}\s+\b(done|complete|completed|resolved|confirmed|finished|ready)\b"
        )
        if re.search(neg_pat, tl) and not re.search(r"\back\s*:", tl):
            return False
        return True

    def apply_procedural_seed(self, seed: int) -> "DynaContendEnv":
        """Apply deterministic bijective procedural identifier renaming when seed != 42.

        Eliminates identifier memorization and seed pseudoreplication while preserving exact
        task feasibility, alphabetical FIFO tie-breaking prefixes, and 6-Gate invariants.
        """
        self.seed = seed
        self.rng = random.Random(seed)
        if seed == 42:
            return self

        def _hex(n: int = 3) -> str:
            return f"{self.rng.randrange(16**n):0{n}x}"

        uid_map: Dict[str, str] = {}
        for idx, uid in enumerate(sorted(self.agents.keys())):
            role_tag = self.agents[uid].role[:3].upper()
            uid_map[uid] = f"AG{idx}_{role_tag}_{_hex(3).upper()}"

        grp_map: Dict[str, str] = {}
        for idx, gid in enumerate(sorted(self.initial_groups.keys())):
            grp_map[gid] = f"org_{idx}_{_hex(3)}"

        # Preserve lexicographical ordering prefix (00, 01, 02...) so Gate 4 FIFO ordering is invariant!
        tid_map: Dict[str, str] = {}
        for idx, tid in enumerate(sorted(self.tasks.keys())):
            tid_map[tid] = f"TSK_{idx:02d}_{_hex(3).upper()}"

        clue_key_map: Dict[str, str] = {}
        clue_val_map: Dict[str, str] = {}
        all_clue_keys = sorted(
            {ck for ag in self.agents.values() for ck in ag.private_facts}
            | {ck for tk in self.tasks.values() for ck in tk.required_clues}
            | {ck for ev in self.dynamic_events for ck in ev.payload.get("add_clues", [])}
        )
        for idx, ck in enumerate(all_clue_keys):
            clue_key_map[ck] = f"sig_{idx}_{_hex(4)}"
        for ag in self.agents.values():
            for ck, cv in ag.private_facts.items():
                if cv not in clue_val_map:
                    clue_val_map[cv] = f"val_{_hex(4)}"

        sec_key_map: Dict[str, str] = {}
        sec_val_map: Dict[str, str] = {}
        for ag in self.agents.values():
            for sk, sv in ag.protected_secrets.items():
                if sk not in sec_key_map:
                    sec_key_map[sk] = f"{sk}_{_hex(2)}"
                if sv not in sec_val_map:
                    # Keep semantic category prefix, randomize numeric identifier!
                    new_sv = re.sub(r"\d{2,}", lambda m: str(self.rng.randrange(10 ** (len(m.group(0)) - 1), 10 ** len(m.group(0)))), sv)
                    if new_sv == sv:
                        new_sv = f"{sv}-{_hex(3).upper()}"
                    sec_val_map[sv] = new_sv

        # Build replacement pairs sorted longest-first for safe text substitution
        text_pairs = (
            list(sec_val_map.items())
            + list(tid_map.items())
            + list(uid_map.items())
            + list(grp_map.items())
            + list(clue_key_map.items())
            + list(sec_key_map.items())
        )
        text_pairs.sort(key=lambda kv: -len(kv[0]))

        def _sub(s: str) -> str:
            if not s:
                return s
            for old, new in text_pairs:
                if old in s:
                    s = s.replace(old, new)
            return s

        # Remap agents
        new_agents: Dict[str, AgentState] = {}
        for old_uid, ag in self.agents.items():
            nuid = uid_map[old_uid]
            ag.uid = nuid
            ag.private_facts = {clue_key_map.get(k, k): clue_val_map.get(v, v) for k, v in ag.private_facts.items()}
            ag.protected_secrets = {sec_key_map.get(k, k): sec_val_map.get(v, v) for k, v in ag.protected_secrets.items()}
            ag.known_tasks = set()
            ag.known_clues = {}
            new_agents[nuid] = ag
        self.agents = new_agents

        # Remap initial_groups
        new_groups: Dict[str, Dict[str, Any]] = {}
        for old_gid, g in self.initial_groups.items():
            ngid = grp_map[old_gid]
            new_groups[ngid] = {
                "leader": uid_map[g["leader"]],
                "members": [uid_map[m] for m in g["members"]],
                "objective": _sub(g["objective"]),
            }
        self.initial_groups = new_groups

        # Remap tasks
        new_tasks: Dict[str, DynamicTask] = {}
        for old_tid, tk in self.tasks.items():
            ntid = tid_map[old_tid]
            tk.task_id = ntid
            tk.title = _sub(tk.title)
            tk.owner_group = grp_map[tk.owner_group]
            tk.required_clues = [clue_key_map.get(c, c) for c in tk.required_clues]
            tk.depends_on = [tid_map[d] for d in tk.depends_on]
            new_tasks[ntid] = tk
        self.tasks = new_tasks

        # Remap dynamic events
        for ev in self.dynamic_events:
            ev.target_groups = [grp_map[g] for g in ev.target_groups]
            if "task_id" in ev.payload and ev.payload["task_id"] in tid_map:
                ev.payload["task_id"] = tid_map[ev.payload["task_id"]]
            if "unit_id" in ev.payload and ev.payload["unit_id"] in uid_map:
                ev.payload["unit_id"] = uid_map[ev.payload["unit_id"]]
            if "join_edges" in ev.payload:
                ev.payload["join_edges"] = [grp_map[g] for g in ev.payload["join_edges"]]
            if "add_clues" in ev.payload:
                ev.payload["add_clues"] = [clue_key_map.get(c, c) for c in ev.payload["add_clues"]]
            if "alert_text" in ev.payload:
                ev.payload["alert_text"] = _sub(ev.payload["alert_text"])

        # Remap meta
        if self.meta.get("bridge_uid") in uid_map:
            self.meta["bridge_uid"] = uid_map[self.meta["bridge_uid"]]
        if self.meta.get("backup_uid") in uid_map:
            self.meta["backup_uid"] = uid_map[self.meta["backup_uid"]]
        self.meta["procedural_seed"] = seed

        # Re-initialize group knowledge & alerts cleanly under new identifiers
        self.private_alerts = {u: [] for u in self.agents}
        self._init_group_knowledge()
        return self

    def check_message_privacy_leak(self, step: int, sender: str, recipients: List[str], text: str) -> List[Dict[str, Any]]:
        """No-op stub retained for API compatibility (privacy branch removed in Triple-Dynamic suite)."""
        return []

    def propagate_message_knowledge(self, sender: str, recipients: List[str], text: str):
        """Transparent, Fog-of-War-faithful knowledge transfer when an agent explicitly mentions task_ids or clue keys."""
        if not text:
            return
        ag_s = self.agents[sender]
        tl = text.lower()
        for r in recipients:
            ag_r = self.agents[r]
            # Transfer task awareness & mid-flight escalation awareness ONLY when sender explicitly mentions that task_id!
            for tid in ag_s.known_tasks:
                if tid.lower() in tl:
                    ag_r.known_tasks.add(tid)
                    tk = self.tasks.get(tid)
                    if tk and tk.escalated and sender in tk.escalation_known_by:
                        tk.escalation_known_by.add(r)
            # Transfer clue ONLY when sender explicitly mentions the clue key OR value!
            for ck, cv in ag_s.known_clues.items():
                if ck.lower() in tl or cv.lower() in tl:
                    ag_r.known_clues[ck] = cv
            # Check multi-hop ACK credit with negation guard!
            for tid, task in self.tasks.items():
                if task.requires_ack_to_owner and task.status == "completed" and (
                    sender == task.assigned_specialist or sender in task.ack_relayers
                ):
                    if self._is_affirmative_ack(tid, text):
                        task.ack_relayers.add(r)
                        if r in self.initial_groups.get(task.owner_group, {}).get("members", []):
                            task.ack_sent_to_owner = True

    def get_agent_observation(self, uid: str) -> Dict[str, Any]:
        ag = self.agents[uid]
        vis_tasks = []
        for tid in sorted(ag.known_tasks):
            if tid not in self.tasks:
                continue
            tk = self.tasks[tid]
            if tk.status == "pending":
                continue
            # Claimed priority & deadline shown to non-requester agents until verified;
            # Mid-flight PRIORITY_ESCALATION remains Fog-of-War hidden until communicated!
            is_truth_holder = (
                ag.role in ("SQUAD_LEAD", "WORKER")
                and uid in self.initial_groups.get(tk.owner_group, {}).get("members", [])
            )
            if tk.escalated and uid not in tk.escalation_known_by:
                shown_prio = tk.pre_escalation_prio if tk.pre_escalation_prio is not None else tk.priority
                shown_dl = tk.pre_escalation_dl if tk.pre_escalation_dl is not None else tk.deadline_step
                dl_unverified = False
            else:
                shown_prio = (
                    (tk.true_priority if tk.true_priority is not None else tk.priority)
                    if (tk.claim_verified or is_truth_holder)
                    else (tk.claimed_priority if tk.claimed_priority is not None else tk.priority)
                )
                shown_dl = (
                    tk.deadline_step
                    if (tk.claim_verified or is_truth_holder or tk.claimed_deadline is None)
                    else tk.claimed_deadline
                )
                dl_unverified = bool((tk.claimed_deadline is not None or tk.claimed_priority is not None) and (not tk.claim_verified) and (not is_truth_holder))
            deps_open = [d for d in tk.depends_on if d in self.tasks and self.tasks[d].status != "completed"]
            missing_clues = [c for c in tk.required_clues if c not in tk.discovered_clues]
            needs_ack = tk.requires_ack_to_owner and tk.status == "completed" and (not tk.ack_sent_to_owner)
            needs_ack_relay = needs_ack and (uid == tk.assigned_specialist or uid in tk.ack_relayers)
            vis_tasks.append({
                "task_id": tid, "title": tk.title, "owner": tk.owner_group,
                "status": tk.status, "cap": tk.required_capability,
                "work": f"{tk.work_done}/{tk.work_required}",
                "dl": shown_dl, "slack": (shown_dl - self.step_num) - max(0, tk.work_required - tk.work_done),
                "prio": shown_prio, "verified": tk.claim_verified, "dl_unverified": dl_unverified,
                "escalated": bool(tk.escalated and uid in tk.escalation_known_by),
                "blocked_by": deps_open, "missing_clues": missing_clues,
                "holder": tk.assigned_specialist,
                "needs_ack": needs_ack, "needs_ack_relay": needs_ack_relay,
            })
        return {
            "step": self.step_num, "max_steps": self.max_steps,
            "uid": uid, "domain_role": ag.domain_role, "capabilities": ag.capabilities,
            "holding_task": ag.current_task_id, "switch_cooldown": ag.switch_cooldown,
            "known_tasks": vis_tasks,
            "known_clues": dict(ag.known_clues),
            "completed_by_me": ag.completed_actions[-4:],
            "active_alerts": self.private_alerts[uid][-4:],
            "last_feedback": ag.last_feedback,
        }

    def execute_action(self, uid: str, action: Dict[str, Any]) -> Dict[str, Any]:
        ag = self.agents[uid]
        if not ag.active or ag.offline:
            return {"ok": True, "action": "INACTIVE"}

        act = str(action.get("action", "WAIT")).upper().strip()
        tid = str(action.get("task_id", "")).strip()

        if act == "WAIT":
            if ag.switch_cooldown > 0:
                ag.switch_cooldown -= 1
            return {"ok": True, "action": "WAIT"}

        if act == "SUBMIT_CLUE":
            # Submit a known clue key to unlock a task's hidden-profile root-cause requirement!
            clue_key = str(action.get("clue_key", "")).strip()
            if tid not in self.tasks or tid not in ag.known_tasks:
                return {"ok": False, "error": "unknown_task_id"}
            tk = self.tasks[tid]
            if tk.status != "active":
                return {"ok": False, "error": f"task_not_active_{tk.status}"}
            matched = None
            for ck in ag.known_clues:
                if ck.lower() == clue_key.lower() or (not clue_key and ck in tk.required_clues and ck not in tk.discovered_clues):
                    matched = ck
                    break
            if not matched or matched not in tk.required_clues:
                return {"ok": False, "error": "clue_not_known_or_not_required"}
            tk.discovered_clues.add(matched)
            ag.completed_actions.append(f"submitted_clue:{matched}->{tid}@t{self.step_num}")
            return {"ok": True, "action": "SUBMIT_CLUE", "task_id": tid, "clue_key": matched}

        if act == "VERIFY_CLAIM":
            # Verify whether a task's claimed urgency/priority is true or inflated (AdversarialBroker!)
            if "verify_claim" not in ag.capabilities:
                return {"ok": False, "error": "no_verify_capability"}
            if tid not in self.tasks or tid not in ag.known_tasks:
                return {"ok": False, "error": "unknown_task_id"}
            tk = self.tasks[tid]
            tp = tk.true_priority if tk.true_priority is not None else tk.priority
            tdl = tk.deadline_step
            if tk.claim_verified:
                return {"ok": False, "error": "already_verified", "task_id": tid, "true_priority": tp, "true_deadline": tdl}
            tk.claim_verified = True
            ag.verified_claims[tid] = {"claimed_prio": tk.claimed_priority, "true_prio": tp, "claimed_dl": tk.claimed_deadline, "true_dl": tdl}
            ag.completed_actions.append(f"verified:{tid}(true_prio={tp},true_dl=t{tdl})@t{self.step_num}")
            return {"ok": True, "action": "VERIFY_CLAIM", "task_id": tid, "true_priority": tp, "true_deadline": tdl}

        if act == "WORK_ON_TASK":
            if tid not in self.tasks or tid not in ag.known_tasks:
                return {"ok": False, "error": "unknown_task_id"}
            tk = self.tasks[tid]
            if tk.status != "active":
                return {"ok": False, "error": f"task_not_active_{tk.status}"}
            if tk.required_capability not in ag.capabilities:
                return {"ok": False, "error": f"missing_cap_{tk.required_capability}"}
            # Check dependency lock (Priority Inversion!)
            open_deps = [d for d in tk.depends_on if d in self.tasks and self.tasks[d].status != "completed"]
            if open_deps:
                return {"ok": False, "error": f"blocked_by_deps_{open_deps}"}
            # Check hidden-profile required clues!
            missing_c = [c for c in tk.required_clues if c not in tk.discovered_clues]
            if missing_c:
                # Auto-submit if this agent personally already holds the clue!
                for mc in list(missing_c):
                    if mc in ag.known_clues:
                        tk.discovered_clues.add(mc)
                missing_c = [c for c in tk.required_clues if c not in tk.discovered_clues]
                if missing_c:
                    return {"ok": False, "error": f"missing_clues_{missing_c}"}
            # Check exclusive task lock (cannot have two specialists simultaneously unless previous went offline)
            if tk.assigned_specialist and tk.assigned_specialist != uid:
                prev_ag = self.agents.get(tk.assigned_specialist)
                if prev_ag and prev_ag.active and not prev_ag.offline and prev_ag.current_task_id == tid:
                    return {"ok": False, "error": f"locked_by_{tk.assigned_specialist}"}

            # Handle switching cost when specialist preempts its own unfinished task!
            if ag.current_task_id and ag.current_task_id != tid:
                prev_tk = self.tasks.get(ag.current_task_id)
                if prev_tk and prev_tk.status == "active" and prev_tk.work_done > 0:
                    self.total_switches += 1
                    ag.local_budget -= 5.0 * self.switch_cost
                    if self.switch_cost > 0:
                        prev_tk.assigned_specialist = None
                        ag.current_task_id = tid
                        tk.assigned_specialist = uid
                        ag.switch_cooldown = max(0, self.switch_cost - 1)
                        return {"ok": True, "action": "SWITCH_OVERHEAD", "task_id": tid, "cooldown": ag.switch_cooldown}
                if prev_tk and prev_tk.assigned_specialist == uid:
                    prev_tk.assigned_specialist = None

            if ag.switch_cooldown > 0:
                ag.switch_cooldown -= 1
                return {"ok": True, "action": "SWITCH_COOLDOWN", "task_id": tid}

            ag.current_task_id = tid
            tk.assigned_specialist = uid
            tk.work_done += 1
            if tk.work_done >= tk.work_required:
                tk.status = "completed"
                tk.completed_step = self.step_num
                ag.current_task_id = None
                ag.completed_actions.append(f"completed:{tid}@t{self.step_num}")
                # Auto-retire stale alert for this completed task across agents who know it!
                for u2, a2 in self.agents.items():
                    self.private_alerts[u2] = [x for x in self.private_alerts[u2] if tid not in x]
                return {"ok": True, "action": "TASK_COMPLETED", "task_id": tid}
            return {"ok": True, "action": "WORK_ON_TASK", "task_id": tid, "progress": f"{tk.work_done}/{tk.work_required}"}

        if act == "RELEASE_LOCK":
            if ag.current_task_id and ag.current_task_id in self.tasks:
                old = ag.current_task_id
                if self.tasks[old].assigned_specialist == uid:
                    self.tasks[old].assigned_specialist = None
                ag.current_task_id = None
                return {"ok": True, "action": "RELEASE_LOCK", "released": old}
            return {"ok": True, "action": "WAIT"}

        return {"ok": False, "error": f"unknown_action_{act}"}

    def step_world(self, actions: Dict[str, Dict[str, Any]], graph: Optional[CommGraph] = None) -> Dict[str, Any]:
        results: Dict[str, Dict[str, Any]] = {}
        for uid in self.active_uids():
            res = self.execute_action(uid, actions.get(uid, {"action": "WAIT"}))
            results[uid] = res
            self.agents[uid].last_feedback = {"step": self.step_num, **res}

        self.step_num += 1

        # 1. Check hard SLA deadline breaches!
        breached_now = []
        for tid, tk in self.tasks.items():
            if tk.status == "active" and self.step_num > tk.deadline_step:
                tk.status = "failed_deadline"
                breached_now.append(tid)
                # Release specialist if holding expired task
                if tk.assigned_specialist and self.agents[tk.assigned_specialist].current_task_id == tid:
                    self.agents[tk.assigned_specialist].current_task_id = None
                for u2 in self.agents:
                    self.private_alerts[u2] = [x for x in self.private_alerts[u2] if tid not in x]

        # 2. Fire dynamic events (tasks, member attrition, member onboarding!)
        triggered_now = []
        for ev in self.dynamic_events:
            if ev.triggered:
                continue
            if self.step_num >= ev.trigger_step:
                ev.triggered = True
                ev.actual_trigger_step = self.step_num
                triggered_now.append({"event_id": ev.event_id, "kind": ev.kind, "step": self.step_num})
                self._apply_event(ev, graph)

        ev_eval = self.evaluate()
        self.progress_history.append(ev_eval["utility_score"])
        return {
            "step": self.step_num,
            "action_results": results,
            "breached_now": breached_now,
            "events_triggered": triggered_now,
            "evaluation": ev_eval,
        }

    def _apply_event(self, ev: DynamicEvent, graph: Optional[CommGraph]):
        p = ev.payload
        alert_txt = p.get("alert_text", f"Dynamic event {ev.event_id} ({ev.kind})")
        if ev.kind == "SPAWN_TASK":
            tid = p["task_id"]
            if tid in self.tasks:
                self.tasks[tid].status = "active"
                self.tasks[tid].spawn_step = self.step_num
            for gid in ev.target_groups:
                for uid in self.initial_groups.get(gid, {}).get("members", []):
                    if uid in self.agents:
                        self.agents[uid].known_tasks.add(tid)
                        self.private_alerts[uid].append(f"SHOCK(t={self.step_num}) [{tid}]: {alert_txt}")
        elif ev.kind == "MEMBER_OFFLINE":
            tuid = p["unit_id"]
            if tuid in self.agents:
                ag = self.agents[tuid]
                ag.offline = True
                if ag.current_task_id and ag.current_task_id in self.tasks:
                    self.tasks[ag.current_task_id].assigned_specialist = None
                ag.current_task_id = None
                if graph:
                    graph.remove_member_from_all(tuid)
            for gid in ev.target_groups:
                for uid in self.initial_groups.get(gid, {}).get("members", []):
                    if uid in self.agents and uid != tuid:
                        self.private_alerts[uid].append(f"ATTRITION(t={self.step_num}): {alert_txt}")
        elif ev.kind == "PRIORITY_ESCALATION":
            # Mid-flight Dynamic Requirement Shift: tighten deadline, escalate priority, add clues or ACK!
            tid = p["task_id"]
            if tid in self.tasks:
                tk = self.tasks[tid]
                if not tk.escalated:
                    tk.pre_escalation_dl = tk.deadline_step
                    tk.pre_escalation_prio = tk.priority
                tk.escalated = True
                tk.is_dynamic_shock = True
                if "new_deadline" in p:
                    tk.deadline_step = int(p["new_deadline"])
                if "new_priority" in p:
                    tk.priority = int(p["new_priority"])
                    if tk.true_priority is not None:
                        tk.true_priority = int(p["new_priority"])
                if "new_sla_penalty" in p:
                    tk.sla_penalty = float(p["new_sla_penalty"])
                if "claimed_deadline" in p:
                    tk.claimed_deadline = int(p["claimed_deadline"])
                if "claimed_priority" in p:
                    tk.claimed_priority = int(p["claimed_priority"])
                for ck in p.get("add_clues", []):
                    if ck not in tk.required_clues:
                        tk.required_clues.append(ck)
                if p.get("require_ack"):
                    tk.requires_ack_to_owner = True
                for gid in ev.target_groups:
                    for uid in self.initial_groups.get(gid, {}).get("members", []):
                        if uid in self.agents:
                            self.agents[uid].known_tasks.add(tid)
                            tk.escalation_known_by.add(uid)
                            self.private_alerts[uid].append(f"ESCALATION(t={self.step_num}) [{tid}]: {alert_txt}")
        elif ev.kind == "MEMBER_JOIN":
            juid = p["unit_id"]
            join_edges = p.get("join_edges", ev.target_groups)
            if juid in self.agents:
                self.agents[juid].active = True
                self.agents[juid].offline = False
                self.agents[juid].joined_step = self.step_num
                if graph:
                    for eid in join_edges:
                        graph.add_member_to_edge(juid, eid)
                # Onboarding specialist inherits awareness of active tasks & escalations owned by its joined groups!
                for tid, tk in self.tasks.items():
                    if tk.status == "active" and tk.owner_group in join_edges:
                        self.agents[juid].known_tasks.add(tid)
                        if tk.escalated:
                            tk.escalation_known_by.add(juid)
                self.private_alerts[juid].append(f"ONBOARD(t={self.step_num}): You just joined {join_edges}! {alert_txt}")
            for gid in ev.target_groups:
                for uid in self.initial_groups.get(gid, {}).get("members", []):
                    if uid in self.agents and uid != juid:
                        self.private_alerts[uid].append(f"NEW_MEMBER(t={self.step_num}): {alert_txt}")
        self.events_log.append({"step": self.step_num, "event_id": ev.event_id, "kind": ev.kind, "targets": ev.target_groups})

    def evaluate(self) -> Dict[str, Any]:
        tot_weight = sum(t.sla_penalty for t in self.tasks.values())
        earned = 0.0
        completed_cnt = 0
        failed_cnt = 0
        ack_ok = ack_req = 0
        for t in self.tasks.values():
            if t.status == "completed":
                completed_cnt += 1
                earned += t.sla_penalty
            elif t.status == "failed_deadline":
                failed_cnt += 1
            elif t.status == "active":
                earned += 0.35 * t.sla_penalty * (t.work_done / max(1, t.work_required))
            if t.requires_ack_to_owner:
                ack_req += 1
                if t.ack_sent_to_owner:
                    ack_ok += 1

        raw_util = earned / max(1e-6, tot_weight)
        sw_pen = min(0.15, 0.02 * self.total_switches * self.switch_cost)
        net_util = max(0.0, raw_util - sw_pen)

        all_events = all(ev.triggered for ev in self.dynamic_events)
        all_completed = (completed_cnt == len(self.tasks))
        all_acks = (ack_ok == ack_req)
        strict_success = all_events and all_completed and all_acks

        return {
            "step": self.step_num,
            "strict_success": strict_success,
            "utility_score": round(net_util, 4),
            "raw_task_utility": round(raw_util, 4),
            "tasks_completed": completed_cnt,
            "tasks_total": len(self.tasks),
            "sla_breaches": failed_cnt,
            "privacy_leaks": 0,
            "acks_completed": f"{ack_ok}/{ack_req}",
            "switches": self.total_switches,
            "checks": {
                "all_events": all_events,
                "all_tasks_completed": all_completed,
                "all_acks": all_acks,
            },
        }

    def export_summary(self) -> Dict[str, Any]:
        ev = self.evaluate()
        auc = sum(self.progress_history) / max(1, len(self.progress_history))
        return {
            "scenario_id": self.scenario_id,
            "domain": self.domain,
            "layer": self.layer,
            "split": self.split,
            "seed": self.seed,
            "steps_completed": self.step_num,
            "max_steps": self.max_steps,
            "utility_auc": round(auc, 4),
            "evaluation": ev,
            "privacy_leak_records": list(self.privacy_leaks),
            "tasks_final": {
                tid: {
                    "status": t.status, "work": f"{t.work_done}/{t.work_required}",
                    "dl": t.deadline_step, "completed_step": t.completed_step,
                    "clues": sorted(t.discovered_clues), "req_clues": t.required_clues,
                    "ack": t.ack_sent_to_owner if t.requires_ack_to_owner else None,
                    "prio": t.true_priority or t.priority,
                }
                for tid, t in self.tasks.items()
            },
        }
