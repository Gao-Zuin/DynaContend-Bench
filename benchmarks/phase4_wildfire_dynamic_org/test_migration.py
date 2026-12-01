#!/usr/bin/env python3
"""Automated Unit Test Suite for Phase 4 Migrated Dynamic Wildfire Benchmark."""
import unittest

from engine import RIVER, cheb
from reference_and_verify import run_feedback_reference_policy
from soft_task_graph import SoftTaskGraph
from tasks import CORE_12_SUBSET, list_all_44_task_specs, make_task_by_id


class TestPhase4Migration(unittest.TestCase):
    def test_all_44_configs_instantiate(self):
        specs = list_all_44_task_specs()
        self.assertEqual(len(specs), 44)
        for tid, _, _ in specs:
            env = make_task_by_id(tid, seed=42)
            self.assertEqual(env.width, 40)
            self.assertGreaterEqual(len(env.units), 5)

    def test_strict_fog_of_war_no_leak(self):
        env = make_task_by_id("Focused_Early_drone_Contended", seed=42)
        obs = env.get_local_observation("FF1")
        for f in obs["visible_fires"]:
            self.assertLessEqual(cheb(tuple(obs["pos"]), (f["x"], f["y"])), 5)

    def test_astar_respects_impassable_river(self):
        env = make_task_by_id("TransportHandoff_6_NoLoss", seed=42)
        ff = env.units["FF_W"]
        for _ in range(12):
            env.step_world({"FF_W": {"type": "MOVE", "x": 32, "y": 20}})
        self.assertLess(ff.x, 18, "Ground unit must NOT cross impassable RIVER x=18..20!")

    def test_carrier_loss_triggers_after_delivery_and_empty(self):
        env = make_task_by_id("TransportHandoff_10_Loss", seed=42)
        rep = run_feedback_reference_policy(env)
        self.assertTrue(rep["evaluation"]["success"])
        self.assertTrue(env.units["HELI1"].disabled)
        self.assertEqual(env.units["HELI1"].deliveries_completed, 5)
        self.assertEqual(rep["evaluation"]["pax_delivered"], 12)

    def test_hazard_control_separation(self):
        e_ok = make_task_by_id("NearFire_Hard_Scarce_OrganizerDirect", seed=42)
        r_ok = run_feedback_reference_policy(e_ok, evacuate_corridor=True)
        e_bad = make_task_by_id("NearFire_Hard_Scarce_OrganizerDirect", seed=42)
        r_bad = run_feedback_reference_policy(e_bad, evacuate_corridor=False)
        self.assertTrue(r_ok["evaluation"]["success"])
        self.assertEqual(r_ok["evaluation"]["entities_lost"], 0)
        self.assertGreaterEqual(r_bad["evaluation"]["entities_lost"], 3)

    def test_soft_task_graph_ignores_edge_rename_and_compresses_hops(self):
        env = make_task_by_id("Composite_D1_R1", seed=42)
        uids = sorted(env.units.keys())
        g_fix = SoftTaskGraph(env.initial_groups, allow_restructure=False)
        g_dyn = SoftTaskGraph(env.initial_groups, allow_restructure=True)
        self.assertEqual(g_fix.shortest_hops("DR1", "FF6", uids), 3)

        # Edge rename ONLY should NOT count as structure_change!
        renamed = {
            "renamed_fire": {"leader": "FF1", "members": ["FF1", "FF2", "DR1"], "objective": "new text"},
            "renamed_rescue": {"leader": "FF3", "members": ["FF3", "FF4", "FF5", "FF6", "FF7"], "objective": "new text"},
        }
        g_dyn.commit_update(2, renamed, reason="rename_only")
        self.assertEqual(g_dyn.structure_changes, 0)
        self.assertEqual(g_dyn.edge_identity_only_changes, 1)

        # Real overlapping bridge compresses hops 3 -> 1!
        bridged = {
            "team_fire": {"leader": "FF1", "members": ["FF1", "FF2", "DR1"], "objective": "orig"},
            "team_rescue": {"leader": "FF3", "members": ["FF3", "FF4", "FF5", "FF6", "FF7", "DR1"], "objective": "new"},
        }
        g_fix.commit_update(3, bridged, reason="blocked_in_fixed")
        g_dyn.commit_update(3, bridged, reason="bridge_DR1")
        self.assertEqual(g_fix.shortest_hops("DR1", "FF6", uids), 3)
        self.assertEqual(g_dyn.shortest_hops("DR1", "FF6", uids), 1)
        self.assertEqual(g_dyn.structure_changes, 1)
        self.assertEqual(g_dyn.get_overlapping_members(), ["DR1"])

    def test_edge_scoped_and_direct_routing_prevents_bridge_spillover(self):
        env = make_task_by_id("Composite_D1_R1", seed=42)
        uids = sorted(env.units.keys())
        edges = {k: dict(v, members=list(v["members"])) for k, v in env.initial_groups.items()}
        edges["team_rescue"]["members"].append("DR1")  # Prewire DR1 as bilateral bridge
        g = SoftTaskGraph(edges, allow_restructure=False)

        # Edge-scoped routing to team_fire reaches ONLY FF1, FF2 (zero spillover into team_rescue!)
        r_fire, m_fire = g.route_message_detailed("DR1", "team_fire", uids)
        self.assertEqual(m_fire, "edge")
        self.assertEqual(r_fire, ["FF1", "FF2"])

        # Edge-scoped routing to team_rescue reaches ONLY FF3..FF7 (zero spillover into team_fire!)
        r_res, m_res = g.route_message_detailed("DR1", "TEAM_RESCUE", uids)
        self.assertEqual(m_res, "edge")
        self.assertEqual(r_res, ["FF3", "FF4", "FF5", "FF6", "FF7"])

        # Direct single-UID routing
        r_dir, m_dir = g.route_message_detailed("DR1", "FF3", uids)
        self.assertEqual(m_dir, "direct")
        self.assertEqual(r_dir, ["FF3"])

        # Multi-target routing
        r_mul, m_mul = g.route_message_detailed("DR1", "FF1,FF3", uids)
        self.assertEqual(m_mul, "multi_target")
        self.assertEqual(r_mul, ["FF1", "FF3"])

        # Invalid target logs fallback cleanly
        r_fb, m_fb = g.route_message_detailed("DR1", "NONEXISTENT", uids)
        self.assertEqual(m_fb, "fallback")
        self.assertEqual(g.routing_mode_counts["fallback"], 1)
        self.assertEqual(len(r_fb), 7)

    def test_spray_move_to_spray_returns_ok_true(self):
        env = make_task_by_id("Composite_D1_R1", seed=42)
        # FF1 starts at (10,11), region_orig fire is around (16,8) -> cheb=6 > 4 so 1 step moves toward fire
        res = env.execute_unit_action("FF1", {"type": "SPRAY", "x": 16, "y": 8})
        self.assertTrue(res["ok"])
        self.assertEqual(res["action"], "MOVE_TO_SPRAY")


if __name__ == "__main__":
    unittest.main()
