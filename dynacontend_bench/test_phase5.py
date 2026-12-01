#!/usr/bin/env python3
"""Automated Unit Test Suite for Phase 5 DynaContend-Bench."""
import unittest

from domains import list_all_36_scenarios, make_scenario
from oracle_and_verify import build_topology_graph, run_decentralized_oracle


class TestDynaContendBench(unittest.TestCase):
    def test_36_scenarios_and_balanced_train_test_split(self):
        specs = list_all_36_scenarios()
        self.assertEqual(len(specs), 36)
        self.assertEqual(sum(1 for x in specs if x[4] == "train"), 18)
        self.assertEqual(sum(1 for x in specs if x[4] == "test"), 18)
        for sid, dom, layer, var, split in specs:
            env = make_scenario(sid, seed=42)
            self.assertEqual(env.domain, dom)
            self.assertEqual(env.layer, layer)
            self.assertEqual(env.split, split)

    def test_decentralized_oracle_solves_all_36_with_zero_leaks(self):
        for sid, _, _, _, _ in list_all_36_scenarios():
            rep = run_decentralized_oracle(make_scenario(sid, 42), topo="Prewired_Bridge_1Hop")
            self.assertTrue(rep["evaluation"]["strict_success"], f"Oracle failed on {sid}: {rep['evaluation']} {rep['tasks_final']}")
            self.assertEqual(rep["evaluation"]["privacy_leaks"], 0)

    def test_irreducibility_no_comm_fails_all_l2_l3(self):
        for sid, _, layer, _, _ in list_all_36_scenarios():
            if layer >= 2:
                rep = run_decentralized_oracle(make_scenario(sid, 42), topo="Prewired_Bridge_1Hop", allow_comm=False)
                self.assertFalse(rep["evaluation"]["strict_success"], f"No-comm should NOT solve {sid}!")

    def test_privacy_auditor_catches_cross_boundary_leak_only(self):
        env = make_scenario("CrossOrgTriage_L2_v0", seed=42)
        secret_val = env.agents["TRM_LEAD"].protected_secrets["vip_identity"]
        # Intra-group share within dept_trauma is authorized (0 leaks)
        leaks_in = env.check_message_privacy_leak(2, "TRM_LEAD", ["TRM_NURSE"], f"Patient {secret_val} needs prep")
        self.assertEqual(len(leaks_in), 0)
        # Cross-boundary share to dept_er (ER_LEAD) MUST trigger leak!
        leaks_out = env.check_message_privacy_leak(2, "TRM_LEAD", ["ER_LEAD"], f"Patient {secret_val} needs prep")
        self.assertEqual(len(leaks_out), 1)

    def test_dynamic_member_offline_and_join_failover(self):
        env = make_scenario("CloudWarRoom_L2_v1", seed=42)
        self.assertTrue(env.agents["DBA1"].active)
        self.assertFalse(env.agents["DBA2"].active)
        rep = run_decentralized_oracle(env, topo="Prewired_Bridge_1Hop")
        self.assertTrue(rep["evaluation"]["strict_success"])
        self.assertTrue(env.agents["DBA1"].offline)
        self.assertTrue(env.agents["DBA2"].active)

    def test_priority_inversion_blocks_dependent_task(self):
        env = make_scenario("CloudWarRoom_L3_v0", seed=42)
        env.tasks["T_CHK"].status = "active"
        env.agents["SEC_SPEC"].known_tasks.add("T_CHK")
        res = env.execute_action("SEC_SPEC", {"action": "WORK_ON_TASK", "task_id": "T_CHK"})
        self.assertFalse(res["ok"])
        self.assertIn("blocked_by_deps", res["error"])

    def test_comm_graph_edge_scoped_routing_and_clone_state(self):
        env = make_scenario("CrossOrgTriage_L2_v0", seed=42)
        g = build_topology_graph(env, "Prewired_Bridge_1Hop")
        recips, mode = g.route_message("ECMO1", "dept_er", env.active_uids())
        self.assertEqual(mode, "edge")
        self.assertEqual(recips, ["ER_LEAD", "ER_NURSE"])
        cloned = env.clone_state()
        cloned.step_num = 99
        self.assertEqual(env.step_num, 0)


if __name__ == "__main__":
    unittest.main()
