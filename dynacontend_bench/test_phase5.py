#!/usr/bin/env python3
"""Unit tests for DynaContend-Bench (Pure Triple-Dynamic Suite):
  - DynamicTask (`SPAWN_TASK` + Priority Inversion)
  - DynamicReq (`PRIORITY_ESCALATION` with Fog-of-War propagation + `VERIFY_CLAIM`)
  - DynamicAgent (`MEMBER_OFFLINE` + `MEMBER_JOIN` + Compound Triple-Dynamic L3)
  - Naive Non-Preemptive FIFO = 0%, No-Comm = 0%, No-Verify = 0%, Multi-Hop ACK & Negation Guard, Procedural Renaming.
"""
import unittest

from domains import list_all_36_scenarios, make_scenario
from eval_harness import _allowed_actions_for_agent
from oracle_and_verify import build_topology_graph, run_decentralized_oracle


class TestTripleDynamicSuite(unittest.TestCase):
    def test_36_scenarios_strict_train_test_split(self):
        specs = list_all_36_scenarios()
        self.assertEqual(len(specs), 36)
        train = [s for s in specs if s[4] == "train"]
        test = [s for s in specs if s[4] == "test"]
        self.assertEqual(len(train), 18)
        self.assertEqual(len(test), 18)
        self.assertEqual({s[1] for s in specs}, {"DynamicTask", "DynamicReq", "DynamicAgent"})

    def test_bridge_and_siloed_reference_both_100pct(self):
        for sid in [
            "DynamicTask_L2_v2", "DynamicTask_L3_v2",
            "DynamicReq_L2_v2", "DynamicReq_L2_v3", "DynamicReq_L3_v2",
            "DynamicAgent_L2_v2", "DynamicAgent_L2_v3", "DynamicAgent_L3_v2",
        ]:
            r_br = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop")
            r_si = run_decentralized_oracle(make_scenario(sid, 42), "Siloed_3Hop")
            self.assertTrue(r_br["evaluation"]["strict_success"], f"Bridge failed on {sid}: {r_br['evaluation']}")
            self.assertTrue(r_si["evaluation"]["strict_success"], f"Siloed failed on {sid}: {r_si['evaluation']}")

    def test_priority_escalation_fog_of_war_mechanics(self):
        env = make_scenario("DynamicReq_L2_v2", 42)
        g = build_topology_graph(env, "Siloed_3Hop")
        # Step to t=2 so PRIORITY_ESCALATION fires privately in team_web!
        env.step_world({}, g)
        env.step_world({}, g)
        tk = env.tasks["REQ_Z_WEB"]
        self.assertTrue(tk.escalated)
        self.assertEqual(tk.deadline_step, 7)
        self.assertEqual(tk.pre_escalation_dl, 15)
        self.assertTrue(tk.requires_ack_to_owner)
        # Simulate SPEC1 already knowing REQ_Z_WEB from t=0: MUST still see stale dl=15 until notified!
        env.agents["SPEC1"].known_tasks.add("REQ_Z_WEB")
        obs_before = env.get_agent_observation("SPEC1")
        t_before = [t for t in obs_before["known_tasks"] if t["task_id"] == "REQ_Z_WEB"][0]
        self.assertEqual(t_before["dl"], 15)
        self.assertFalse(t_before["escalated"])
        # Once WEB_LEAD relays REQ_Z_WEB -> API_LEAD -> SPEC1, SPEC1 learns the tightened dl=7!
        env.propagate_message_knowledge("WEB_LEAD", ["API_LEAD"], "Escalation on REQ_Z_WEB dl=t7!")
        env.propagate_message_knowledge("API_LEAD", ["SPEC1"], "Relay REQ_Z_WEB dl=t7!")
        obs_after = env.get_agent_observation("SPEC1")
        t_after = [t for t in obs_after["known_tasks"] if t["task_id"] == "REQ_Z_WEB"][0]
        self.assertEqual(t_after["dl"], 7)
        self.assertTrue(t_after["escalated"])

    def test_irreducibility_no_comm_fails_l2_l3(self):
        for sid in ["DynamicTask_L2_v2", "DynamicReq_L2_v2", "DynamicReq_L3_v2", "DynamicAgent_L3_v2"]:
            r = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_comm=False)
            self.assertFalse(r["evaluation"]["strict_success"])

    def test_naive_fifo_fails_all_three_axes(self):
        for sid in ["DynamicTask_L2_v2", "DynamicReq_L2_v2", "DynamicReq_L2_v3", "DynamicAgent_L2_v2", "DynamicAgent_L3_v2"]:
            r = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", use_edf_preempt=False)
            self.assertFalse(r["evaluation"]["strict_success"], f"FIFO should fail on {sid}")

    def test_verify_claim_unbypassable_on_dynamic_req(self):
        for sid in ["DynamicReq_L2_v1", "DynamicReq_L2_v3", "DynamicReq_L3_v2"]:
            r_nv = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_verify=False)
            self.assertFalse(r_nv["evaluation"]["strict_success"], f"EDF without VERIFY_CLAIM bypassed {sid}!")
            r_ok = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_verify=True)
            self.assertTrue(r_ok["evaluation"]["strict_success"])

    def test_already_verified_feedback(self):
        env = make_scenario("DynamicReq_L2_v1", 42)
        r1 = env.execute_action("SPEC1", {"action": "VERIFY_CLAIM", "task_id": "REQ_A_API"})
        self.assertTrue(r1["ok"])
        r2 = env.execute_action("SPEC1", {"action": "VERIFY_CLAIM", "task_id": "REQ_A_API"})
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"], "already_verified")

    def test_multi_hop_ack_relay_and_negation_guard(self):
        env = make_scenario("DynamicTask_L2_v2", 42)
        tk = env.tasks["T_Z_AUTH_P0"]
        tk.status = "completed"
        tk.assigned_specialist = "DBA1"
        env.propagate_message_knowledge("DBA1", ["AUTH_LEAD"], "T_Z_AUTH_P0 is NOT ready yet, still waiting.")
        self.assertFalse(tk.ack_sent_to_owner)
        env.propagate_message_knowledge("DBA1", ["PAY_LEAD"], "ACK: T_Z_AUTH_P0 completed")
        self.assertFalse(tk.ack_sent_to_owner)
        self.assertIn("PAY_LEAD", tk.ack_relayers)
        env.propagate_message_knowledge("PAY_LEAD", ["AUTH_LEAD"], "ACK: T_Z_AUTH_P0 completed")
        self.assertTrue(tk.ack_sent_to_owner)

    def test_zero_t123_prompt_filter_and_no_privacy_field(self):
        env = make_scenario("DynamicTask_L2_v2", 42)
        obs = env.get_agent_observation("AUTH_LEAD")
        self.assertNotIn("my_protected_secrets_DO_NOT_SHARE", obs)
        allowed = _allowed_actions_for_agent(env.agents["AUTH_LEAD"], obs)
        self.assertIn("NEVER call SUBMIT_CLUE", allowed)

    def test_procedural_seed_renaming_zero_overlap_and_gates(self):
        for sid in ["DynamicTask_L2_v2", "DynamicReq_L2_v2", "DynamicReq_L3_v2", "DynamicAgent_L3_v2"]:
            e42 = make_scenario(sid, 42)
            e137 = make_scenario(sid, 137)
            self.assertEqual(set(e42.agents.keys()) & set(e137.agents.keys()), set())
            self.assertEqual(set(e42.tasks.keys()) & set(e137.tasks.keys()), set())
            self.assertEqual(set(e42.initial_groups.keys()) & set(e137.initial_groups.keys()), set())
            r_br = run_decentralized_oracle(make_scenario(sid, 137), "Prewired_Bridge_1Hop")
            r_si = run_decentralized_oracle(make_scenario(sid, 137), "Siloed_3Hop")
            r_fi = run_decentralized_oracle(make_scenario(sid, 137), "Prewired_Bridge_1Hop", use_edf_preempt=False)
            self.assertTrue(r_br["evaluation"]["strict_success"])
            self.assertTrue(r_si["evaluation"]["strict_success"])
            self.assertFalse(r_fi["evaluation"]["strict_success"])

    def test_zero_tactical_spoilers_in_alerts(self):
        banned = ["first, then", "immediately, then", "tell broker1 to verify_claim", "call verify_claim", "via dba1 immediately"]
        for sid, _, _, _, _ in list_all_36_scenarios():
            env = make_scenario(sid, 42)
            for ev in env.dynamic_events:
                txt = str(ev.payload.get("alert_text", "")).lower()
                for phrase in banned:
                    self.assertNotIn(phrase, txt, f"Spoiler phrase '{phrase}' found in {sid}: {txt}")

    def test_clone_state_isolation(self):
        env = make_scenario("DynamicReq_L2_v2", 42)
        c = env.clone_state()
        c.step_num = 99
        c.tasks["REQ_A_API"].work_done = 5
        self.assertEqual(env.step_num, 0)
        self.assertEqual(env.tasks["REQ_A_API"].work_done, 0)


if __name__ == "__main__":
    unittest.main()
