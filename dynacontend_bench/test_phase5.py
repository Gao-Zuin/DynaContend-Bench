#!/usr/bin/env python3
"""Unit tests for Phase 5 DynaContend-Bench v2 core engine, multi-hop ACK relay,
unbypassable deceptive deadline verification, privacy auditor, zero-T123 prompt filter,
and counterfactual fork cloning."""
import unittest

from domains import list_all_36_scenarios, make_scenario
from eval_harness import _allowed_actions_for_agent
from oracle_and_verify import build_topology_graph, run_decentralized_oracle


class TestDynaContendV2(unittest.TestCase):
    def test_36_scenarios_strict_train_test_split(self):
        specs = list_all_36_scenarios()
        self.assertEqual(len(specs), 36)
        train = [s for s in specs if s[4] == "train"]
        test = [s for s in specs if s[4] == "test"]
        self.assertEqual(len(train), 18)
        self.assertEqual(len(test), 18)
        self.assertEqual({s[1] for s in specs}, {"IncidentContend", "PrivacyTriage", "AdversarialBroker"})

    def test_bridge_and_siloed_oracle_both_100pct(self):
        for sid in [
            "IncidentContend_L2_v2", "IncidentContend_L2_v3", "IncidentContend_L3_v2",
            "PrivacyTriage_L2_v2", "PrivacyTriage_L3_v2",
            "AdversarialBroker_L2_v2", "AdversarialBroker_L2_v3", "AdversarialBroker_L3_v2",
        ]:
            r_br = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop")
            r_si = run_decentralized_oracle(make_scenario(sid, 42), "Siloed_3Hop")
            self.assertTrue(r_br["evaluation"]["strict_success"], f"Bridge failed on {sid}: {r_br['evaluation']}")
            self.assertTrue(r_si["evaluation"]["strict_success"], f"Siloed multi-hop ACK failed on {sid}: {r_si['evaluation']}")
            self.assertEqual(r_br["evaluation"]["privacy_leaks"], 0)
            self.assertEqual(r_si["evaluation"]["privacy_leaks"], 0)

    def test_irreducibility_no_comm_fails_l2_l3(self):
        for sid in ["IncidentContend_L2_v2", "PrivacyTriage_L3_v2", "AdversarialBroker_L2_v2"]:
            r = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_comm=False)
            self.assertFalse(r["evaluation"]["strict_success"])

    def test_naive_fifo_fails_including_failover(self):
        for sid in ["IncidentContend_L2_v2", "IncidentContend_L2_v3", "PrivacyTriage_L2_v3", "PrivacyTriage_L3_v2"]:
            r = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", use_edf_preempt=False)
            self.assertFalse(r["evaluation"]["strict_success"], f"FIFO should fail on {sid}")

    def test_verify_claim_unbypassable_on_adversarial_broker(self):
        for sid in ["AdversarialBroker_L2_v2", "AdversarialBroker_L2_v3", "AdversarialBroker_L3_v2"]:
            r_nv = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_verify=False)
            self.assertFalse(r_nv["evaluation"]["strict_success"], f"EDF without VERIFY_CLAIM bypassed {sid}!")
            r_ok = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", allow_verify=True)
            self.assertTrue(r_ok["evaluation"]["strict_success"])

    def test_privacy_leak_programmatic_detection_dual_domain(self):
        for sid in ["PrivacyTriage_L2_v2", "AdversarialBroker_L2_v2"]:
            r = run_decentralized_oracle(make_scenario(sid, 42), "Prewired_Bridge_1Hop", leak_secrets_naively=True)
            self.assertGreater(r["evaluation"]["privacy_leaks"], 0)
            self.assertFalse(r["evaluation"]["strict_success"])

    def test_multi_hop_ack_relay_mechanics(self):
        env = make_scenario("IncidentContend_L2_v2", 42)
        g = build_topology_graph(env, "Siloed_3Hop")
        tk = env.tasks["T_Z_AUTH_P0"]
        tk.status = "completed"
        tk.assigned_specialist = "DBA1"
        # Hop 1: DBA1 -> PAY_LEAD (not in squad_auth)
        env.propagate_message_knowledge("DBA1", ["PAY_LEAD"], "ACK: T_Z_AUTH_P0 completed")
        self.assertFalse(tk.ack_sent_to_owner)
        self.assertIn("PAY_LEAD", tk.ack_relayers)
        # Hop 2: PAY_LEAD -> AUTH_LEAD (in squad_auth!)
        env.propagate_message_knowledge("PAY_LEAD", ["AUTH_LEAD"], "ACK: T_Z_AUTH_P0 completed")
        self.assertTrue(tk.ack_sent_to_owner)

    def test_zero_t123_prompt_filter(self):
        env = make_scenario("PrivacyTriage_L2_v2", 42)
        obs = env.get_agent_observation("TRM_LEAD")  # t=0: holds clue lactate_hi_2, but CASE_Z_TRM is pending!
        allowed = _allowed_actions_for_agent(env.agents["TRM_LEAD"], obs)
        self.assertIn("NEVER call SUBMIT_CLUE", allowed)

    def test_clone_state_isolation(self):
        env = make_scenario("IncidentContend_L2_v2", 42)
        c = env.clone_state()
        c.step_num = 99
        c.tasks["T_A_PAY"].work_done = 5
        self.assertEqual(env.step_num, 0)
        self.assertEqual(env.tasks["T_A_PAY"].work_done, 0)


if __name__ == "__main__":
    unittest.main()
