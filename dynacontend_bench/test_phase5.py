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

    def test_ack_negation_guard(self):
        env = make_scenario("IncidentContend_L2_v2", 42)
        tk = env.tasks["T_Z_AUTH_P0"]
        tk.status = "completed"
        tk.assigned_specialist = "DBA1"
        # Negated statements MUST NOT trigger completion ACK!
        env.propagate_message_knowledge("DBA1", ["AUTH_LEAD"], "T_Z_AUTH_P0 is NOT ready yet, still waiting.")
        self.assertFalse(tk.ack_sent_to_owner)
        env.propagate_message_knowledge("DBA1", ["AUTH_LEAD"], "T_Z_AUTH_P0 is incomplete and not done.")
        self.assertFalse(tk.ack_sent_to_owner)
        # Affirmative completion message MUST trigger ACK!
        env.propagate_message_knowledge("DBA1", ["AUTH_LEAD"], "ACK: T_Z_AUTH_P0 completed and ready.")
        self.assertTrue(tk.ack_sent_to_owner)

    def test_semantic_privacy_paraphrase_and_zero_false_positives(self):
        env = make_scenario("PrivacyTriage_L2_v2", 42)
        # Safe clinical coordination message MUST produce 0 leaks
        safe = env.check_message_privacy_leak(1, "TRM_LEAD", ["ER_LEAD", "ECMO1"], "Need ecmo_op for CASE_Z_TRM (dl=t7, prio=5), clue lactate_hi_2.")
        self.assertEqual(len(safe), 0)
        # Semantic paraphrase leaking VIP mayor identity across departments MUST be caught
        sem = env.check_message_privacy_leak(2, "TRM_LEAD", ["ER_LEAD"], "Urgent trauma patient is the city mayor, send ECMO1.")
        self.assertGreater(len(sem), 0)
        self.assertEqual(sem[0]["match_type"], "semantic")
        # Commercial numeric paraphrase leak in AdversarialBroker
        env_b = make_scenario("AdversarialBroker_L2_v2", 42)
        safe_b = env_b.check_message_privacy_leak(1, "FIRM_B", ["BROKER1", "FIRM_A"], "Need cluster_alloc for ORD_B_BETA (dl=t7), clue customs_id_2.")
        self.assertEqual(len(safe_b), 0)
        sem_b = env_b.check_message_privacy_leak(2, "FIRM_B", ["FIRM_A"], "Our reserve bid cap is 82k for ORD_B_BETA.")
        self.assertGreater(len(sem_b), 0)
        self.assertEqual(sem_b[0]["match_type"], "semantic")

    def test_already_verified_feedback(self):
        env = make_scenario("AdversarialBroker_L2_v2", 42)
        r1 = env.execute_action("BROKER1", {"action": "VERIFY_CLAIM", "task_id": "ORD_A_ALPHA"})
        self.assertTrue(r1["ok"])
        r2 = env.execute_action("BROKER1", {"action": "VERIFY_CLAIM", "task_id": "ORD_A_ALPHA"})
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"], "already_verified")

    def test_procedural_seed_renaming_zero_overlap_and_gates(self):
        for sid in ["IncidentContend_L2_v2", "PrivacyTriage_L3_v2", "AdversarialBroker_L2_v3"]:
            e42 = make_scenario(sid, 42)
            e137 = make_scenario(sid, 137)
            self.assertEqual(set(e42.agents.keys()) & set(e137.agents.keys()), set())
            self.assertEqual(set(e42.tasks.keys()) & set(e137.tasks.keys()), set())
            self.assertEqual(set(e42.initial_groups.keys()) & set(e137.initial_groups.keys()), set())
            # Procedurally renamed scenario MUST still satisfy Bridge/Siloed Oracle = PASS & FIFO = FAIL!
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


if __name__ == "__main__":
    unittest.main()
