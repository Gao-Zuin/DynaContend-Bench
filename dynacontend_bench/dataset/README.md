# DynaContend-Bench v2 Dataset Export (Red-Team Audited)

- `episodes.jsonl`: 378 held-out test episodes across 5 model/training arms, 3 structurally heterogeneous domains (`IncidentContend`, `PrivacyTriage`, `AdversarialBroker`), 3 layers, 3 topologies
- `messages.jsonl`: 16383 routed inter-agent messages with programmatic Contextual Integrity leak labels
- `counterfactuals.jsonl`: 378 shock-point counterfactual causal attribution records
- `ood_orbital_episodes.jsonl`: 48 zero-shot 4th unseen domain (`OrbitalOps`) cross-domain transfer episodes
- `dpo_train_pairs.jsonl`: 22 on-policy harvested counterfactual preference pairs (STRICTLY 18 TRAIN scenarios; ZERO test leakage)
