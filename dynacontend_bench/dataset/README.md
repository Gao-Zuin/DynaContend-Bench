# DynaContend-Bench Phase 5 Dataset Export

- `episodes.jsonl`: 324 held-out test episodes across 4 model/training arms, 3 domains, 3 layers, 3 topologies
- `messages.jsonl`: 13679 routed inter-agent messages with programmatic Contextual Integrity leak labels
- `counterfactuals.jsonl`: 324 shock-point counterfactual causal attribution records
- `dpo_train_pairs.jsonl`: 284 counterfactual-weighted preference pairs (STRICTLY from 18 TRAIN scenarios; ZERO test leakage)
