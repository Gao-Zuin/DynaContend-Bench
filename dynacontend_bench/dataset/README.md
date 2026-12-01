# DynaContend-Bench v3 Dataset Export (Zero-Spoiler, Semantic CI & Strictly Deduplicated)

- `episodes.jsonl`: 407 canonical held-out test episodes (`seed=42`, ZERO pseudoreplication) across 8 arms (`Qwen3-4B Base`, `4B Balanced-SFT v3`, `4B 3-Fold LODO`, `8B Zero-Shot`, `8B Thinking`, `8B CF-SelfEvo v3`, `DeepSeek-Flash`, and `DeepSeek-V4-Pro`)
- `messages.jsonl`: 13581 routed inter-agent messages with dual-layer exact+semantic Contextual Integrity leak labels
- `counterfactuals.jsonl`: 407 shock-point counterfactual causal attribution records
- `renamed_s137_episodes.jsonl`: 162 100% procedurally identifier-renamed stress-test episodes (`seed=137`, zero identifier overlap with train)
- `ood_orbital_episodes.jsonl`: 72 zero-shot 4th unseen domain (`OrbitalOps`, both canonical `s42` and procedurally renamed `s137`) episodes
