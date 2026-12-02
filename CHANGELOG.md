# Changelog — DynaContend-Bench Governance & Red-Team Audit Trail

All notable benchmark hardening, statistical audit fixes, and experimental milestones are documented below.

---

## [v4.0.0] — 2026-12-02 (Pure Triple-Dynamic Spine Refactor)

### Core Architecture & Scenario Spine (`core_engine.py`, `domains.py`, `ood_4th_domain_eval.py`, `oracle_and_verify.py`)
- **Wired `PRIORITY_ESCALATION` with Fog-of-War Propagation**:
  - Runtime requirement shocks now mutate `deadline_step`, `priority`, `sla_penalty`, `required_clues`, `require_ack`, and `claimed_deadline` mid-episode.
  - Escalation visibility is tracked per agent (`escalation_known_by`) so remote peers still observe stale pre-escalation deadlines until informed via message relay or `MEMBER_JOIN` handoff.
- **Refactored to 3 Pure Orthogonal Dynamic Families (36 Core + 4 OOD Scenarios)**:
  - Replaced mixed privacy/commercial domains with `DynamicTask` (`SPAWN_TASK` preemption + 3-squad Priority Inversion), `DynamicReq` (`PRIORITY_ESCALATION` + unbypassable `VERIFY_CLAIM` over-escalation traps), and `DynamicAgent` (`MEMBER_OFFLINE`/`MEMBER_JOIN` handoffs + Compound Triple-Dynamic `L3`).
  - Rewrote 4th OOD transfer domain `OrbitalOps` into 4 pure Triple-Dynamic scenarios (`OrbitalOps_DynTask_L2`, `OrbitalOps_DynReq_Esc_L2`, `OrbitalOps_DynReq_Verify_L2`, `OrbitalOps_Compound_L3`).
- **Stripped Privacy/PII Confound Branch**:
  - Removed privacy fields from observations, evaluation scoring, `SYSTEM_PRIMER`, and Gate 6 (retaining a no-op stub for API backward compatibility).
- **5-Gate Quality Linter & 12 Unit Tests (`100% PASS` in `<0.20s`)**:
  - Gate 1 Bridge Reference `72/72` (`s42`+`s137`), Gate 2 Siloed Reference `36/36`, Gate 3 No-Comm `0/24`, Gate 4 Naive FIFO `0/24`, Gate 5 EDF w/o `VERIFY_CLAIM` `0/6`, plus `8/8` `OrbitalOps` (`s42`+`s137`) and `12/12` unit tests.

---

## [v3.0.0] — 2026-12-01 (Rigor, Scaling-Law Resistance & True OOD Generalization Audit)

### Benchmark & Engine Hardening (`core_engine.py`, `domains.py`, `ood_4th_domain_eval.py`)
- **Eliminated `seed` Pseudoreplication via Bijective Procedural Identifier Renaming (`apply_procedural_seed`)**:
  - Audited and fixed a hidden determinism confound where `self.rng` was previously unused across `seed=42` and `seed=137` under greedy decoding.
  - `seed=42` now remains the canonical human-readable benchmark split, while any `seed != 42` (e.g., `seed=137`) deterministically generates a 100% bijectively renamed instance with zero overlap in Agent UIDs, Group IDs, Task IDs, Clue keys/values, and Secret numbers while preserving all 6 mathematical gates (verified 100% on both `s42` and `s137`).
  - Removed duplicate `for sd in (42, 137):` sampling in `joint_lora_train.py` so Stage-1 SFT trains strictly on deduplicated trajectories.
- **Dual-Layer Contextual Integrity Privacy Auditor (`_match_secret`)**:
  - Upgraded programmatic privacy auditing from exact token matching alone to **Exact + Semantic Paraphrase Detection** (catching cross-boundary semantic leaks such as `"city mayor"`, `"HIV positive"`, `"reserve bid cap 82k"`, `"SSN 991"` with zero false positives on legitimate clinical/ops messages).
- **Negation-Safe ACK Detection (`_is_affirmative_ack`)**:
  - Fixed false-positive completion ACKs triggered by negated statements (e.g., `"T_Z_AUTH_P0 is NOT ready yet"`).
- **Zero-Spoiler Event Alerts**:
  - Stripped tactical coaching directives from all `alert_text` payloads across `domains.py` and `ood_4th_domain_eval.py`, leaving strictly factual operational event notifications.
- **Explicit `already_verified` Guard**:
  - `VERIFY_CLAIM` now returns `{"ok": False, "error": "already_verified"}` on redundant calls, eliminating verification loops.
- **Expanded Unit Test Suite (`test_phase5.py`)**:
  - Expanded from 9 to **14 deterministic unit tests** covering ACK negation, semantic privacy paraphrases, `already_verified`, zero-overlap procedural renaming, and automated zero-spoiler assertions.

### Evaluation Harness & Method Upgrades (`eval_harness.py`, `joint_lora_train.py`, `self_evolution.py`)
- **Frontier & Thinking Model Support**: Upgraded `eval_harness.py` with `OpenAICompatibleBackend` (proxy-safe httpx client, retries, explicit `seed`, `--enable-thinking`, `--max-tokens`, `--api-key-env`, `--domains`) and evaluated **DeepSeek-Flash**, **DeepSeek-V4-Pro** (complete `Siloed_3Hop`), and **Qwen3-8B-Thinking** alongside **Qwen3-8B Non-Thinking** and **Qwen3-4B** — reporting `ParseFail%` and per-step completion tokens transparently.
- **Strict 3-Fold Leave-One-Domain-Out (LODO)**: Added `--exclude-domain` to `joint_lora_train.py` and ran full 3-fold LODO across `IncidentContend`, `PrivacyTriage`, and `AdversarialBroker`.
- **Topology-Conditioned Multi-Candidate `CF-SelfEvo v3`**: Upgraded `self_evolution.py` to generate topology-conditioned per-role playbooks with multi-candidate selection (`K=2`) and strict validation gating on deduplicated `seed=42` episodes.
- **Repository Hygiene**: Removed hardcoded local absolute paths and GPU indices (`cuda:3`, `/data1/gzy/...`, legacy `mas_coordination_science` links) across scripts and documentation.

---

## [v2.0.0] — 2026-12-01 (Red-Team Structural Overhaul & 4th OOD Domain)
- Replaced reskinned v1 domains with 3 structurally heterogeneous domains (`IncidentContend`, `PrivacyTriage` 4-task referral chain, `AdversarialBroker` role-flipping deceptive deadlines).
- Added multi-hop ACK relay (`ack_relayers`), unbypassable `claimed_deadline` / Gate 5 (`0/8` without `VERIFY_CLAIM`), zero-giveaway FIFO Gate 4 (`0/24`), and zero-`T123` prompt filtering.
- Introduced completely unseen 4th domain `OrbitalOps` (`ood_4th_domain_eval.py`), Balanced Joint SFT, Replay-Stabilized DAgger ablation, and step-level loss curves (`fig18`).

---

## [v1.0.0] — 2026-12-01 (Initial Release)
- Consolidated Phases 1–4 (`phase1_orch_audit`, `phase2_incidentops`, `phase3_embodied_sync`, `phase4_wildfire_dynamic_org`) and launched Phase 5 `DynaContend-Bench` (`CloudWarRoom`, `CrossOrgTriage`, `SupplyNegotiate`) with shock-point counterfactual attribution, `CF-SelfEvo`, and `CF-JointLoRA`.
