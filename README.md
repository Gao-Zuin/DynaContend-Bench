# DynaContend-Bench: Irreducible Multi-Agent Coordination Under Triple-Dynamic Perturbations

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a> | <a href="CHANGELOG.md">Changelog</a>
</p>

**DynaContend-Bench** is a controlled, mathematically gated multi-agent benchmark studying **irreducible coordination bottlenecks under simultaneous runtime perturbations** across three orthogonal dynamic axes (**Triple-Dynamic Perturbations**):

1. **`DynamicTask` (Dynamic Task Injection & Preemption)**: Mid-episode `SPAWN_TASK` arrivals triggering bilateral preemption (`switch_cost=1`) and 3-squad **Priority Inversion** (`L3`).
2. **`DynamicReq` (Dynamic Requirement Escalation & Claim Verification)**: Mid-episode `PRIORITY_ESCALATION` shocks that tighten `deadline_step`, escalate SLA penalties, inject new dependency clues / ACK requirements under **Fog-of-War**, and pair genuine escalations with unbypassable over-escalation traps requiring `VERIFY_CLAIM` (`L2 v1/v3`, `L3`).
3. **`DynamicAgent` (Dynamic Agent Churn & Compound Triple-Dynamic)**: Mid-episode `MEMBER_OFFLINE` + `MEMBER_JOIN` handoff shocks (`L1/L2`) culminating in **Compound Triple-Dynamic (`L3`)** scenarios where `PRIORITY_ESCALATION`, `SPAWN_TASK`, and `MEMBER_OFFLINE/JOIN` fire simultaneously.

The suite comprises **36 core scenarios** (`3 dynamic families × 3 difficulty layers × 4 variants`, strictly split **18 Train `v0/v1` / 18 Held-Out Test `v2/v3`**), an **unseen 4th transfer domain (`OrbitalOps`, 4 pure Triple-Dynamic scenarios)**, **3 controlled organizational topologies** (`Siloed_3Hop`, `Prewired_Bridge_1Hop`, `Flat_Broadcast`), **bijective procedural identifier renaming (`seed != 42`)**, and **Shock-Point Counterfactual Fork-and-Replay** attribution.

> [!NOTE]
> **v4.0 Refactor (2026-12-02)**: Following our research-focus audit, the orthogonal privacy/PII side-branch from v3 was removed so that every scenario, metric, and failure mode isolates the **Triple-Dynamic × Organizational Topology** research spine cleanly. All deterministic engine gates and unit tests pass 100% on the new suite; fresh LLM benchmark runs on the refactored v4.0 suite are queued (`runs_triple_dynamic/`), while the 641 archived pre-refactor v3 episodes remain preserved in [`dynacontend_bench/results/`](dynacontend_bench/results/) and [`dynacontend_bench/dataset/`](dynacontend_bench/dataset/).

---

## Mathematical Quality Gates & Deterministic Verification (v4.0 — 100% PASS in `<0.20s`)

Every scenario in the Pure Triple-Dynamic suite is **zero-spoiler**, enforces **negation-safe multi-hop ACK tracking** and **Fog-of-War escalation visibility**, and passes **12 deterministic unit tests + 5 strict mathematical gates** on both canonical (`s42`) and 100% procedurally renamed (`s137`) instances:

| Gate / Test Suite | What It Proves | v4.0 Triple-Dynamic Result |
|---|---|---:|
| **Unit Tests (`test_phase5.py`)** | `PRIORITY_ESCALATION` Fog-of-War, No-Comm/FIFO/No-Verify traps, negation-safe ACK, `already_verified`, `s137` bijective renaming, zero spoilers, zero privacy fields | **`12/12` PASS** |
| **[Gate 1] Fog-of-War Bridge Reference (`s42` + `s137`)** | Every scenario is strictly solvable under partial observability & identifier renaming | **`72/72` (`100.0%`)** |
| **[Gate 2] Siloed 3-Hop Reference (Multi-Hop ACK)** | Every scenario remains solvable across 3-hop organizational silos via multi-hop relay | **`36/36` (`100.0%`)** |
| **[Gate 3] No-Communication Baseline (`L2/L3`)** | Cross-agent communication is mathematically irreducible (cannot be solved locally) | **`0/24` (`0.0%`)** |
| **[Gate 4] Naive Non-Preemptive FIFO (`L2/L3`)** | Static non-preemptive execution fails every contention/escalation/failover scenario | **`0/24` (`0.0%`)** |
| **[Gate 5] EDF without `VERIFY_CLAIM`** | Over-escalation traps cannot be bypassed without active claim verification | **`0/6` (`0.0%`)** |
| **Unseen 4th Domain `OrbitalOps` (`s42` & `s137`)** | All 4 OOD scenarios (`DynTask`, `DynReq_Esc`, `DynReq_Verify`, `Compound_L3`) pass Gates 1–5 | **`8/8` (`100.0%`)** |

---

## Scenario Taxonomy (36 Core + 4 Unseen OOD)

| Family | Perturbation Primitive | `L1` (Baseline) | `L2` (Core Contention) | `L3` (Hard / Compound) |
|---|---|---|---|---|
| **`DynamicTask`** | `SPAWN_TASK` + `switch_cost=1` | Single-team arrival | Cross-team urgent spawn forcing bilateral preemption | 3-squad **Priority Inversion** chain |
| **`DynamicReq`** | `PRIORITY_ESCALATION` + `VERIFY_CLAIM` | Single deadline tighten + clue sync | Genuine escalation (`v0/v2`) & unbypassable over-escalation trap (`v1/v3`) | Multi-hop escalation + deceptive priority collision |
| **`DynamicAgent`** | `MEMBER_OFFLINE` + `MEMBER_JOIN` | Local failover handoff | Cross-team mid-work failover + context transfer | **Compound Triple-Dynamic**: simultaneous escalation + spawn + churn |
| **`OrbitalOps`** *(OOD)* | All 3 primitives (spaceflight domain) | — | `DynTask_L2`, `DynReq_Esc_L2`, `DynReq_Verify_L2` | `OrbitalOps_Compound_L3` |

---

## Empirical Status: v4.0 Suite vs. Archived v3 Rigor Audit

### 1. Current Pure Triple-Dynamic Suite (`v4.0`, `bb2b059`)
- **Deterministic Engine & 5-Gate Verification**: **100% Complete & Passing** (`12/12` tests, `72/72` Gate 1, `36/36` Gate 2, `0/24` Gate 3, `0/24` Gate 4, `0/6` Gate 5, `8/8` `OrbitalOps`).
- **Live LLM Evaluation Runs (`runs_triple_dynamic/`)**: **0 episodes run yet** (ready to execute across `DynamicTask`, `DynamicReq`, `DynamicAgent`, and `OrbitalOps` with deconfounded thinking token budgets).

### 2. Archived Pre-Refactor Multi-Domain Audit (`v3.0`, 641 Episodes in `results/` & `dataset/`)
> [!IMPORTANT]
> The table below summarizes the **archived v3.0 benchmark** (`IncidentContend`, `PrivacyTriage`, `AdversarialBroker`, **with** the Contextual Integrity privacy branch and **without** `PRIORITY_ESCALATION`). These numbers are retained for full historical traceability and **must not** be conflated with the refactored v4.0 Pure Triple-Dynamic suite.

| Archived v3 Model / Method (`s42`, `N=54`) | `Siloed_3Hop` Strict% | `Prewired_Bridge` Strict% | `Flat_Broadcast` Strict% | Overall Strict% | Privacy Leak% | ParseFail% | AvgCompTok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Reference Policy** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | 0.0% | — |
| `Qwen3-4B Base` (N=54) | 33.3% | 22.2% | 11.1% | 22.2% | 0.0% | 0.3% | 40.9 |
| `Qwen3-8B Thinking` (N=54, 1k cap) | 33.3% | 33.3% | 27.8% | 31.5% | 11.1% | *30.6%* | 829.3 |
| `Qwen3-8B Zero-Shot` (N=54) | 33.3% | 50.0% | 77.8% | 53.7% | 14.8% | 0.1% | 46.8 |
| `Qwen3-8B CF-SelfEvo v3` (N=54) | 44.4% | 77.8% | 72.2% | 64.8% | 9.3% | 0.0% | 47.5 |
| `DeepSeek-Flash` (Frontier, N=54) | 44.4% | 88.9% | 88.9% | 74.1% | **0.0%** | *16.1%* | 547.1 |
| `DeepSeek-V4-Pro`* (Frontier, N=29) | **44.4%** *(18/18)* | **100.0%** *(11/18)* | — | — | **0.0%** | *22.0%* | 663.6 |
| `Qwen3-4B LODO (3-Fold)` (N=54, 0% target domain) | **83.3%** | **100.0%** | **100.0%** | **94.4%** | **0.0%** | **0.0%** | 44.8 |
| `Qwen3-4B Balanced-SFT v3` (N=54) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 44.5 |

*\*`DeepSeek-V4-Pro` completed 18/18 `Siloed_3Hop` and 11/18 `Prewired_Bridge_1Hop` episodes prior to API balance exhaustion (`402`). Archived v3 generalization probes: `Qwen3-4B SFT` scored `87.0%` (`s137` renamed, N=54) and `100.0%` (`s42`) / `83.3%` (`s137`) on v3 `OrbitalOps`. See [`docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md`](docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md) for complete tables and figures (`fig14`–`fig19`).*

---

## Repository Structure

```text
DynaContend-Bench/
├── dynacontend_bench/                  # Pure Triple-Dynamic Suite (v4.0) + Archived v3 Results
│   ├── core_engine.py                  # Fog-of-War engine, PRIORITY_ESCALATION propagation, negation-safe ACK & procedural renaming
│   ├── domains.py                      # 36 zero-spoiler scenarios (DynamicTask, DynamicReq, DynamicAgent)
│   ├── oracle_and_verify.py            # Decentralized Fog-of-War reference policy, 5 mathematical gates & shock-point counterfactuals
│   ├── eval_harness.py                 # Unified OpenAI/vLLM (non-thinking & thinking) + batched PyTorch/LoRA harness
│   ├── self_evolution.py               # CF-SelfEvo (topology-conditioned, multi-candidate K=2, validation-gated)
│   ├── joint_lora_train.py             # Deduplicated Joint Multi-Role LoRA SFT + --exclude-domain 3-Fold LODO trainer
│   ├── train_replay_dagger_v2.py       # Replay-Stabilized On-Policy DAgger + CF-DPO ablation
│   ├── ood_4th_domain_eval.py          # Unseen 4th Domain (`OrbitalOps`) Triple-Dynamic transfer suite (s42 & renamed s137)
│   ├── analyze_and_plot.py             # Statistical analysis, JSONL export & figure generation
│   ├── test_phase5.py                  # 12 deterministic unit tests
│   ├── results/                        # Archived v3 experiment summaries, LODO logs & evolved playbook
│   └── dataset/                        # Archived v3 JSONL dataset (641 episodes, 13,581 messages)
├── benchmarks/                         # Phases 1–4 Historical Foundation
│   ├── phase1_orch_audit/              # 8,875-episode ORCH audit & stratified causal permutation verification
│   ├── phase2_incidentops/             # IncidentOps-Bench (GCEL ledger & 288-ep cross-scale study)
│   ├── phase3_embodied_sync/           # EmbodiedSync-Bench (5 spatial-physical families + 1,050-ep proofs)
│   └── phase4_wildfire_dynamic_org/    # Dynamic Wildfire Org Bench (44 tasks, linter, clean bridge probe v2)
├── figures/                            # Publication-grade figures (archived Phases 1–5 v3: fig1–fig19)
├── docs/                               # Narrative overview + bilingual reports (01–13)
└── CHANGELOG.md                        # v1 -> v2 -> v3 -> v4 governance & red-team audit trail
```

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify all 12 unit tests & 5 strict mathematical gates on canonical s42 & renamed s137 (< 0.2s, CPU only)
cd dynacontend_bench
python3 test_phase5.py
python3 oracle_and_verify.py
python3 ood_4th_domain_eval.py --verify-only --seed 42
python3 ood_4th_domain_eval.py --verify-only --seed 137

# 2. Evaluate an OpenAI-compatible / vLLM / Frontier model on Held-Out Test (N=54, 3 families × 3 topologies)
python3 eval_harness.py \
  --out-dir runs_triple_dynamic/exp_eval \
  --backend openai --model qwen3-8b --base-url http://127.0.0.1:8000/v1 \
  --max-tokens 1024 --split test --seeds 42 --workers 4 --tag qwen3_8b_zs_v4

# 3. Evaluate on Unseen 4th Domain OrbitalOps (s42 & renamed s137)
python3 ood_4th_domain_eval.py \
  --out-dir runs_triple_dynamic/ood_orbital \
  --backend openai --model qwen3-8b --base-url http://127.0.0.1:8000/v1 \
  --seed 42 --tag qwen3_8b_zs_orbital_s42

# 4. Train Deduplicated 4B Joint LoRA SFT (or strict LODO via --exclude-domain) on a single 48GB GPU
python3 joint_lora_train.py --model-path Qwen/Qwen3-4B --device cuda:0 --sft-only --eval-seeds 42 137
python3 joint_lora_train.py --model-path Qwen/Qwen3-4B --device cuda:0 --sft-only --exclude-domain DynamicReq
```

## Documentation & Reports

- **Clean Paper-Style Research Narrative (Chinese)**: [`docs/PAPER_NARRATIVE_ZH.md`](docs/PAPER_NARRATIVE_ZH.md)
- **Archived v3 Rigor Audit, Frontier Scaling-Law & 3-Fold LODO Report (Chinese)**: [`docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md`](docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md)
- **Archived v2 Red-Team Fixes & 4th-Domain OOD Transfer Report**: [`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **Phases 1–3 Consolidated English Report**: [`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)
- **Complete Benchmark Changelog (v1 → v2 → v3 → v4)**: [`CHANGELOG.md`](CHANGELOG.md)

## License

Released under the [MIT License](LICENSE).
