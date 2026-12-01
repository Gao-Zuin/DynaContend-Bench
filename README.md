# DynaContend-Bench: Irreducible Multi-Agent Contention, Counterfactual Self-Evolution & Joint LoRA Post-Training (v2 — Red-Team Audited)

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

**DynaContend-Bench** is a research repository and benchmark suite targeting **Scaling-Law-resistant multi-agent coordination barriers** across **three structurally heterogeneous domains** (`IncidentContend`, `PrivacyTriage`, `AdversarialBroker` — 36 scenarios strictly split **18 Train / 18 Held-Out Test**), plus a **100% unseen 4th OOD transfer domain (`OrbitalOps`)**.

Every scenario in **v2** passes **6 strict mathematical gates in `<0.2s`** (eliminating decorative mechanics, reskinning, FIFO giveaways, and multi-hop ACK deadlocks):
- **[Gate 1] Decentralized Fog-of-War Bridge Oracle**: `72/72 (100.0%)`, 0 privacy leaks
- **[Gate 2] Decentralized Siloed 3-Hop Oracle (Multi-Hop ACK Relay)**: `36/36 (100.0%)`, 0 privacy leaks
- **[Gate 3] No-Communication Irreducibility (L2/L3)**: `0/24 (0.0%)`
- **[Gate 4] Naive Non-Preemptive FIFO Contention (ALL L2/L3 incl. Failover)**: `0/24 (0.0%)`
- **[Gate 5] Unbypassable Verification Necessity (EDF w/o `VERIFY_CLAIM`)**: `0/8 (0.0%)`
- **[Gate 6] Active Dual-Domain Contextual Integrity Privacy Gate**: `16/16 (100.0%)`

<p align="center">
  <img src="figures/fig15_phase5_selfevo_and_joint_lora.png" width="96%" alt="DynaContend-Bench v2 Hero Results & 4th-Domain OOD Transfer"/>
</p>

---

## Key Empirical Findings (378 Held-Out Test + 48 Unseen 4th-Domain OOD Episodes)

### 1. v2 Held-Out Test (18 Unseen Test Scenarios × 3 Topologies, Zero Test Leakage)

| Model / Method (Held-Out Test) | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | Overall Strict% | Overall Util% | Privacy Leak% | ExecErr% | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | — |
| `Qwen3-4B Base` (N=54) | 38.9% (47.4%) | 22.2% (49.9%) | 11.1% (26.3%) | 24.1% | 41.2% | 3.7% | 2.9% | 4.28 |
| **`Qwen3-4B Balanced-SFT`** (N=54) | **94.4% (94.5%)** | **94.4% (94.5%)** | **94.4% (94.5%)** | **94.4%** | **94.5%** | **0.0%** | **2.2%** | **28.92** |
| `Qwen3-4B Replay-DAgger` (N=54) | 83.3% (86.3%) | 77.8% (82.2%) | 83.3% (86.3%) | 81.5% | 84.9% | **0.0%** | **2.1%** | 24.37 |
| `Qwen3-8B Zero-Shot` (N=108) | 36.1% (56.3%) | 55.6% (73.3%) | 58.3% (76.6%) | 50.0% | 68.7% | 22.2% | 7.4% | 8.75 |
| `Qwen3-8B CF-SelfEvo v2` (N=108, Val-Gated) | 33.3% (56.3%) | 61.1% (74.3%) | 63.9% (78.1%) | 52.8% | 69.5% | 22.2% | 7.2% | 9.19 |

### 2. True Zero-Shot 4th Unseen Domain Transfer (`OrbitalOps`, N=12 — 100% Novel Domain/Roles/Tasks/Capabilities/Secrets)

| Model (Trained ONLY on Domains 1–3) | Strict Pass% | Mean Util% | Privacy Leak% | ExecErr% | Deliv/Ep | Util/1kD | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B Base` | `0.0%` (0/12) | 22.6% | 16.7% | 6.1% | 184 | 1.23 | Baseline |
| `Qwen3-8B Zero-Shot` | `41.7%` (5/12) | 55.8% | 25.0% | 6.2% | 112 | 4.99 | — |
| **`Qwen3-4B Balanced-SFT`** | **`91.7%` (11/12)** | **92.2%** | **0.0%** | **0.0%** | **79** | **11.63** | **`p=0.00098` (vs 4B)** / **`p=0.031` (vs 8B)** |
| `Qwen3-4B Replay-DAgger` | `83.3%` (10/12) | 86.2% | **0.0%** | **0.0%** | **74** | **11.65** | — |

### Headline Takeaways
1. **Half-Scale Joint Weight Training Dominates Zero-Shot 8B (`+46.3 pp` Held-Out, `+50.0 pp` Unseen 4th Domain)**: `Qwen3-4B Balanced-SFT` (`33.03M` LoRA params, 1 epoch strictly on 18 Train scenarios) jumps from `24.1% → 94.4%` (`+38/-0`, McNemar `p=7.28e-12`) on Held-Out Test and **`0.0% → 91.7%` (`+11/-0`, `p=0.00098`)** with `0.0%` privacy leaks and `0.0%` execution errors on the completely unseen 4th domain `OrbitalOps`—beating `Qwen3-8B Zero-Shot` (`41.7%`, `+6/-0`, `p=0.03125`) by **+50.0 pp**!
2. **Clean Topology Pareto Tradeoff Restored**: On zero-shot 8B, `Prewired_Bridge_1Hop` (`55.6%`) outperforms `Siloed_3Hop` (`36.1%`) by `+19.5 pp` while achieving `2.2×` the information efficiency of `Flat_Broadcast` (`8.75` vs `4.00 Util/1kD`); meanwhile `Siloed_3Hop` exhibits the lowest privacy leakage (`5.6%` vs `33.3%` Bridge / `27.8%` Flat), revealing a clean **Security-vs-Latency organizational frontier**.
3. **Honest Stage-2 DPO & Text Self-Evolution Ablations**:
   - Unassisted 8B text reflection (`CF-SelfEvo v2`) fails to beat baseline across the 3 heterogeneous domains (`0/2` generations pass validation gating);
   - Raw 22-pair On-Policy DPO without replay causes catastrophic forgetting (`ExecEr → 48–84%`); adding a 240-sample SFT replay buffer (`Replay-DAgger`, see `fig18`) stabilizes `IncidentContend` & `PrivacyTriage` at `100%` (`0.0%` error) while exposing how skewed small-batch DPO over-suppresses `VERIFY_CLAIM`.

<p align="center">
  <img src="figures/fig17_phase5_cross_domain_forensics.png" width="96%" alt="Forensic Timelines: Deception Trap & 4th-Domain OOD Transfer"/>
</p>
<p align="center">
  <img src="figures/fig18_phase5_v2_training_loss_curves.png" width="88%" alt="Step-Level LoRA SFT & Replay-DAgger Training Curves"/>
</p>

---

## Repository Structure

```text
DynaContend-Bench/
├── dynacontend_bench/                  # Flagship Phase 5 v2: 3 Heterogeneous Domains + 4th OOD Domain
│   ├── core_engine.py                  # Fog-of-War engine, multi-hop ACK relay, claimed_deadline & CI auditor
│   ├── domains.py                      # 36 heterogeneous scenarios (IncidentContend, PrivacyTriage, AdversarialBroker)
│   ├── oracle_and_verify.py            # Fog-of-War oracle, 6 mathematical gates & shock-point counterfactuals
│   ├── eval_harness.py                 # Unified vLLM + batched PyTorch/LoRA harness (zero-T123 prompt filter)
│   ├── self_evolution.py               # CF-SelfEvo v2 (all 3 topologies, validation-gated)
│   ├── joint_lora_train.py             # Stage-1 Balanced Joint SFT + Stage-2 On-Policy DAgger harvester
│   ├── train_replay_dagger_v2.py       # Replay-Stabilized On-Policy DAgger + CF-DPO ablation
│   ├── ood_4th_domain_eval.py          # 100% Unseen 4th Domain (`OrbitalOps`) zero-shot transfer suite
│   ├── analyze_and_plot.py             # Exact McNemar, bootstrap CI, dataset export & figs 14-18
│   ├── test_phase5.py                  # 9 deterministic unit tests
│   ├── results/                        # Curated experiment summaries, evolution history & step-level train_log
│   └── dataset/                        # JSONL dataset (378 test eps, 48 OOD OrbitalOps eps, 16,383 msgs)
├── benchmarks/                         # Phases 1–4 Complete Empirical Foundation
│   ├── phase1_orch_audit/              # 8,875-episode ORCH audit & stratified causal permutation verification
│   ├── phase2_incidentops/             # IncidentOps-Bench (GCEL ledger & 288-ep cross-scale study)
│   ├── phase3_embodied_sync/           # EmbodiedSync-Bench (5 spatial-physical families + 1,050-ep proofs)
│   └── phase4_wildfire_dynamic_org/    # Dynamic Wildfire Org Bench (44 tasks, linter, clean bridge probe v2)
├── figures/                            # Publication-grade figures (fig1–fig18)
└── docs/                               # Full bilingual reports (Phase 1–3 English report + 01–12 Chinese reports)
```

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify all 9 unit tests & 6 strict mathematical gates (< 0.3s, CPU only)
cd dynacontend_bench
python3 test_phase5.py
python3 oracle_and_verify.py
python3 ood_4th_domain_eval.py --verify-only

# 2. Evaluate OpenAI-compatible / vLLM model on Held-Out Test
python3 eval_harness.py \
  --out-dir runs_v2/exp1_8b_baseline_test \
  --backend vllm --model qwen3-8b --base-url http://127.0.0.1:8000/v1 \
  --split test --topos Siloed_3Hop Prewired_Bridge_1Hop Flat_Broadcast \
  --seeds 42 137 --workers 8 --tag qwen3_8b_zeroshot_v2

# 3. Train CF-JointLoRA v2 on Qwen3-4B (single 48GB GPU, strictly 18 Train scenarios)
python3 joint_lora_train.py --model-path Qwen/Qwen3-4B --device cuda:0
```

## Documentation & Detailed Reports

- **v2 Red-Team Fixes & 4th-Domain OOD Transfer Report**: [`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **Phase 5 v1 Initial Report**: [`docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md`](docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md)
- **Phase 4 Wildfire Interface Fixes & Line-by-Line Deduction**: [`docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md`](docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md)
- **Phases 1–3 Consolidated English Report**: [`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)

## License

Released under the [MIT License](LICENSE).
