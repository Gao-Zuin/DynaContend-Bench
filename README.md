# DynaContend-Bench: Irreducible Multi-Agent Contention, Counterfactual Self-Evolution & Joint LoRA Post-Training

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

**DynaContend-Bench** is a research repository and benchmark suite studying **Scaling-Law-resistant multi-agent coordination barriers**—where single-agent scaling alone cannot eliminate failures caused by strict information silos (*Hidden Profiles*), programmatic *Contextual Integrity* privacy boundaries, exclusive scarce-specialist contention with switching costs & hard EDF deadlines, 3-group *Priority Inversion*, mixed-motive claim inflation, and mid-episode member attrition/onboarding.

It spans **five empirical phases**, culminating in our flagship **Phase 5 `DynaContend-Bench`** (3 realistic operational domains × 3 contention layers × 3 communication topologies, strictly split into **18 Train / 18 Held-Out Test** scenarios), **Shock-Point Counterfactual Causal Attribution**, **Counterfactual-Guided Prompt Self-Evolution (`CF-SelfEvo`)**, and **Real Multi-Role Joint Weight Post-Training (`CF-JointLoRA`)**.

<p align="center">
  <img src="figures/fig15_phase5_selfevo_and_joint_lora.png" width="96%" alt="CF-SelfEvo vs CF-JointLoRA Held-Out Comparison"/>
</p>

---

## Key Empirical Findings (324 Held-Out Test Episodes, Zero Train/Test Leakage)

| Model / Method (Held-Out Test) | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | Overall Strict% | Overall Util% | Privacy Leak% | ExecErr% | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | 83.3% (88.9%) | **100.0% (100.0%)** | 100.0% (100.0%) | 94.4% | 96.3% | **0.0%** | 0.0% | — |
| `Qwen3-4B Base` (N=54) | 38.9% (48.0%) | 27.8% (39.7%) | 22.2% (38.2%) | 29.6% | 42.0% | 1.9% | 4.9% | 3.62 |
| **`Qwen3-4B CF-JointLoRA`** (N=54) | **50.0% (68.9%)** | **55.6% (73.4%)** | **33.3% (55.5%)** | **46.3%** | **65.9%** | **0.0%** | **0.6%** | **12.49** |
| `Qwen3-8B Zero-Shot` (N=108) | 66.7% (82.2%) | 52.8% (82.3%) | **94.4% (98.3%)** | 71.3% | 87.6% | 3.7% | 27.0% | 10.83 |
| **`Qwen3-8B CF-SelfEvo`** (N=108) | **80.6% (87.9%)** | **66.7%** (78.5%) | 72.2% (78.8%) *(OOD)* | **73.1%** | 81.7% | **0.9%** | 23.2% | 10.83 |

1. **Joint Weight Post-Training (`CF-JointLoRA 4B`) Doubles Bridge Performance & Matches Zero-Shot 8B at Half Scale**:
   - Trained strictly on the 18 Train scenarios (`33.03M` pure-PyTorch LoRA `r=16, α=32` params: Stage-1 Joint Multi-Role SFT + Stage-2 Counterfactual-Lift-Weighted DPO, `0/284` test leakage).
   - Improves **all 3 topologies** on unseen Held-Out Test (`+16.7 pp` Strict, Exact McNemar `p=0.0352`; `+23.9 pp` Util, 95% CI `[+10.8, +37.6]`, bootstrap `p=0.0004`), eliminates privacy leaks (`0.0%`), slashes execution errors to `0.6%`, boosts Bridge information efficiency **3.45×** (`3.62 → 12.49 Util/1kD`, beating 8B's `10.83`), and outperforms Zero-Shot 8B on `CrossOrgTriage L2` (`83.3%` vs `50.0%`) and `SupplyNegotiate L2` (`83.3%` vs `50.0%`).
2. **Text-Only Self-Evolution (`CF-SelfEvo 8B`) Exhibits In-Distribution Gains + OOD Topology Brittleness**:
   - On structured topologies seen during evolution (`Siloed_3Hop + Prewired_Bridge`, N=72), `CF-SelfEvo` lifts Strict Pass by **`+13.9 pp`** (`59.7% → 73.6%`, McNemar `p=0.0129`) and zeros out Bridge privacy leaks (`5.6% → 0.0%`).
   - On the held-out OOD topology (`Flat_Broadcast`, N=36), the same text playbook causes a **`-22.2 pp` regression** (`94.4% → 72.2%`, `p=0.0386`).
3. **Cross-Scale Topology Inversion (`4B` vs `8B`)**:
   - `Qwen3-8B` achieves its highest pass rate under `Flat_Broadcast` (`94.4%`, at 2.5× communication overhead), whereas `Qwen3-4B Base` collapses under `Flat_Broadcast` (`22.2%`, drowned by `217` deliveries/ep — 16.7 pp below `Siloed_3Hop`).
4. **Line-by-Line Forensic Diagnosis Exposes Offline Post-Training Failure Modes**:
   - While `CF-JointLoRA 4B` masters textbook EDF preemption on bilateral contention (`L2`), line-by-line deduction reveals two residual offline-training pathologies: **Polite-Relay Livelock** under `L3` cyclic dependencies and **Bystander Diffusion** under `Flat_Broadcast L1`—directly motivating On-Policy Multi-Agent GRPO / DAgger as next-stage work.

<p align="center">
  <img src="figures/fig17_phase5_cross_domain_forensics.png" width="96%" alt="Held-Out Forensic Execution Timelines"/>
</p>

---

## Repository Structure

```text
DynaContend-Bench/
├── dynacontend_bench/                  # Flagship Phase 5: 3-Domain x 3-Layer x 3-Topology Benchmark
│   ├── core_engine.py                  # Deterministic Fog-of-War engine, Contextual Integrity auditor & reward
│   ├── domains.py                      # 36 scenarios (CloudWarRoom, CrossOrgTriage, SupplyNegotiate; 18 train / 18 test)
│   ├── oracle_and_verify.py            # Decentralized Fog-of-War oracle, 5 mathematical gates & counterfactual forking
│   ├── eval_harness.py                 # Unified vLLM + batched PyTorch/LoRA evaluation harness
│   ├── self_evolution.py               # CF-SelfEvo: counterfactual-guided multi-role playbook evolution
│   ├── joint_lora_train.py             # CF-JointLoRA: pure-PyTorch Joint SFT + Counterfactual-Weighted DPO
│   ├── analyze_and_plot.py             # Exact McNemar, paired bootstrap CI, behavioral taxonomy, JSONL export & figs 14-17
│   ├── test_phase5.py                  # 7 deterministic unit tests
│   ├── results/                        # Curated experiment summaries, evolution history, evolved playbook & train log
│   └── dataset/                        # Reusable JSONL dataset (324 test eps, 13,679 msgs, 324 CFs, 284 train DPO pairs)
├── benchmarks/                         # Phases 1–4 Complete Empirical Foundation
│   ├── phase1_orch_audit/              # 8,875-episode ORCH audit & stratified causal permutation verification
│   ├── phase2_incidentops/             # IncidentOps-Bench (GCEL ledger & 288-ep cross-scale study)
│   ├── phase3_embodied_sync/           # EmbodiedSync-Bench (5 spatial-physical families + 1,050-ep proofs)
│   └── phase4_wildfire_dynamic_org/    # Dynamic Wildfire Org Bench (44 tasks, linter, clean bridge probe v2 & 6-mode deduction)
├── figures/                            # Publication-grade figures (fig1–fig17)
└── docs/                               # Full bilingual reports (Phase 1–3 English report + 01–11 Chinese archival reports)
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Verify All 5 Mathematical Benchmark Gates & Unit Tests (< 1 second, CPU only)
```bash
cd dynacontend_bench
python3 test_phase5.py
python3 oracle_and_verify.py
```
Expected gate verification:
- Decentralized Fog-of-War Bridge Oracle: **72/72 (100.0%)**, 0 privacy leaks
- Siloed 3-Hop Oracle: **30/36 (83.3%)**
- No-Communication Irreducibility Gate (L2/L3): **0/24 (0.0%)**
- Naive Non-Preemptive FIFO Contention Gate (L2/L3): **6/24 (25.0%)** (`0/18` single-specialist)
- Contextual Integrity Privacy Gate (Naive Full-Dump): **16/16 (100.0%) leaks detected**

### 3. Evaluate an OpenAI-Compatible / vLLM Model on Held-Out Test
```bash
python3 eval_harness.py \
  --out-dir runs/exp1_baseline \
  --backend vllm --model qwen3-8b --base-url http://127.0.0.1:8000/v1 \
  --split test --topos Siloed_3Hop Prewired_Bridge_1Hop Flat_Broadcast \
  --seeds 42 137 --workers 8 --tag qwen3_8b_zeroshot
```

### 4. Run Counterfactual-Guided Self-Evolution (`CF-SelfEvo`, Strict Train Split Only)
```bash
python3 self_evolution.py \
  --out-dir runs/exp2_cf_selfevo \
  --base-url http://127.0.0.1:8000/v1 --model qwen3-8b \
  --generations 2 --workers 8
```

### 5. Run Multi-Role Joint LoRA Weight Post-Training (`CF-JointLoRA`, Pure PyTorch, Single 48GB GPU)
```bash
python3 joint_lora_train.py \
  --model-path /path/to/Qwen3-4B \
  --out-dir runs/exp3_cf_joint_lora \
  --train-rollout-dir runs/exp2_cf_selfevo/gen0_train \
  --device cuda:0
```
*(Note: The 64 MB LoRA checkpoint `cf_joint_lora_qwen3_4b.pt` is excluded from Git history via `.gitignore` and can be reproduced in ~37 min on a single RTX A6000 or distributed via GitHub Releases / Hugging Face Hub.)*

### 6. Verify Phase 4 Wildfire Benchmark Unit Tests
```bash
cd benchmarks/phase4_wildfire_dynamic_org
python3 test_migration.py
```

---

## Documentation & Detailed Reports

- **Flagship Phase 5 Full Report (Chinese)**: [`docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md`](docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md)
- **Phase 4 Interface Fixes & Line-by-Line Trajectory Deduction**: [`docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md`](docs/reports_zh/10_phase4_interface_fixes_and_line_by_line_deduction.md)
- **Phases 1–3 Consolidated Research Report (English)**: [`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)
- **Complete Archival Index (Reports 01–11)**: [`docs/reports_zh/README.md`](docs/reports_zh/README.md)

## License

Released under the [MIT License](LICENSE).
