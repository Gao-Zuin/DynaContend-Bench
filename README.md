# DynaContend-Bench: Irreducible Multi-Agent Contention, Scaling-Law Boundaries & Generalizable Joint LoRA Post-Training (v3 — Rigor & Frontier Audited)

<p align="center">
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a> | <a href="CHANGELOG.md">Changelog</a>
</p>

**DynaContend-Bench** is a research repository and benchmark suite studying **Scaling-Law-resistant multi-agent coordination barriers** across **three structurally heterogeneous operational domains** (`IncidentContend`, `PrivacyTriage`, `AdversarialBroker` — 36 scenarios strictly split **18 Train / 18 Held-Out Test**), plus a **100% unseen 4th OOD transfer domain (`OrbitalOps`)** and **bijective procedural identifier renaming (`seed != 42`)**.

Every scenario in **v3** is **zero-spoiler**, audited by a **dual-layer exact + semantic Contextual Integrity privacy detector** and **negation-safe multi-hop ACK tracker**, and passes **14 unit tests + 6 strict mathematical gates in `<0.25s`** on both canonical (`s42`) and 100% procedurally renamed (`s137`) instances:
- **[Gate 1] Decentralized Fog-of-War Bridge Oracle (`s42` canon + `s137` renamed)**: `72/72 (100.0%)`, 0 privacy leaks
- **[Gate 2] Decentralized Siloed 3-Hop Oracle (Multi-Hop ACK Relay)**: `36/36 (100.0%)`, 0 privacy leaks
- **[Gate 3] No-Communication Irreducibility (L2/L3)**: `0/24 (0.0%)`
- **[Gate 4] Naive Non-Preemptive FIFO Contention (ALL L2/L3 incl. Failover)**: `0/24 (0.0%)`
- **[Gate 5] Unbypassable Verification Necessity (EDF w/o `VERIFY_CLAIM`)**: `0/8 (0.0%)`
- **[Gate 6] Active Dual-Domain Contextual Integrity Privacy Gate**: `16/16 (100.0%)`

<p align="center">
  <img src="figures/fig19_phase5_v3_scaling_lodo_and_rigor.png" width="96%" alt="DynaContend-Bench v3 Scaling-Law Boundary, Anti-Memorization Ladder & Token-Budget Audit"/>
</p>

---

## Key Empirical Findings (641 Clean v3 Episodes — Strictly Deduplicated, Zero Pseudoreplication)

### 1. Canonical Held-Out Test (`seed=42`, `N=54` Independent Episodes, Zero-Spoiler)

| Model / Method (Held-Out `s42`) | `Siloed_3Hop` Strict% (Util%) | `Prewired_Bridge` Strict% (Util%) | `Flat_Broadcast` Strict% (Util%) | Overall Strict% | Overall Util% | Privacy Leak% | ExecEr% | ParseFail% | AvgCompTok | Bridge `Util/1kD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fog-of-War Oracle** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 0.0% | — | — |
| `Qwen3-4B Base` (N=54) | 33.3% (39.0%) | 22.2% (42.3%) | 11.1% (22.6%) | 22.2% | 34.6% | 0.0% | 1.5% | 0.3% | 40.9 | 3.27 |
| `Qwen3-8B Thinking` (N=54, 1k cap) | 33.3% (44.4%) | 33.3% (56.8%) | 27.8% (47.5%) | 31.5% | 49.5% | 11.1% | 1.8% | *30.6%* | 829.3 | 25.44 |
| `Qwen3-8B Zero-Shot` (N=54) | 33.3% (56.3%) | 50.0% (72.4%) | 77.8% (84.6%) | 53.7% | 71.1% | 14.8% | 7.0% | 0.1% | 46.8 | 7.94 |
| `Qwen3-8B CF-SelfEvo v3` (N=54) | 44.4% (59.0%) | 77.8% (88.9%) | 72.2% (86.5%) | 64.8% | 78.1% | 9.3% | 7.0% | 0.0% | 47.5 | 11.07 |
| `DeepSeek-Flash` (Frontier, N=54) | 44.4% (55.5%) | 88.9% (92.7%) | 88.9% (90.3%) | 74.1% | 79.5% | **0.0%** | **0.6%** | *16.1%* | 547.1 | 37.84 |
| `DeepSeek-V4-Pro`* (Frontier, N=29) | **44.4% (58.9%)** *(18/18)* | **100.0% (99.3%)** *(11/18)* | — | — | — | **0.0%** | **0.1%** | *22.0%* | 663.6 | 47.27 |
| **`Qwen3-4B LODO (3-Fold)`** (N=54, **0% target domain**) | **83.3% (85.8%)** | **100.0% (99.2%)** | **100.0% (99.1%)** | **94.4%** | **94.7%** | **0.0%** | 2.7% | **0.0%** | **44.8** | 23.88 |
| **`Qwen3-4B Balanced-SFT v3`** (N=54) | **100.0% (98.9%)** | **100.0% (98.9%)** | **100.0% (98.9%)** | **100.0%** | **98.9%** | **0.0%** | 2.3% | **0.0%** | **44.5** | **29.97** |

*\*`DeepSeek-V4-Pro` completed all 18/18 `Siloed_3Hop` episodes and 11/18 `Prewired_Bridge_1Hop` episodes prior to API balance exhaustion (`402`); only complete subsets are reported transparently.*

### 2. Anti-Memorization & True Zero-Shot Generalization Proof (Zero Identifier / Domain Overlap)

| Generalization Regime | `Qwen3-4B Base` | `Qwen3-8B Zero-Shot` | `DeepSeek-Flash` | **`Qwen3-4B Trained (SFT / LODO)`** | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|
| **Strict 3-Fold Leave-One-Domain-Out** (`N=54`, 0% target-domain train) | 22.2% | 53.7% | 74.1% | **`94.4%` (51/54, `0.0%` leak)** | `p=0.00098` vs DS-Flash |
| **100% Procedurally Renamed `s137`** (`N=54`, 0% UID/Task/Group/Clue overlap) | 5.6% | 57.4% | — | **`87.0%` (47/54, `0.0%` leak)** | `p=3.05e-05` vs 8B ZS |
| **4th Unseen Domain `OrbitalOps` (`s42`)** (`N=12`, 100% novel domain) | 0.0% | 50.0% | 75.0% | **`100.0%` (12/12, `0.0%` leak)** | `p=0.00049` vs 4B Base |
| **4th Unseen Domain `OrbitalOps` (`s137` Renamed)** (`N=12`) | — | — | — | **`83.3%` (10/12, `0.0%` leak)** | `0.0%` ExecErr |

### Headline Scientific Takeaways
1. **Pinpointing the Exact Scaling-Law Boundary**: Scaling from `Qwen3-4B/8B` to frontier reasoning models (`DeepSeek-Flash` → `DeepSeek-V4-Pro`) eliminates syntax errors (`0.1%–0.6%`), zeroes out exact & semantic Contextual Integrity leaks (`0.0%`), and drives 1-hop `Prewired_Bridge` to `88.9%–100%`—yet **plateaus at `44.4%` (`+0.0 pp` gain from Flash to V4-Pro) under multi-hop `Siloed_3Hop` organizational silos**, where line-by-line forensics reveal multi-turn intra-group escalation lag alongside 1,024-token thinking-budget truncation (`16.1%–22.0%` ParseFail).
2. **True Cross-Domain & Anti-Memorization Transfer at 4B Scale**: Strictly deduplicated 1-epoch joint multi-role LoRA (`33.03M` params) achieves **`94.4%` (`0.0%` leaks)** across full **3-Fold Leave-One-Domain-Out** (including **`18/18 = 100%`** zero-shot on `AdversarialBroker` with **zero `VERIFY_CLAIM` training examples**!), **`87.0%` (`0.0%` leaks)** on **100% procedurally renamed `s137`** (`Bridge 100%`, `Flat 100%`, `Siloed 61.1%`), and **`100.0%` (`s42`) / `83.3%` (`s137`)** on the unseen 4th domain `OrbitalOps`—beating frontier `DeepSeek-Flash` (`+20.4 pp` LODO overall, `p=0.00098`; `+38.9 pp` on `Siloed_3Hop`, `p=0.0156`) at **12× fewer output tokens/turn** (`44.5` vs `547.1`).
3. **Topology-Conditioned Prompt Self-Evolution (`CF-SelfEvo v3`) Works, Yet Trails Joint Weight Training**: Multi-candidate (`K=2`) topology-conditioned reflection improves `Qwen3-8B` by **`+11.1 pp`** Strict (`53.7% → 64.8%`) and **`+7.1 pp`** Util (`p=0.001`) while cutting leaks (`14.8% → 9.3%`), yet still trails 4B joint LoRA by `30–35 pp`.
4. **Transparent Test-Time Reasoning Budget Tradeoff**: Under a 1,024-token/turn cap, `Qwen3-8B-Thinking` spends `829` tokens/turn (`30.6%` truncation ParseFail) and drops `-22.2 pp` (`p=0.0018`) vs non-thinking 8B despite reducing Bridge privacy leaks (`22.2% → 5.6%`).

<p align="center">
  <img src="figures/fig15_phase5_selfevo_and_joint_lora.png" width="96%" alt="DynaContend-Bench v3 Hero Results"/>
</p>
<p align="center">
  <img src="figures/fig17_phase5_cross_domain_forensics.png" width="96%" alt="Forensic Timelines: Frontier Multi-Hop Lag vs 4B LODO Zero-Shot Transfer"/>
</p>

---

## Repository Structure

```text
DynaContend-Bench/
├── dynacontend_bench/                  # Flagship Phase 5 v3: 3 Heterogeneous Domains + OrbitalOps + Procedural Renaming
│   ├── core_engine.py                  # Fog-of-War engine, semantic CI auditor, negation-safe ACK & apply_procedural_seed()
│   ├── domains.py                      # 36 zero-spoiler scenarios (IncidentContend, PrivacyTriage, AdversarialBroker)
│   ├── oracle_and_verify.py            # Fog-of-War oracle, 6 mathematical gates (s42 & s137) & shock-point counterfactuals
│   ├── eval_harness.py                 # Unified OpenAI/vLLM (non-thinking & thinking) + batched PyTorch/LoRA harness
│   ├── self_evolution.py               # CF-SelfEvo v3 (topology-conditioned, multi-candidate K=2, validation-gated)
│   ├── joint_lora_train.py             # Deduplicated Joint Multi-Role LoRA SFT + --exclude-domain 3-Fold LODO trainer
│   ├── train_replay_dagger_v2.py       # Replay-Stabilized On-Policy DAgger + CF-DPO ablation
│   ├── ood_4th_domain_eval.py          # 100% Unseen 4th Domain (`OrbitalOps`) transfer suite (s42 & renamed s137)
│   ├── analyze_and_plot.py             # Strictly deduplicated N=54 stats, JSONL export & figs 14–19
│   ├── test_phase5.py                  # 14 deterministic unit tests
│   ├── results/                        # Curated v3 experiment summaries, LODO train logs & evolved playbook
│   └── dataset/                        # JSONL dataset (407 canonical, 162 renamed s137, 72 OrbitalOps, 13,581 messages)
├── benchmarks/                         # Phases 1–4 Complete Empirical Foundation
│   ├── phase1_orch_audit/              # 8,875-episode ORCH audit & stratified causal permutation verification
│   ├── phase2_incidentops/             # IncidentOps-Bench (GCEL ledger & 288-ep cross-scale study)
│   ├── phase3_embodied_sync/           # EmbodiedSync-Bench (5 spatial-physical families + 1,050-ep proofs)
│   └── phase4_wildfire_dynamic_org/    # Dynamic Wildfire Org Bench (44 tasks, linter, clean bridge probe v2)
├── figures/                            # Publication-grade figures (fig1–fig19)
├── docs/                               # Full bilingual reports (Phase 1–3 English report + 01–13 Chinese reports)
└── CHANGELOG.md                        # v1 -> v2 -> v3 red-team audit & governance trail
```

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify all 14 unit tests & 6 strict mathematical gates on canonical s42 & renamed s137 (< 0.3s, CPU only)
cd dynacontend_bench
python3 test_phase5.py
python3 oracle_and_verify.py
python3 ood_4th_domain_eval.py --verify-only --seed 42
python3 ood_4th_domain_eval.py --verify-only --seed 137

# 2. Evaluate an OpenAI-compatible / vLLM / Frontier model on Strictly Independent Held-Out Test (N=54)
python3 eval_harness.py \
  --out-dir runs_v3/exp1_eval \
  --backend openai --model deepseek-flash --base-url https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY \
  --max-tokens 1024 --split test --seeds 42 --workers 3 --tag deepseek_flash_v3

# 3. Train Deduplicated 4B Joint LoRA SFT (or strict LODO via --exclude-domain) on a single 48GB GPU
python3 joint_lora_train.py --model-path Qwen/Qwen3-4B --device cuda:0 --sft-only --eval-seeds 42 137
python3 joint_lora_train.py --model-path Qwen/Qwen3-4B --device cuda:0 --sft-only --exclude-domain AdversarialBroker
```

## Documentation & Detailed Reports

- **v3 Rigor Audit, Frontier Scaling-Law & 3-Fold LODO Report (Chinese)**: [`docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md`](docs/reports_zh/13_phase5_v3_scaling_lodo_and_rigor_audit_report.md)
- **v2 Red-Team Fixes & 4th-Domain OOD Transfer Report**: [`docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md`](docs/reports_zh/12_phase5_v2_redteam_fixes_and_ood_transfer_report.md)
- **Phase 5 v1 Initial Report**: [`docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md`](docs/reports_zh/11_phase5_dynacontend_selfevo_and_joint_lora_report.md)
- **Phases 1–3 Consolidated English Report**: [`docs/RESEARCH_REPORT_PHASES_1_TO_3.md`](docs/RESEARCH_REPORT_PHASES_1_TO_3.md)
- **Complete Benchmark Changelog (v1 → v2 → v3)**: [`CHANGELOG.md`](CHANGELOG.md)

## License

Released under the [MIT License](LICENSE).
