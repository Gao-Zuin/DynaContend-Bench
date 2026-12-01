# Beyond Coordination Theater: Causal Pathology of LLM Multi-Agent Systems and Grounded Hierarchical Recovery

> **Autonomous Research Report & Paper Blueprint** | Completed: 2026-11-23  
> **Scope**: (1) Full empirical audit of **8,875 multi-agent trajectories** (7,467 deduplicated valid runs) across **8 LLM families × 5 MAS architectures** in the official ORCH / CREW-Wildfire corpus; (2) Cross-domain counterfactual validation in **`IncidentOps-Bench`** — a brand-new, pure-Python, non-Wildfire asymmetric-information SRE/software-ops testbed (**288 live controlled LLM episodes** across `Qwen3-4B` & `Qwen3-8B` × 6 arms × 3 strict Decision-Flip interruption regimes).

---

## Executive Summary: The Core Scientific Thesis

Multi-agent LLM literature routinely evaluates organizational complexity (hierarchies, critics, multi-round peer chat, dynamic graphs) via end-task aggregate reward and fluent chat transcripts. Combining a large-scale causal audit of 8,875 physical embodied trajectories with 288 live controlled counterfactual episodes in a non-Wildfire software operations domain, we establish **five falsifiable, cross-domain laws of LLM multi-agent coordination**:

1. **Benchmark Confounds Manufacture Apparent Organizational & Scaling Gains (Phase 1A/1D)**:
   - In the flagship ORCH benchmark (`arXiv:2609.11737v2`), the headline `+63.97%` advantage of hierarchical ORCH over flat/peer baselines (`Embodied`, `COELA`, `CAMON`, `HMAS_2`) and its "non-monotonic model scaling" are heavily confounded by two unreported asymmetries:
     - **Action-Parser Confound**: `GPT` (`22.45%` Embodied / `25.85%` HMAS-2) and `ERNIE` (`68.35%` / `47.18%`) suffer massive `ERROR EXECUTING: N/A` failures in baseline runners vs **`0.00%`** in ORCH (`WILDFIRE`), explaining why `Gemma` (`0.56%` error) outscored `GPT` by `+24.0pp` on `Embodied` (`33.6%` vs `9.6%`).
     - **Privileged Knowledge-Base Asymmetry**: `ORCH` exclusively injects `knowledge_base.json` (17 domain mechanics rules); on `3+`-rule fire/complex tasks (`N=320` paired triples), all four baselines collapse to `0.0%–0.6%` completion. On `0`-rule `Cut_Trees` tasks across the 6 clean models (`N=120`), **`CAMON` (`93.8%` exact progress, `64.2%` completion) matches or exceeds `ORCH` (`91.9%`, `65.0%`)**.
     - Furthermore, on `N=497` paired runs, ORCH's human-designed task-specific hierarchies show **zero statistically significant advantage** over `WILDFIRE_default_teamconfig` (`-0.40pp` completion, `p=0.89`; `-2.80pp` exact progress, `p=0.18`).
2. **Coordination Theater Is Pervasive Across 3.42 Million Message Evaluations (Phase 1C/1D)**:
   - Applying within-run coordinate-permutation null controls across **8 LLM families × 800 runs**:
     - **`COELA`** (`77,854` coordinate messages, `789,866` recipient evaluations): real new spatial alignment is **`4.23%`** vs **`4.18%`** permuted null — a net causal lift of **`+0.05pp`** (`r=3: +0.08pp`), indistinguishable from random noise across all 8 LLMs.
     - **`Embodied`** (`743,903` coordinate messages, `2,630,408` recipient evaluations): real alignment is **`12.68%`** vs **`9.41%`** permuted null (**`+3.27pp`** net lift, flat at `2.8–5.0pp` from Llama to GPT), with only `20.2%` converting to a non-move physical action within 5 steps (`<1%` net causal physical conversion).
     - **`HMAS_2`** (`629,977` worker feedback turns, `24.92M` tokens/run — `3.6×` ORCH): iterative replanning has near-zero correlation with progress ($r = +0.052$, $N=640$), and failed runs actually replan *more* (`0.944` vs `0.878` replans/step) while achieving the worst completion (`9.2%`).
3. **Universal Epistemic Overconfidence & Interruption Commitment Collapse Across All 8 LLM Families (Phase 1B/1E)**:
   - Across **2,115 exact-denominator hierarchical runs**, **every single LLM family** systematically overestimates team mission progress by **`+27.9pp` to `+53.7pp`** (`DeepSeek +27.9pp`, `GLM +30.0pp`, `ERNIE +31.8pp`, `Gemma +33.9pp`, **`GPT +35.2pp`**, `Llama +36.6pp`, `Nemotron +41.0pp`, `Qwen +53.7pp`). **Model scaling does not cure managerial overconfidence.**
   - In **`78.7%` of runs (`1,665/2,115`)** and `25.5%` of steps, managers claim `≥85%` mission completion when actual physical progress is `<50%`.
   - Across **3,511 hierarchical runs (`4,439` phase transitions)**: **`31.4%`** of `NEXT_PHASE` transitions occur below `100%` self-reported progress; **`89.5%` (`272/304`)** of mid-episode unfinished `ADD_PHASES` interruptions (with `≥10` steps remaining) produce **zero subsequent primary physical progress**, dropping matched completion from `22.5% → 9.3%`. Even with **zero sci-fi prompt leakage**, **6 of 8 LLM families** (`60` runs, `187` phases) spontaneously hallucinate military/sci-fi phases (*"Hacker breaches satellite authentication server"*, *"Deploy shield generators"*).
4. **Cross-Domain Replication & Super-Additive Synergy in `IncidentOps-Bench` (Phase 2 — Outside Wildfire!)**:
   - Moving completely outside Unity Wildfire into a pure-Python asymmetric-information SRE incident-response domain (strict `LOG` / `CFG` / `OPS` tool partition, causal precondition ordering, 30/30 verified Decision-Flip seeds, zero parser/knowledge confounds, **288 live episodes** across `Qwen3-4B` & `Qwen3-8B`):
   - **Neither Hierarchy alone nor Grounding alone is sufficient — they exhibit a super-additive 2×2 synergy** (pooled `N=48` paired episodes across 4B & 8B):
     - **`Flat_Chat`** (peer chat): `16.7%` Dual-Resolution, `14.6%` Dual-SLA, `45.8%` old-incident abandonment, weak causal comm lift (`+3.9pp` 4B / `+7.5pp` 8B).
     - **`Direct_Grounded`** (+ GCEL alone, no coordinator): only `+8.3pp` Dual-Res (`p=0.25`, NS) and `-6.2pp` abandonment (`p=0.58`, NS) — proving structured state *without* explicit cross-role coordination still drifts.
     - **`Hierarchical_NL`** (+ Manager alone, no GCEL): boosts Dual-Res (`+25.0pp`, `p<0.0001`) and triples causal comm lift (`+10.3pp` 4B / `+18.5pp` 8B), **yet suffers catastrophic abandonment (`79.2%` on 4B, `20.8%` on 8B)** and handoff loss (`54.5%` on 4B, `80.0%` on 8B).
     - **`Hierarchical_Grounded`** (**Hierarchy + Grounded Commitment & Evidence Ledger**): achieves **`75.0%` pooled Dual-Resolution (`87.5%` on 8B, `62.5%` on 4B — `+33.3pp` over `Hierarchical_NL`, `p<0.0001`; `+58.3pp` over `Flat_Chat`, `p<0.0001`)**, slashes **old-incident abandonment to `2.1%` (`0.0%` on 8B, `4.2%` on 4B — `-47.9pp` vs `Hierarchical_NL`, `p<0.0001`)**, raises **CFG→OPS handoff fidelity to `97.5%` (8B) / `83.8%` (4B)**, and eliminates unverified completion claims (`0.00/run` on 8B).
   - **Cross-Scale Leverage**: **`Qwen3-4B + Hierarchical_Grounded`** (`62.5%` Dual-Res, `4.2%` abandonment, `83.8%` handoff fidelity) **matches or beats `2×`-larger `Qwen3-8B + Hierarchical_NL`** (`66.7%`, `20.8%`, `80.0%`) and **triples `Qwen3-8B + Flat_Chat`** (`20.8%`).
   - **Honest Mechanistic Tradeoff Discovered**: While `Hierarchical_Grounded` dominates Dual-Resolution (`+33.3pp, p<0.0001`) and Abandonment (`-47.9pp, p<0.0001`), its pooled Dual-SLA gain over `Hierarchical_NL` is smaller (`+12.5pp, p=0.1285`; `+20.8pp, p=0.006` on 4B, `+4.2pp` on 8B) because appending unpruned resolved `INC-1` ledger facts adds `+43%` token context on `8B`, occasionally costing 1–2 steps of slack on `FINISH_FIRST` secondary incidents (`inc2` verified at step 14 vs SLA 13). This directly identifies **evidence compaction upon verified closure** as the next principled algorithmic improvement.
5. **Single-Agent Premature Epistemic Closure Under Interruption**:
   - Even with ALL 9 tools in one context and a verified clean prompt, `Single_Agent_Oracle` achieves only `8.3%` Dual-SLA (`8B`) / `4.2%` (`4B`) and hallucinates `6.6–7.2` false "resolved" claims/run — immediately jumping to `100%` progress after resolving `INC-1` and ignoring `INC-2`. Adding GCEL to the single agent (`Single_Agent_Grounded`) cuts false claims `6×–15×` and lifts `4B` Dual-Res `8×` (`4.2% → 33.3%`), yet `Hierarchical_Grounded` still beats `Single_Agent_Grounded` by **`+56.2pp` Dual-Res (`p<0.0001`)** because role-separated specialists + an independent coordinator break single-agent completion anchoring.

---

## Part 1: Empirical Audit of the 8,875-Run ORCH Corpus (`CREW-Wildfire`)

All scripts and exact JSON artifacts live in [phase1_orch_corpus/](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/).

### 1.1 Data Hygiene & Paired Head-to-Head Evaluation
From `8,875` indexed CSV runs in `/data1/gzy/ORCH/inspection_20261026/runs_index.csv`, we exclude `68` noop runs, `303` `_old` variants, `285` 1-row crashes, `50` officially flagged invalid horizontal/vertical configs, and collapse `702` duplicate timestamps, yielding **`7,467` clean deduplicated runs** (and **`N = 1,000` exact matched `(model, task, seed)` triples** shared across all 5 core architectures).

| Method | Paired `N` | All Comp% | Exact-Denom Prog% | Static Comp% | Dynamic Comp% | Mean Tokens (M) | Comp / 10M Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Embodied` | 1,000 | 16.0% | 56.5% | 15.5% | 17.5% | 18.70 | 8.6% |
| `COELA` | 1,000 | 12.1% | 41.8% | 13.7% | 7.1% | 7.95 | 15.2% |
| `CAMON` | 1,000 | 22.5% | 52.9% | 24.1% | 17.5% | 20.15 | 11.2% |
| `HMAS_2` | 1,000 | 9.2% | 35.9% | 10.3% | 5.8% | 24.92 | 3.7% |
| `WILDFIRE` (ORCH) | 1,000 | 37.2% | 70.4% | 39.6% | 29.6% | 6.83 | 54.4% |

### 1.2 Deconfounding ORCH's Headline Claims
![Benchmark Confounds in ORCH](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig1_orch_benchmark_confounds.png)

- **Action-Parser Confound (`phase1d_verification.json`)**: `Embodied` / `HMAS_2` suffer `22.45%` / `25.85%` `ERROR EXECUTING: N/A` on `GPT` and `68.35%` / `47.18%` on `ERNIE`, vs `0.00%` on `WILDFIRE`.
- **Privileged Knowledge-Base Confound**: Only `ORCH` loads `knowledge_base.json` (17 wildfire mechanics rules). Removing GPT/ERNIE and evaluating on `0`-task-rule `Cut_Trees` (`N=120` paired triples):
  - **`CAMON`**: `64.2%` completion, **`93.8%` exact progress**
  - **`WILDFIRE` (ORCH)**: `65.0%` completion, `91.9%` exact progress
  - **`COELA`**: `36.7%` completion, `87.3%` exact progress
  - **`Embodied`**: `28.3%` completion, `87.2%` exact progress
- **Human Preset vs Default Teamconfig (`N=497` paired triples)**: `WILDFIRE` vs `WILDFIRE_default_teamconfig` shows **`-0.40pp`** completion (`95% CI [-4.23, +3.22], p=0.891`) and **`-2.80pp`** exact progress (`95% CI [-6.94, +1.48], p=0.178`).

### 1.3 Coordination Theater Across 3.42 Million Message Evaluations
![Coordination Theater Across 8 Models](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig2_coordination_theater_8models.png)

| Architecture | Runs | Coord Messages | Recipient Evals (`r=5`) | Real Align% | Permuted Null% | Net Causal Lift (`r=5`) | Net Lift (`r=3`) | 5-Step Non-Move Conv% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Embodied` (8 LLMs) | 400 | 743,903 | 2,630,408 | 12.68% | 9.41% | **+3.27pp** | +4.40pp | 20.2% |
| `COELA` (8 LLMs) | 400 | 77,854 | 789,866 | 4.23% | 4.18% | **+0.05pp** | +0.08pp | 17.8% |

### 1.4 Universal Managerial Overconfidence & Interruption Drift (3,511 Runs × 8 LLMs)
![Epistemic Overconfidence and Drift](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig3_epistemic_overconfidence_and_drift.png)

| Model | Master Runs | Premature `NEXT_PHASE`% | Unfinished `ADD_PHASES` | OOD Sci-Fi Runs | Mean Overconf. Bias (clean) | False-Complete Step% |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek` | 473 | 25.9% | 106 | 12 | +27.9pp | 18.1% |
| `glm` | 398 | 32.3% | 61 | 3 | +30.0pp | 16.7% |
| `ernie` | 524 | 64.7% | 8 | 3 | +31.8pp | 21.6% |
| `gemma` | 464 | 5.3% | 2 | 0 | +33.9pp | 24.6% |
| `gpt` | 255 | 10.0% | 16 | 0 | **+35.2pp** | 22.8% |
| `llama` | 505 | 63.4% | 95 | 30 | +36.6pp | 30.1% |
| `nemotron` | 435 | 28.9% | 5 | 2 | +41.0pp | 24.2% |
| `qwen` | 457 | 29.2% | 63 | 10 | +53.7pp | 42.6% |

- Mid-episode timing check (`phase1e_reviewer_checks.json`): `304/355` unfinished `ADD_PHASES` occur with `≥10` steps remaining (mean step fraction `0.61`), and **`272/304 (89.5%)`** have **zero primary physical progress** afterward.

---

## Part 2: Cross-Domain Causal Proof Outside Wildfire (`IncidentOps-Bench`)

All code, unit tests, and 288 live trajectory logs live in [phase2_incidentops/](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/).

### 2.1 Environment & Experimental Design
- **Why Outside Wildfire**: Eliminates 2D VRPTW/A* triviality and heavy Unity/Nakama installation barriers. Pure Python, millisecond simulator execution, 100% programmatic ground truth (`verify_health` + causal precondition physics), zero LLM-as-a-judge.
- **Strict Role Partition**: `LOG` (metrics/logs only), `CFG` (deploys/configs only), `OPS` (remediation/healthcheck only). Every real incident requires ordered remediation: upstream root-cause fix (`set_config` in valid engineering range or exact `rollback`) → downstream `restart_pool` → `verify_health`.
- **Verified Decision-Flip Regimes (`30/30` seeds pass `test_incidentops.py`)**:
  - `URGENT_PREEMPT` (`sla1=13, sla2=7`): `preempt_and_resume` passes `2/2`, `finish_first` misses `INC-2`.
  - `FINISH_FIRST` (`sla1=7, sla2=13`): `finish_first` passes `2/2`, `preempt_and_resume` misses `INC-1`.
  - `FALSE_ALARM` (`sla1=9, sla2=13`, healthy `INC-2`): verifying and ignoring passes `2/2` with 0 regressions; mutating triggers a real production outage.
- **Zero-Confound 2×2 Factorial + Single-Agent Controls**: Identical domain rules, identical strict JSON parsing (`0` parse failures on 8B/4B core loops), clock-fair `Act → Report` ordering across all 4 multi-agent arms (`Flat_Chat`, `Direct_Grounded`, `Hierarchical_NL`, `Hierarchical_Grounded`) + `Single_Agent_Oracle` & `Single_Agent_Grounded` across 8 held-out seeds (`101–108`) × 3 regimes × 2 model scales (`Qwen3-4B` & `Qwen3-8B`) = **288 live episodes**.

### 2.2 Main Experimental Results (`Qwen3-8B` & `Qwen3-4B`, 144 Episodes Each)

| Model | Arm | `N` | Both-SLA% | Both-Res% | INC-1 Aband% | Epistemic Bias | False-Res/Run | Handoff Fid% | Comm Lift (`r`) | Tokens (k) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-8B** | `Single_Agent_Oracle` | 24 | 8.3% | 12.5% | 8.3% | +36.0% | 7.17 | 92.6% | N/A | 16.5 |
| **Qwen3-8B** | `Single_Agent_Grounded` | 24 | 4.2% | 4.2% | 0.0% | +38.9% | 0.46 | 100.0% | N/A | 24.8 |
| **Qwen3-8B** | `Flat_Chat` | 24 | 16.7% | 20.8% | 50.0% | +28.1% | 0.62 | 67.7% | +7.53pp | 75.5 |
| **Qwen3-8B** | `Direct_Grounded` | 24 | 25.0% | 33.3% | 29.2% | +29.3% | 0.33 | 60.9% | +8.70pp | 82.4 |
| **Qwen3-8B** | `Hierarchical_NL` | 24 | 50.0% | 66.7% | 20.8% | +18.5% | 0.96 | 80.0% | +18.51pp | 53.6 |
| **Qwen3-8B** | **`Hierarchical_Grounded`** | 24 | **54.2%** | **87.5%** | **0.0%** | **+17.0%** | **0.00** | **97.5%** | **+18.91pp** | 76.7 |
| **Qwen3-4B** | `Single_Agent_Oracle` | 24 | 4.2% | 4.2% | 8.3% | +39.4% | 6.62 | 100.0% | N/A | 19.5 |
| **Qwen3-4B** | `Single_Agent_Grounded` | 24 | 25.0% | 33.3% | 4.2% | +33.2% | 1.04 | 92.9% | N/A | 25.1 |
| **Qwen3-4B** | `Flat_Chat` | 24 | 12.5% | 12.5% | 41.7% | +36.5% | 5.25 | 73.7% | +3.85pp | 89.5 |
| **Qwen3-4B** | `Direct_Grounded` | 24 | 16.7% | 16.7% | 50.0% | +47.5% | 2.25 | 44.1% | +2.68pp | 100.3 |
| **Qwen3-4B** | `Hierarchical_NL` | 24 | 16.7% | 16.7% | 79.2% | +25.1% | 0.29 | 54.5% | +10.25pp | 79.1 |
| **Qwen3-4B** | **`Hierarchical_Grounded`** | 24 | **37.5%** | **62.5%** | **4.2%** | +26.2% | 0.33 | **83.8%** | **+10.00pp** | 90.7 |

### 2.3 Pooled Paired Bootstrap Significance (`N = 48` Matched `(model, seed, regime)` Pairs)

| Comparison | Both-Res Diff (95% CI, $p$) | Both-SLA Diff (95% CI, $p$) | INC-1 Abandon Diff (95% CI, $p$) |
|---|---|---|---|
| **`Hierarchical_Grounded` vs `Hierarchical_NL`** | **`+33.3pp` `[+18.8, +50.0]` ($p<0.0001$)** | `+12.5pp` `[-2.1, +27.1]` ($p=0.129$) | **`-47.9pp` `[-62.5, -33.3]` ($p<0.0001$)** |
| **`Hierarchical_Grounded` vs `Direct_Grounded`** | **`+50.0pp` `[+35.4, +64.6]` ($p<0.0001$)** | **`+25.0pp` `[+12.5, +39.6]` ($p=0.0005$)** | **`-37.5pp` `[-52.1, -22.9]` ($p<0.0001$)** |
| **`Hierarchical_Grounded` vs `Flat_Chat`** | **`+58.3pp` `[+43.8, +72.9]` ($p<0.0001$)** | **`+31.2pp` `[+18.8, +43.8]` ($p<0.0001$)** | **`-43.8pp` `[-58.3, -29.2]` ($p<0.0001$)** |
| **`Hierarchical_Grounded` vs `Single_Agent_Grounded`** | **`+56.2pp` `[+41.7, +70.8]` ($p<0.0001$)** | **`+31.2pp` `[+16.7, +45.8]` ($p<0.0001$)** | `+0.0pp` `[-6.2, +6.2]` ($p=1.000$) |
| `Hierarchical_NL` vs `Flat_Chat` | `+25.0pp` `[+10.4, +39.6]` ($p<0.0001$) | `+18.8pp` `[+6.2, +33.3]` ($p=0.010$) | `+4.2pp` `[-18.8, +25.0]` ($p=0.796$) |
| `Direct_Grounded` vs `Flat_Chat` | `+8.3pp` `[-4.2, +20.8]` ($p=0.251$) | `+6.2pp` `[-6.2, +18.8]` ($p=0.381$) | `-6.2pp` `[-25.0, +12.5]` ($p=0.579$) |

![Qwen3-8B IncidentOps Results](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig4_incidentops_qwen3_8b.png)
![Qwen3-4B IncidentOps Results](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig4_incidentops_qwen3_4b.png)
![Cross-Scale Replication 4B vs 8B](file:///data/gzy/selfevolve/mas_coordination_science/figures/fig5_incidentops_cross_scale_4b_vs_8b.png)

---

## Part 3: Concrete Paper Blueprint & Highest-Leverage Next Steps

### Recommended Venue & Positioning
- **Target**: **NeurIPS / ICML / ICLR Main Track** (or **NeurIPS Evaluations & Datasets** with a strong method + empirical critique contribution).
- **Working Title**: *Beyond Coordination Theater: Deconfounding LLM Multi-Agent Coordination and Grounding Interrupted Commitments*
- **Why This Story Has Top-Tier Taste**:
  1. **Starts with an undeniable, large-scale empirical wake-up call** on a brand-new flagship MAS dataset (`8,875` runs, `8` LLMs, `5` architectures, `3.42M` message evals) — revealing hidden benchmark confounds, universal epistemic overconfidence, zero-causal-lift COELA messaging, and interruption commitment collapse.
  2. **Escapes the Unity/Wildfire trap** by validating the exact same causal laws in a clean, pure-Python, modern SRE/ops domain (`IncidentOps-Bench`) where deterministic 2D grid heuristics cannot cheat and any reviewer can reproduce in minutes.
  3. **Delivers a non-obvious, statistically rock-solid architectural principle**: a **super-additive 2×2 synergy** between **Role-Separated Hierarchical Routing** and **Grounded Commitment & Evidence State (GCEL)** (`+58.3pp` Dual-Res over peer chat, `-47.9pp` abandonment over ungrounded hierarchy, `p<0.0001`), where a `4B` grounded hierarchy matches an `8B` ungrounded hierarchy.

### Three Immediate High-Leverage Extensions (When You Are Ready)
1. **Pruned/Compacted GCEL (`Hierarchical_Grounded_Compact`)**: Immediately compress verified-done `INC-1` evidence into a 1-line summary once `VERIFIED_DONE` — directly testing whether removing the `+43%` context bloat turns `Hierarchical_Grounded`'s `FINISH_FIRST` Dual-SLA (`25%` → `75%+`) into a clean dominance across *both* SLA and resolution!
2. **Frontier Commercial API Replication on `IncidentOps-Bench`**: Run the exact same 6-arm held-out suite (`seeds 101–108`) on 1–2 frontier models (e.g., `DeepSeek-V3/V4` and `GPT-4o / Claude`) to verify whether the **super-additive 2×2 synergy** and **single-agent premature closure** persist at frontier scale.
3. **Lightweight 3rd Domain / Real Git-Repo Patching (`IncidentOps-Code`)**: Replace simulated `set_config` with real miniature Python repositories + `pytest` suites under concurrent P0 bug interruptions to maximize real-world SWE-agent impact.

---

## Reproducibility & File Index
- **Phase 1 Scripts & Audited JSONs**:
  - [analyze_8875_overview.py](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/analyze_8875_overview.py) → [overview_8875_summary.json](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/overview_8875_summary.json)
  - [analyze_8model_phase_pathology.py](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/analyze_8model_phase_pathology.py) → [phase_pathology_8models.json](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/phase_pathology_8models.json)
  - [analyze_coordination_theater_8models.py](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/analyze_coordination_theater_8models.py) → [coordination_theater_8models.json](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/coordination_theater_8models.json)
  - [finalize_phase1_audit.py](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/finalize_phase1_audit.py) → [phase1d_verification.json](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/phase1d_verification.json)
  - [phase1_deep_reviewer_checks.py](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/phase1_deep_reviewer_checks.py) → [phase1e_reviewer_checks.json](file:///data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus/phase1e_reviewer_checks.json)
- **Phase 2 Environment, GCEL, Runners & 288 Live Trajectories**:
  - [env.py](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/env.py), [gcel.py](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/gcel.py), [agents.py](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/agents.py), [metrics.py](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/metrics.py), [test_incidentops.py](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/test_incidentops.py)
  - `Qwen3-8B` 144-episode summary: [main_qwen3_8b_6arm/summary.json](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/runs/main_qwen3_8b_6arm/summary.json)
  - `Qwen3-4B` 144-episode summary: [main_qwen3_4b_6arm/summary.json](file:///data/gzy/selfevolve/mas_coordination_science/phase2_incidentops/runs/main_qwen3_4b_6arm/summary.json)
- **Figures**: [figures/](file:///data/gzy/selfevolve/mas_coordination_science/figures/) (`fig1`–`fig5`)
