# Phase 4 Dynamic Wildfire Multi-Agent Full-Trace Dataset (`dataset_export`)

A simulator-grounded, multi-layer multi-agent trajectory dataset collected from the deterministic 2D Dynamic Multi-Agent Organization Benchmark (`phase4_dynamic_org_bench/`) using live `Qwen3-8B` (`vllm`, `temperature=0.0`).

Unlike static black-box evaluation logs, every episode exploits deterministic simulator superpowers to record:
1. **Exact Private Epistemic Coverage** (`private_known` per unit vs ground-truth active world state),
2. **Exact Information Novelty per Message** (whether a message carries coordinates or entity IDs previously unknown to at least one recipient),
3. **De-confounded Organizer Commits** (100% identical prompt/schema across fixed vs dynamic arms, separating `attempted_struct_change` from `applied_struct_change`), and
4. **Deterministic Shock-Point Counterfactual Forks** (`clone_state()` forked at exact `t_shock` under 4 partial-oracle interventions: `all_oracle`, `specialist_only`, `evac_subgroup`, `fire_subgroup`).

---

## Files & Row Counts

| File | Rows | Size | Description |
|---|---:|---:|---|
| `episodes.jsonl` | 144 | ~436 KB | Episode-level summary, batch metrics, topology stats, LLM usage, execution error & VoI silence rates, and counterfactual verdict |
| `messages.jsonl` | 37,101 | ~16 MB | Every agent-to-agent message with sender, role, pos, source hyperedge, legal recipients, raw text, extracted external coords, entity mentions, and exact novelty flags |
| `counterfactuals.jsonl` | 144 | ~88 KB | Shock-point deterministic counterfactual fork bundles (~550+ forked continuations) yielding objective causal failure archetypes |
| `org_commits.jsonl` | 1,043 | ~562 KB | Every Organizer decision with `attempted_struct_change`, `applied_struct_change`, overlapping `bridges`, `reason`, per-unit `directives`, and `think_chars` |

## Composition (144 Episodes)

- **Campaign A (`thinking_mode="none"`, 120 episodes)**:
  - **5 Symmetric Arms** (`Fixed_Org_Local`, `Dynamic_Hypergraph_Local`, `Fixed_Org_Ledger`, `Flat_Broadcast_Ledger`, `Dynamic_Hypergraph_Ledger`)
  - **Gold-8 Linted Task Suite** (7 dynamic tasks audited at `Q=5/5, flags=[]` across 5 task families + 1 paired static control `Composite_D0_R1`)
  - **3 Deterministic Seeds**: `[42, 137, 256]`
  - Total parse fails across all 120 episodes (~38,000 LLM calls): **4 (`0.01%`)**
- **Campaign B1 (`thinking_mode="org"`, 16 episodes)**:
  - Organizer-Only CoT (`enable_thinking=True` for slow-cadence Organizer, fast workers) on 4 core dynamic tasks × 4 non-flat arms (`seed=42`).
- **Campaign B2 (`thinking_mode="all"`, 8 episodes)**:
  - Full-Team CoT (`enable_thinking=True` for all agents + Organizer) on 4 core dynamic tasks × 2 ledger arms (`seed=42`), empirically characterizing the real-time synchronous budget-overflow wall.

---

## Schema Reference

### `episodes.jsonl`
- `episode_id`: `"{arm}__{task_id}__s{seed}__{thinking_mode}"`
- `arm`, `task_id`, `family`, `seed`, `model`, `thinking_mode`, `enable_thinking`
- `overall_progress_auc`, `steps_completed`, `evaluation` (`success`, `checks`, `civ_delivered`, `pax_delivered`, `entities_lost`, `active_fires`, `fires_extinguished`, `trees_cut`)
- `batches`: per-batch `batch_size`, `spawn_step`, `delivered`, `lost`, `first_pickup_latency`, `mean_response_latency`, `mean_delivery_latency`, `batch_progress_auc`, `total_carrier_handoffs`
- `topology`: `allow_restructure`, `flat_mode`, `structure_changes`, `attempted_restructures`, `edge_identity_only_changes`, `final_overlapping_members`, `total_messages_sent`, `total_recipient_deliveries`
- `silent_step_rate`, `exec_error_rate`, `llm_usage`
- `counterfactual_attribution`: `archetype`, `shock_step`, `salvageable_at_shock`, `orig_auc`, `forks`

### `messages.jsonl`
- `episode_id`, `arm`, `task_id`, `step`, `sender`, `sender_role`, `sender_pos`, `src_edge`, `recipients`, `text`, `ext_coords`, `ent_mentions`, `novel_recipient_count`, `is_novel`

### `counterfactuals.jsonl`
- `episode_id`, `arm`, `task_id`, `archetype`, `shock_step`, `salvageable_at_shock`, `orig_auc`
- `forks`: `{all_oracle, specialist_only, evac_subgroup, fire_subgroup}` each reporting `{success, auc, lift}` (and `units`, `lost` where applicable)

### `org_commits.jsonl`
- `episode_id`, `arm`, `task_id`, `step`, `attempted_struct_change`, `applied_struct_change`, `bridges`, `reason`, `directives`, `think_chars`

---

## Reproduction Commands

```bash
# 1. Audit all 44 task configs with Task Quality Linter (no LLM needed, ~4.3s)
python3 /data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/task_linter.py

# 2. Run 6 unit tests + 132-episode 3-seed oracle solvability proof (~3.7s)
PYTHONPATH=/data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench \
  python3 -m unittest /data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/test_migration.py -v
python3 /data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/reference_and_verify.py

# 3. Recompute all diagnostics, JSONL exports, and Figures 11-13 (~5s)
python3 /data/gzy/selfevolve/mas_coordination_science/phase4_dynamic_org_bench/diagnostics_and_forensics.py
```
