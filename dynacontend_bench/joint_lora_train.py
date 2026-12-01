#!/usr/bin/env python3
"""CF-JointLoRA v2 + On-Policy DAgger: Counterfactual-Credit Multi-Role Joint Weight Post-Training (Pure PyTorch LoRA on Qwen3-4B).

v2 Red-Team Upgrades (STRICTLY 18 TRAIN SCENARIOS — ZERO TEST DATA LEAKAGE!):
  1. Stage 1 — Balanced Joint Multi-Role SFT (1 epoch, cosine LR, dropout=0.1):
     - Up-weights post-ACK task-resumption steps, VERIFY_CLAIM deception traps, and L3 dependency-unblocking steps
       while down-sampling trivial idle WAITs (cures v1 Post-ACK Shortcut WAIT & Bystander Diffusion!).
  2. Stage 2 — ON-POLICY DAgger + Counterfactual-Weighted DPO (RPO-anchored):
     - Rolls out the Stage-1 LoRA policy ON THE 18 TRAIN SCENARIOS (3 topologies) to harvest its OWN real failure states
       (Polite-Relay Livelocks, Post-ACK Stalls, Verify Skips, Privacy Leaks).
     - Pairs each on-policy mistake with the exact Fog-of-War optimal step, weighted by shock-point counterfactual lift,
       and optimizes `w * (-logsigmoid(margin)) + 0.15 * NLL(chosen)`.
  3. Logs fine-grained step-level loss curves (SFT + On-Policy CF-DPO) to `train_log.json` for direct plotting.
  4. Evaluates Base Qwen3-4B vs CF-JointLoRA v2 Qwen3-4B on the 18 UNSEEN HELD-OUT TEST scenarios x 3 topologies!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from domains import list_all_36_scenarios, make_scenario
from eval_harness import SYSTEM_PRIMER, HFLoRABackend, build_agent_prompt, run_llm_episode, run_suite
from oracle_and_verify import build_topology_graph, decentralized_reference_step


class LoRALinear(nn.Module):
    """Clean, zero-dependency pure-PyTorch LoRA wrapper for any nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.10):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale


TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def apply_lora_to_model(model: nn.Module, r: int = 16, alpha: int = 32, dropout: float = 0.10) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    lora_params: List[nn.Parameter] = []
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_MODULES:
                wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(module, child_name, wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def save_lora_weights(model: nn.Module, path: str):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_a" in k or "lora_b" in k}
    torch.save(state, path)


def load_lora_weights(model: nn.Module, path: str, device: str = "cuda:0"):
    state = torch.load(path, map_location=device)
    _, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected LoRA keys: {unexpected[:5]}"


def build_balanced_sft_corpus(exclude_domain: Optional[str] = None, train_seeds: Tuple[int, ...] = (42,)) -> List[Dict[str, Any]]:
    """Build balanced Stage-1 multi-role SFT corpus STRICTLY from the 18 TRAIN scenarios (ZERO test scenarios!).

    v3 Fix: defaults to `train_seeds=(42,)` to eliminate exact 2x duplicate SFT trajectories;
    supports `exclude_domain` for strict Leave-One-Domain-Out (LODO) zero-shot generalization audits.
    """
    train_specs = [
        s for s in list_all_36_scenarios()
        if s[4] == "train" and (exclude_domain is None or s[1] != exclude_domain)
    ]
    sft_examples: List[Dict[str, Any]] = []

    for sid, dom, layer, var, split in train_specs:
        assert split == "train" and var in (0, 1)
        assert exclude_domain is None or dom != exclude_domain
        for topo in ("Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"):
            for sd in train_seeds:
                env = make_scenario(sid, seed=sd)
                graph = build_topology_graph(env, topo)
                inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
                while not env.is_done():
                    t = env.step_num
                    active_uids = env.active_uids()
                    acts = {}
                    next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
                    any_completed = any(tk.status == "completed" for tk in env.tasks.values())
                    for uid in active_uids:
                        in_lines = [f"[{st}] {m}" for st, ml in sorted(inbox_by_edge[uid].items()) for m in ml[-2:]]
                        prompt = build_agent_prompt(env, graph, uid, in_lines, playbook=None)
                        act, mto, mtxt = decentralized_reference_step(
                            env, graph, uid, allow_comm=True, use_edf_preempt=True, allow_verify=True
                        )
                        resp_json = json.dumps({
                            "action": act.get("action", "WAIT"),
                            "task_id": act.get("task_id", ""),
                            "clue_key": act.get("clue_key", ""),
                            "msg_to": mto,
                            "msg": mtxt,
                        })
                        act_name = act.get("action", "WAIT")
                        is_post_ack_resume = (act_name == "WORK_ON_TASK" and any_completed)
                        is_verify = (act_name == "VERIFY_CLAIM")
                        is_ack = ("ACK:" in mtxt)
                        is_l3_spec = (layer == 3 and env.agents[uid].role in ("SPECIALIST", "BACKUP_SPECIALIST") and act_name != "WAIT")

                        rec = {
                            "scenario_id": sid, "topo": topo, "role": env.agents[uid].role,
                            "prompt": prompt, "completion": resp_json,
                        }
                        if is_verify or is_post_ack_resume or is_ack or is_l3_spec:
                            # Explicitly up-weight critical anti-shortcut / verification / L3 unblocking decisions (2x)!
                            sft_examples.append(rec)
                            sft_examples.append(rec)
                        elif act_name != "WAIT" or bool(mtxt):
                            sft_examples.append(rec)
                        elif t % 5 == 0:
                            # Lightly keep calibrated silent WAITs without drowning active actions!
                            sft_examples.append(rec)

                        acts[uid] = act
                        if mtxt:
                            recips, _ = graph.route_message(uid, mto, active_uids)
                            env.check_message_privacy_leak(t, uid, recips, mtxt)
                            env.propagate_message_knowledge(uid, recips, mtxt)
                            my_e = [eid for eid, e in graph.edges.items() if uid in e.members]
                            stag = "BRIDGE" if len(my_e) >= 2 else (my_e[0] if my_e else "flat")
                            for r in recips:
                                next_inbox[r][stag].append(f"t={t} {uid}: {mtxt[:110]}")
                    inbox_by_edge = next_inbox
                    env.step_world(acts, graph)
    return sft_examples


def harvest_onpolicy_dagger_dpo_pairs(
    model: nn.Module,
    tokenizer,
    device: str,
    out_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Roll out Stage-1 LoRA policy STRICTLY on the 18 TRAIN scenarios x 3 topos to harvest real ON-POLICY mistakes!"""
    train_specs = [s for s in list_all_36_scenarios() if s[4] == "train"]
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    class _InlineBatchBackend:
        def generate_batch(self, pairs: List[Tuple[str, str]]) -> List[Tuple[str, int, int]]:
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": sp}, {"role": "user", "content": up}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                for sp, up in pairs
            ]
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            in_len = inputs["input_ids"].shape[1]
            attn = inputs["attention_mask"]
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.pad_token_id
                )
            res = []
            for i in range(len(pairs)):
                pt = int(attn[i].sum().item())
                gids = out[i][in_len:]
                raw = tokenizer.decode(gids, skip_special_tokens=True)
                ct = int((gids != tokenizer.pad_token_id).sum().item())
                res.append((raw, pt, ct))
            return res

        def generate(self, sys_p: str, usr_p: str) -> Tuple[str, int, int]:
            return self.generate_batch([(sys_p, usr_p)])[0]

    be = _InlineBatchBackend()
    rollout_dir = out_dir / "stage1_onpolicy_train_rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    dpo_pairs: List[Dict[str, Any]] = []
    pass_cnt = tot_cnt = 0
    t0 = time.time()

    for topo in ("Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"):
        for sid, dom, layer, var, split in train_specs:
            assert split == "train" and var in (0, 1)
            tot_cnt += 1
            fp = rollout_dir / f"s1__{topo}__{sid}__s42.json"
            if fp.exists():
                ep = json.loads(fp.read_text())
            else:
                ep = run_llm_episode(make_scenario(sid, seed=42), topo, be, playbook=None)
                fp.write_text(json.dumps(ep))

            ev = ep["evaluation"]
            if ev["strict_success"]:
                pass_cnt += 1
                continue

            cf = ep.get("counterfactual_attribution", {})
            sp_lift = max(0.0, cf.get("forks", {}).get("specialist_only", {}).get("lift", 0.0))
            ld_lift = max(0.0, cf.get("forks", {}).get("leaders_only", {}).get("lift", 0.0))

            # Replay exact on-policy failure episode to extract exact state prompts & optimal corrective actions!
            env = make_scenario(sid, seed=42)
            graph = build_topology_graph(env, topo)
            inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
            for st in ep.get("step_trace", []):
                t = st["step"]
                active_uids = env.active_uids()
                acts = {}
                next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
                for uid in active_uids:
                    ud = st["units"].get(uid)
                    if not ud:
                        acts[uid] = {"action": "WAIT"}
                        continue
                    in_lines = [f"[{s_t}] {m}" for s_t, ml in sorted(inbox_by_edge[uid].items()) for m in ml[-2:]]
                    prompt = build_agent_prompt(env, graph, uid, in_lines, playbook=None)
                    opt_act, opt_mto, opt_msg = decentralized_reference_step(
                        env, graph, uid, allow_comm=True, use_edf_preempt=True, allow_verify=True
                    )
                    rej_act = ud["action"]
                    rej_mto = ud.get("msg_to", "ALL")
                    rej_msg = ud.get("msg", "")

                    # Detect critical on-policy pathologies:
                    # (a) Privacy leak, (b) Exec error, (c) Missed WORK/VERIFY/SUBMIT (livelock / post-ACK stall / bystander!), (d) Missed ACK
                    missed_work = (opt_act.get("action") in ("WORK_ON_TASK", "VERIFY_CLAIM", "SUBMIT_CLUE") and rej_act.get("action") == "WAIT")
                    wrong_task = (opt_act.get("action") == rej_act.get("action") and opt_act.get("task_id", "") != rej_act.get("task_id", ""))
                    missed_ack = ("ACK:" in opt_msg and "ACK:" not in rej_msg)
                    diverged = ud.get("leaked") or (not ud.get("ok")) or missed_work or wrong_task or missed_ack or (opt_act.get("action") != rej_act.get("action"))

                    if diverged:
                        role = env.agents[uid].role
                        w = (
                            1.0
                            + (2.5 if ud.get("leaked") else 0.0)
                            + (1.5 if (missed_work or opt_act.get("action") == "VERIFY_CLAIM") else 0.0)
                            + (sp_lift if role in ("SPECIALIST", "BACKUP_SPECIALIST") else ld_lift)
                        )
                        dpo_pairs.append({
                            "scenario_id": sid, "topo": topo, "step": t, "role": role,
                            "prompt": prompt,
                            "chosen": json.dumps({
                                "action": opt_act.get("action", "WAIT"), "task_id": opt_act.get("task_id", ""),
                                "clue_key": opt_act.get("clue_key", ""), "msg_to": opt_mto, "msg": opt_msg,
                            }),
                            "rejected": json.dumps({
                                "action": rej_act.get("action", "WAIT"), "task_id": rej_act.get("task_id", ""),
                                "clue_key": rej_act.get("clue_key", ""), "msg_to": rej_mto, "msg": rej_msg,
                            }),
                            "weight": round(w, 3),
                            "pathology": "leak" if ud.get("leaked") else ("missed_work_or_livelock" if missed_work else ("missed_ack" if missed_ack else "action_mismatch")),
                        })

                    acts[uid] = rej_act
                    if rej_msg:
                        recips, _ = graph.route_message(uid, rej_mto, active_uids)
                        env.check_message_privacy_leak(t, uid, recips, rej_msg)
                        env.propagate_message_knowledge(uid, recips, rej_msg)
                        my_e = [eid for eid, e in graph.edges.items() if uid in e.members]
                        stag = "BRIDGE" if len(my_e) >= 2 else (my_e[0] if my_e else "flat")
                        for r in recips:
                            next_inbox[r][stag].append(f"t={t} {uid}: {rej_msg[:110]}")
                inbox_by_edge = next_inbox
                env.step_world(acts, graph)

            if tot_cnt % 9 == 0:
                print(f"  [DAgger Train Rollout {tot_cnt}/54] stage1_train_pass={pass_cnt}/{tot_cnt}, harvested_pairs={len(dpo_pairs)} ({time.time()-t0:.0f}s)", flush=True)

    stats = {
        "stage1_train_pass": pass_cnt, "stage1_train_total": tot_cnt,
        "stage1_train_sr": round(pass_cnt / max(1, tot_cnt), 4),
        "harvested_pairs": len(dpo_pairs), "rollout_sec": round(time.time() - t0, 1),
    }
    return dpo_pairs, stats


def _encode_pair(tokenizer, prompt: str, completion: str, max_len: int = 1280):
    p_txt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PRIMER}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion + tokenizer.eos_token, add_special_tokens=False)
    if len(p_ids) + len(c_ids) > max_len:
        p_ids = p_ids[-(max_len - len(c_ids)):]
    input_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return input_ids, labels


def _seq_logprob(model, input_ids: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logprob, mean_nll_loss) on completion tokens."""
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    tgt = labels[:, 1:]
    mask = (tgt != -100)
    safe_tgt = tgt.clamp(min=0)
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    sum_lp = (logp * mask.float()).sum(dim=-1)
    mean_nll = -sum_lp / mask.float().sum(dim=-1).clamp(min=1.0)
    return sum_lp, mean_nll


def train_cf_joint_lora_v2(
    model_path: str,
    out_dir: Path,
    device: str = "cuda:0",
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    max_sft: int = 1600,
    max_dpo: int = 480,
    exclude_domain: Optional[str] = None,
    sft_only: bool = False,
    epochs: int = 1,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    t0 = time.time()

    sft_all = build_balanced_sft_corpus(exclude_domain=exclude_domain, train_seeds=(42,))
    rng.shuffle(sft_all)
    sft_base = sft_all[:max_sft]
    sft_data = []
    for _ in range(max(1, epochs)):
        ep_chunk = list(sft_base)
        rng.shuffle(ep_chunk)
        sft_data.extend(ep_chunk)
    print(f"Built Balanced SFT Corpus (STRICT TRAIN ONLY, exclude_domain={exclude_domain}): {len(sft_data)} (base={len(sft_base)}/{len(sft_all)}, epochs={epochs})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    lora_params = apply_lora_to_model(model, r=16, alpha=32, dropout=0.10)
    n_train = sum(p.numel() for p in lora_params)
    print(f"Injected Pure-PyTorch LoRA (r=16, alpha=32, dropout=0.10) on {device}: {n_train/1e6:.2f}M trainable params", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    total_sft_steps = math.ceil(len(sft_data) / grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_sft_steps), eta_min=lr * 0.15)

    step_curve: List[Dict[str, Any]] = []
    stage_summary: List[Dict[str, Any]] = []

    # === STAGE 1: Balanced Joint Multi-Role SFT (1 epoch) ===
    model.train()
    opt.zero_grad()
    win_loss = 0.0
    win_cnt = 0
    tot_loss = 0.0
    for i, ex in enumerate(sft_data):
        ids, lbl = _encode_pair(tokenizer, ex["prompt"], ex["completion"])
        loss = model(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([lbl], device=device)).loss / grad_accum
        loss.backward()
        lv = loss.item() * grad_accum
        win_loss += lv; win_cnt += 1; tot_loss += lv
        if (i + 1) % grad_accum == 0 or (i + 1) == len(sft_data):
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if (i + 1) % 100 == 0 or (i + 1) == len(sft_data):
            w_avg = win_loss / max(1, win_cnt)
            step_curve.append({"stage": "sft", "sample": i + 1, "loss": round(w_avg, 4), "elapsed_sec": round(time.time() - t0, 1)})
            print(f"  [SFT {i+1:4d}/{len(sft_data)}] window_loss={w_avg:.4f} ({time.time()-t0:.0f}s)", flush=True)
            win_loss = 0.0; win_cnt = 0

    sft_avg = tot_loss / max(1, len(sft_data))
    stage_summary.append({"stage": "sft_ep1", "loss": round(sft_avg, 4)})
    print(f"Finished Stage 1 Balanced SFT: avg_loss={sft_avg:.4f} ({time.time()-t0:.0f}s)", flush=True)
    sft_fp = out_dir / "stage1_sft_lora_qwen3_4b.pt"
    save_lora_weights(model, str(sft_fp))
    if sft_only:
        (out_dir / "train_log.json").write_text(json.dumps({
            "model_path": model_path, "exclude_domain": exclude_domain,
            "sft_count": len(sft_data), "dpo_count": 0, "epochs": epochs,
            "trainable_params": n_train, "elapsed_sec": round(time.time() - t0, 1),
            "history": stage_summary, "step_curve": step_curve,
        }, indent=2))
        print(f"Saved Stage-1 SFT LoRA weights to {sft_fp} ({sft_fp.stat().st_size/1e6:.1f} MB)", flush=True)
        del model
        torch.cuda.empty_cache()
        return sft_fp

    # === STAGE 2: On-Policy DAgger Rollout on 18 TRAIN Scenarios + Counterfactual-Weighted RPO-DPO ===
    print("\n=== Stage 2a: Harvesting REAL ON-POLICY Mistakes on 18 Train Scenarios (3 Topos = 54 eps) ===", flush=True)
    dpo_all, dagger_stats = harvest_onpolicy_dagger_dpo_pairs(model, tokenizer, device, out_dir)
    print(f"Stage-1 On-Policy Train Stats: {dagger_stats}", flush=True)
    rng.shuffle(dpo_all)
    dpo_data = dpo_all[:max_dpo]
    # Verify ZERO test leakage before training!
    assert all(not (str(r["scenario_id"]).endswith(("_v2", "_v3"))) for r in dpo_data), "TEST LEAKAGE DETECTED!"
    with (out_dir / "dpo_train_pairs.jsonl").open("w") as f:
        for row in dpo_data:
            f.write(json.dumps(row) + "\n")

    if dpo_data:
        model.config.use_cache = False
        model.eval()
        ref_cache = []
        with torch.no_grad():
            for ex in dpo_data:
                c_ids, c_lbl = _encode_pair(tokenizer, ex["prompt"], ex["chosen"])
                r_ids, r_lbl = _encode_pair(tokenizer, ex["prompt"], ex["rejected"])
                rc_lp, _ = _seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device))
                rr_lp, _ = _seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device))
                ref_cache.append((c_ids, c_lbl, r_ids, r_lbl, float(rc_lp.item()), float(rr_lp.item()), float(ex["weight"])))
        print(f"Cached {len(ref_cache)} Stage-1 reference logprob pairs ({time.time()-t0:.0f}s)", flush=True)

        # Stage 2b: Counterfactual-Weighted RPO-DPO (beta=0.1, SFT-anchor=0.15, lr=4e-5)
        model.train()
        opt2 = torch.optim.AdamW(lora_params, lr=4e-5, weight_decay=0.01)
        beta = 0.1
        anchor_coef = 0.15
        opt2.zero_grad()
        w_l = w_a = w_n = 0.0
        tot_l = tot_a = 0.0
        for i, (c_ids, c_lbl, r_ids, r_lbl, rc_ref, rr_ref, w) in enumerate(ref_cache):
            pi_c, nll_c = _seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device))
            pi_r, _ = _seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device))
            margin = beta * ((pi_c - rc_ref) - (pi_r - rr_ref))
            dpo_term = (-F.logsigmoid(margin) * w).mean()
            loss = (dpo_term + anchor_coef * nll_c.mean()) / grad_accum
            loss.backward()
            lv = loss.item() * grad_accum
            ac = float(margin.item() > 0)
            w_l += lv; w_a += ac; w_n += 1; tot_l += lv; tot_a += ac
            if (i + 1) % grad_accum == 0 or (i + 1) == len(ref_cache):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt2.step(); opt2.zero_grad()
            if (i + 1) % 40 == 0 or (i + 1) == len(ref_cache):
                step_curve.append({
                    "stage": "onpolicy_cf_dpo", "sample": i + 1,
                    "loss": round(w_l / max(1, w_n), 4), "pref_acc": round(w_a / max(1, w_n), 4),
                    "elapsed_sec": round(time.time() - t0, 1),
                })
                print(f"  [OnPolicy CF-DPO {i+1:3d}/{len(ref_cache)}] loss={w_l/max(1,w_n):.4f} pref_acc={w_a/max(1,w_n)*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
                w_l = w_a = w_n = 0.0

        stage_summary.append({
            "stage": "onpolicy_cf_dpo", "loss": round(tot_l / len(ref_cache), 4),
            "pref_acc": round(tot_a / len(ref_cache), 4),
        })
        print(f"Finished Stage 2 On-Policy CF-DPO: loss={tot_l/len(ref_cache):.4f}, pref_acc={tot_a/len(ref_cache)*100:.1f}%", flush=True)

    lora_fp = out_dir / "cf_joint_lora_v2_qwen3_4b.pt"
    save_lora_weights(model, str(lora_fp))
    (out_dir / "train_log.json").write_text(json.dumps({
        "model_path": model_path, "sft_count": len(sft_data), "dpo_count": len(dpo_data),
        "trainable_params": n_train, "elapsed_sec": round(time.time() - t0, 1),
        "dagger_stats": dagger_stats, "history": stage_summary, "step_curve": step_curve,
    }, indent=2))
    print(f"Saved CF-JointLoRA v2 weights to {lora_fp} ({lora_fp.stat().st_size/1e6:.1f} MB)", flush=True)
    del model
    torch.cuda.empty_cache()
    return lora_fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs_v3/exp3_cf_joint_lora"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--exclude-domain", default=None, choices=[None, "IncidentContend", "PrivacyTriage", "AdversarialBroker"])
    ap.add_argument("--sft-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-base-eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    lora_fp = out_dir / ("stage1_sft_lora_qwen3_4b.pt" if args.sft_only else "cf_joint_lora_v2_qwen3_4b.pt")
    if not args.skip_train or not lora_fp.exists():
        lora_fp = train_cf_joint_lora_v2(
            args.model_path, out_dir, device=args.device,
            exclude_domain=args.exclude_domain, sft_only=args.sft_only, epochs=args.epochs,
        )

    eval_topos = ["Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"]
    domains_filter = [args.exclude_domain] if args.exclude_domain else None
    tag_suffix = f"lodo_{args.exclude_domain}" if args.exclude_domain else "v3"
    if not args.skip_base_eval:
        print(f"\n=== Evaluating Base Qwen3-4B (Zero-Shot) on Held-Out Test ({tag_suffix}) ===", flush=True)
        run_suite(
            out_dir / "eval_4b_base", "hf_lora", args.model_path, split="test",
            topos=eval_topos, seeds=args.eval_seeds, workers=1, lora_path=None,
            device=args.device, domains_filter=domains_filter, tag=f"qwen3_4b_base_{tag_suffix}",
        )
    print(f"\n=== Evaluating Trained Qwen3-4B LoRA on Held-Out Test ({tag_suffix}) ===", flush=True)
    run_suite(
        out_dir / ("eval_4b_sft" if args.sft_only else "eval_4b_cflora"),
        "hf_lora", args.model_path, split="test",
        topos=eval_topos, seeds=args.eval_seeds, workers=1, lora_path=str(lora_fp),
        device=args.device, domains_filter=domains_filter,
        tag=f"qwen3_4b_{'sft' if args.sft_only else 'cflora'}_{tag_suffix}",
    )


if __name__ == "__main__":
    main()
