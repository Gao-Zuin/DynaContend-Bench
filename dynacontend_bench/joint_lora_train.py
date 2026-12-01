#!/usr/bin/env python3
"""CF-JointLoRA: Counterfactual-Credit Multi-Role Joint Weight Post-Training (Pure PyTorch LoRA on Qwen3-4B, GPU 3).

REAL WEIGHT TRAINING — ZERO TEST DATA LEAKAGE:
  1. Collects multi-role joint optimal demonstrations STRICTLY on the 18 TRAIN scenarios (x 3 topologies x 2 seeds)
     via our strictly Fog-of-War-compliant decentralized oracle (every role: SQUAD_LEAD, WORKER, SPECIALIST, BACKUP_SPECIALIST).
  2. Collects counterfactual-weighted preference pairs (chosen=optimal_step, rejected=actual LLM failure step from the
     exact same train state, weighted by counterfactual fork lift!) from `exp2_cf_selfevo/gen0_train` rollouts!
  3. Injects clean pure-PyTorch LoRA (r=16, alpha=32) into all attention & MLP projections of `/data1/gzy/Qwen3-4B`
     on free RTX A6000 GPU 3 (bfloat16 + gradient checkpointing, ~22 GB VRAM).
  4. Trains Stage 1 (Joint Multi-Role SFT on completion tokens) + Stage 2 (Counterfactual-Weighted DPO).
  5. Evaluates Base Qwen3-4B vs CF-JointLoRA Qwen3-4B strictly on the 18 UNSEEN HELD-OUT TEST scenarios!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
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
from eval_harness import SYSTEM_PRIMER, build_agent_prompt, run_suite
from oracle_and_verify import build_topology_graph, decentralized_reference_step


class LoRALinear(nn.Module):
    """Clean, zero-dependency pure-PyTorch LoRA wrapper for any nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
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


def apply_lora_to_model(model: nn.Module, r: int = 16, alpha: int = 32) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    lora_params: List[nn.Parameter] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in TARGET_MODULES:
                wrapped = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, child_name, wrapped)
                lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


def save_lora_weights(model: nn.Module, path: str):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_a" in k or "lora_b" in k}
    torch.save(state, path)


def load_lora_weights(model: nn.Module, path: str, device: str = "cuda:3"):
    state = torch.load(path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"Unexpected LoRA keys: {unexpected[:5]}"


def build_joint_training_corpus(train_rollout_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate (sft_examples, dpo_pairs) STRICTLY from the 18 TRAIN scenarios (ZERO test scenarios!)."""
    train_specs = [s for s in list_all_36_scenarios() if s[4] == "train"]
    sft_examples: List[Dict[str, Any]] = []

    # 1. Joint multi-role optimal trajectory demonstrations across all 18 TRAIN scenarios x 3 topos x 2 seeds!
    for sid, dom, layer, var, split in train_specs:
        assert split == "train"
        for topo in ("Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"):
            for sd in (42, 137):
                env = make_scenario(sid, seed=sd)
                graph = build_topology_graph(env, topo)
                inbox_by_edge: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
                while not env.is_done():
                    t = env.step_num
                    active_uids = env.active_uids()
                    acts = {}
                    next_inbox: Dict[str, Dict[str, List[str]]] = {u: defaultdict(list) for u in env.agents}
                    for uid in active_uids:
                        in_lines = [f"[{st}] {m}" for st, ml in sorted(inbox_by_edge[uid].items()) for m in ml[-2:]]
                        prompt = build_agent_prompt(env, graph, uid, in_lines, playbook=None)
                        act, mto, mtxt = decentralized_reference_step(env, graph, uid, allow_comm=True, use_edf_preempt=True)
                        resp_json = json.dumps({
                            "action": act.get("action", "WAIT"),
                            "task_id": act.get("task_id", ""),
                            "clue_key": act.get("clue_key", ""),
                            "msg_to": mto,
                            "msg": mtxt,
                        })
                        # Focus training weight on informative active decisions (keep subset of WAITs for calibration)
                        is_active_dec = (act.get("action") != "WAIT") or bool(mtxt)
                        if is_active_dec or (t % 3 == 0):
                            sft_examples.append({
                                "scenario_id": sid, "topo": topo, "role": env.agents[uid].role,
                                "prompt": prompt, "completion": resp_json,
                            })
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

    # 2. Counterfactual-Weighted Preference Pairs (chosen=optimal step, rejected=actual LLM failure step on TRAIN!)
    dpo_pairs: List[Dict[str, Any]] = []
    if train_rollout_dir and train_rollout_dir.exists():
        for fp in sorted(train_rollout_dir.glob("*.json")):
            if fp.name.startswith("summary__"):
                continue
            ep = json.loads(fp.read_text())
            is_train = (ep.get("split") == "train") or str(ep.get("scenario_id", "")).endswith(("_v0", "_v1"))
            if (not is_train) or ep["evaluation"]["strict_success"]:
                continue
            cf = ep.get("counterfactual_attribution", {})
            sp_lift = max(0.0, cf.get("forks", {}).get("specialist_only", {}).get("lift", 0.0))
            ld_lift = max(0.0, cf.get("forks", {}).get("leaders_only", {}).get("lift", 0.0))
            # Replay the train episode deterministically to reconstruct exact prompts at failure steps & get optimal chosen response!
            env = make_scenario(ep["scenario_id"], seed=ep["seed"])
            graph = build_topology_graph(env, ep["topology_arm"])
            inbox_by_edge = {u: defaultdict(list) for u in env.agents}
            for st in ep.get("step_trace", []):
                t = st["step"]
                active_uids = env.active_uids()
                acts = {}
                next_inbox = {u: defaultdict(list) for u in env.agents}
                for uid in active_uids:
                    ud = st["units"].get(uid)
                    if not ud:
                        acts[uid] = {"action": "WAIT"}
                        continue
                    in_lines = [f"[{s_t}] {m}" for s_t, ml in sorted(inbox_by_edge[uid].items()) for m in ml[-2:]]
                    prompt = build_agent_prompt(env, graph, uid, in_lines, playbook=None)
                    opt_act, opt_mto, opt_msg = decentralized_reference_step(env, graph, uid, allow_comm=True, use_edf_preempt=True)
                    rej_act = ud["action"]
                    rej_mto = ud.get("msg_to", "ALL")
                    rej_msg = ud.get("msg", "")

                    # Record DPO preference pair whenever LLM leaked privacy, errored, missed ACK, or diverged from optimal!
                    diverged = (
                        ud.get("leaked")
                        or (not ud.get("ok"))
                        or (opt_act.get("action") != rej_act.get("action"))
                        or (opt_act.get("task_id", "") != rej_act.get("task_id", ""))
                        or (bool(opt_msg) and "ACK:" in opt_msg and not rej_msg)
                    )
                    if diverged:
                        role = env.agents[uid].role
                        w = 1.0 + (2.0 if ud.get("leaked") else 0.0) + (sp_lift if role in ("SPECIALIST", "BACKUP_SPECIALIST") else ld_lift)
                        dpo_pairs.append({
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
                            "role": role,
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

    return sft_examples, dpo_pairs


def _encode_pair(tokenizer, prompt: str, completion: str, max_len: int = 1280):
    p_txt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PRIMER}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion + tokenizer.eos_token, add_special_tokens=False)
    if len(p_ids) + len(c_ids) > max_len:
        p_ids = p_ids[-(max_len - len(c_ids)):]
    input_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return input_ids, labels


def _seq_logprob(model, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    tgt = labels[:, 1:]
    mask = (tgt != -100)
    safe_tgt = tgt.clamp(min=0)
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    return (logp * mask.float()).sum(dim=-1)


def train_cf_joint_lora(
    model_path: str,
    out_dir: Path,
    train_rollout_dir: Optional[Path],
    device: str = "cuda:3",
    sft_epochs: int = 2,
    dpo_epochs: int = 1,
    lr: float = 2e-4,
    grad_accum: int = 8,
    max_sft: int = 1400,
    max_dpo: int = 400,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    t0 = time.time()
    sft_all, dpo_all = build_joint_training_corpus(train_rollout_dir)
    rng.shuffle(sft_all)
    rng.shuffle(dpo_all)
    sft_data = sft_all[:max_sft]
    dpo_data = dpo_all[:max_dpo]
    print(f"Built CF-JointLoRA corpus (STRICT TRAIN SPLIT ONLY): SFT={len(sft_data)}/{len(sft_all)}, CF-DPO={len(dpo_data)}/{len(dpo_all)}", flush=True)
    with (out_dir / "dpo_train_pairs.jsonl").open("w") as f:
        for row in dpo_data:
            f.write(json.dumps(row) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora_params = apply_lora_to_model(model, r=16, alpha=32)
    n_train = sum(p.numel() for p in lora_params)
    print(f"Injected Pure-PyTorch LoRA (r=16, alpha=32) on {device}: {n_train/1e6:.2f}M trainable params", flush=True)

    # Precompute reference logprobs for DPO BEFORE updating weights (zero extra GPU copy needed!)
    ref_dpo_cache: List[Tuple[List[int], List[int], List[int], List[int], float, float, float]] = []
    if dpo_data:
        model.eval()
        with torch.no_grad():
            for ex in dpo_data:
                c_ids, c_lbl = _encode_pair(tokenizer, ex["prompt"], ex["completion"] if "completion" in ex else ex["chosen"])
                r_ids, r_lbl = _encode_pair(tokenizer, ex["prompt"], ex["rejected"])
                rc_lp = float(_seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device)).item())
                rr_lp = float(_seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device)).item())
                ref_dpo_cache.append((c_ids, c_lbl, r_ids, r_lbl, rc_lp, rr_lp, float(ex["weight"])))
        print(f"Cached {len(ref_dpo_cache)} frozen-reference DPO logprob pairs ({time.time()-t0:.1f}s)", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    log_rows = []

    # Stage 1: Joint Multi-Role SFT
    model.train()
    for ep in range(sft_epochs):
        rng.shuffle(sft_data)
        opt.zero_grad()
        ep_loss = 0.0
        for i, ex in enumerate(sft_data):
            ids, lbl = _encode_pair(tokenizer, ex["prompt"], ex["completion"])
            it = torch.tensor([ids], device=device)
            lt = torch.tensor([lbl], device=device)
            loss = model(input_ids=it, labels=lt).loss / grad_accum
            loss.backward()
            ep_loss += loss.item() * grad_accum
            if (i + 1) % grad_accum == 0 or (i + 1) == len(sft_data):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                opt.zero_grad()
            if (i + 1) % 200 == 0:
                print(f"  [SFT ep{ep+1} {i+1}/{len(sft_data)}] avg_loss={ep_loss/(i+1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        avg_l = ep_loss / max(1, len(sft_data))
        log_rows.append({"stage": "sft", "epoch": ep + 1, "loss": round(avg_l, 4)})
        print(f"Finished SFT Epoch {ep+1}: loss={avg_l:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # Stage 2: Counterfactual-Weighted DPO (beta=0.1, lower lr=5e-5)
    if ref_dpo_cache and dpo_epochs > 0:
        for pg in opt.param_groups:
            pg["lr"] = lr * 0.25
        beta = 0.1
        for ep in range(dpo_epochs):
            rng.shuffle(ref_dpo_cache)
            opt.zero_grad()
            ep_loss = ep_acc = 0.0
            for i, (c_ids, c_lbl, r_ids, r_lbl, rc_ref, rr_ref, w) in enumerate(ref_dpo_cache):
                pi_c = _seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device))
                pi_r = _seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device))
                margin = beta * ((pi_c - rc_ref) - (pi_r - rr_ref))
                loss = (-F.logsigmoid(margin) * w).mean() / grad_accum
                loss.backward()
                ep_loss += loss.item() * grad_accum
                ep_acc += float((margin.item() > 0))
                if (i + 1) % grad_accum == 0 or (i + 1) == len(ref_dpo_cache):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    opt.zero_grad()
            avg_l = ep_loss / len(ref_dpo_cache)
            avg_a = ep_acc / len(ref_dpo_cache)
            log_rows.append({"stage": "cf_dpo", "epoch": ep + 1, "loss": round(avg_l, 4), "pref_acc": round(avg_a, 4)})
            print(f"Finished CF-DPO Epoch {ep+1}: loss={avg_l:.4f}, pref_acc={avg_a*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)

    lora_fp = out_dir / "cf_joint_lora_qwen3_4b.pt"
    save_lora_weights(model, str(lora_fp))
    (out_dir / "train_log.json").write_text(json.dumps({
        "model_path": model_path, "sft_count": len(sft_data), "dpo_count": len(dpo_data),
        "trainable_params": n_train, "elapsed_sec": round(time.time() - t0, 1), "history": log_rows,
    }, indent=2))
    print(f"Saved CF-JointLoRA weights to {lora_fp} ({lora_fp.stat().st_size/1e6:.1f} MB)", flush=True)
    del model
    torch.cuda.empty_cache()
    return lora_fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="Qwen/Qwen3-4B")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs/exp3_cf_joint_lora"))
    ap.add_argument("--train-rollout-dir", default=str(Path(__file__).resolve().parent / "runs/exp2_cf_selfevo/gen0_train"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    lora_fp = out_dir / "cf_joint_lora_qwen3_4b.pt"
    if not args.skip_train or not lora_fp.exists():
        lora_fp = train_cf_joint_lora(args.model_path, out_dir, Path(args.train_rollout_dir), device=args.device)

    # Evaluate Base Qwen3-4B vs CF-JointLoRA Qwen3-4B on the EXACT 18 Held-Out Test Scenarios (all 3 topologies)!
    eval_topos = ["Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"]
    print("\n=== Evaluating Base Qwen3-4B (Zero-Shot) on 18 Held-Out Test Scenarios ===", flush=True)
    run_suite(
        out_dir / "eval_4b_base", "hf_lora", args.model_path, split="test",
        topos=eval_topos, seeds=[42], workers=1, lora_path=None, device=args.device, tag="qwen3_4b_base"
    )
    print("\n=== Evaluating CF-JointLoRA Qwen3-4B on 18 Held-Out Test Scenarios ===", flush=True)
    run_suite(
        out_dir / "eval_4b_cflora", "hf_lora", args.model_path, split="test",
        topos=eval_topos, seeds=[42], workers=1, lora_path=str(lora_fp), device=args.device, tag="qwen3_4b_cf_joint_lora"
    )


if __name__ == "__main__":
    main()
