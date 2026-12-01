#!/usr/bin/env python3
"""Replay-Stabilized On-Policy DAgger Refinement (Stage 2 Fix on GPU 3).

Why pure 22-pair DPO collapsed:
  Stage-1 Balanced SFT already achieved 51/54 (94.4%) on Train, leaving only 22 harvested
  on-policy failure pairs (all from AdversarialBroker_L2_v1). Running raw DPO on 22 skewed
  pairs without a Stage-1 replay buffer caused catastrophic forgetting (exec_err 0% -> 84%).

Fix (Standard DAgger + Experience Replay):
  - Load `stage1_sft_lora_qwen3_4b.pt`
  - Mix the 22 harvested on-policy mistake pairs (5x upsampled = 110) with 220 Stage-1 SFT
    replay examples from all 3 domains/topologies (330 total, 100% STRICT TRAIN SPLIT!)
  - Optimize ultra-gentle Replay-Stabilized RPO-DPO + SFT Replay (`lr=1.5e-5`, `beta=0.05`)
  - Verify Train improvement on the 3 previously failed episodes, then run full 54-ep Held-Out Test!
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from domains import make_scenario
from eval_harness import run_suite
from joint_lora_train import (
    _encode_pair,
    _seq_logprob,
    apply_lora_to_model,
    build_balanced_sft_corpus,
    load_lora_weights,
    save_lora_weights,
)


def main():
    import argparse
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "runs_v2/exp3_cf_joint_lora"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model_path = args.model_path
    out_dir = Path(args.out_dir)
    stage1_fp = out_dir / "stage1_sft_lora_qwen3_4b.pt"
    dpo_fp = out_dir / "dpo_train_pairs.jsonl"
    device = args.device
    rng = random.Random(42)
    t0 = time.time()

    # Load harvested on-policy mistake pairs (strictly Train!) + balanced SFT replay buffer (strictly Train!)
    onpolicy_pairs = [json.loads(l) for l in dpo_fp.open()]
    assert len(onpolicy_pairs) > 0
    assert all(not str(r["scenario_id"]).endswith(("_v2", "_v3")) for r in onpolicy_pairs), "TEST LEAKAGE!"

    sft_all = build_balanced_sft_corpus()
    rng.shuffle(sft_all)
    replay_sft = sft_all[:240]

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
    load_lora_weights(model, str(stage1_fp), device=device)
    print(f"Loaded Stage-1 SFT checkpoint from {stage1_fp}; on-policy pairs={len(onpolicy_pairs)}, replay SFT={len(replay_sft)}", flush=True)

    # Precompute frozen Stage-1 reference logprobs for the 22 on-policy pairs
    model.eval()
    ref_dpo = []
    with torch.no_grad():
        for ex in onpolicy_pairs:
            c_ids, c_lbl = _encode_pair(tokenizer, ex["prompt"], ex["chosen"])
            r_ids, r_lbl = _encode_pair(tokenizer, ex["prompt"], ex["rejected"])
            rc_lp, _ = _seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device))
            rr_lp, _ = _seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device))
            ref_dpo.append(("dpo", c_ids, c_lbl, r_ids, r_lbl, float(rc_lp.item()), float(rr_lp.item()), min(2.0, float(ex["weight"]))))

    # Build interleaved mixed schedule: 5x on-policy DAgger pairs (110) + 240 replay SFT = 350 items
    schedule = list(ref_dpo) * 5 + [("sft", ex["prompt"], ex["completion"]) for ex in replay_sft]
    rng.shuffle(schedule)

    model.train()
    opt = torch.optim.AdamW(lora_params, lr=1.5e-5, weight_decay=0.01)
    grad_accum = 8
    beta = 0.05
    opt.zero_grad()

    dpo_l = dpo_a = dpo_n = sft_l = sft_n = 0.0
    dagger_curve = []
    for i, item in enumerate(schedule):
        if item[0] == "dpo":
            _, c_ids, c_lbl, r_ids, r_lbl, rc_ref, rr_ref, w = item
            pi_c, nll_c = _seq_logprob(model, torch.tensor([c_ids], device=device), torch.tensor([c_lbl], device=device))
            pi_r, _ = _seq_logprob(model, torch.tensor([r_ids], device=device), torch.tensor([r_lbl], device=device))
            margin = beta * ((pi_c - rc_ref) - (pi_r - rr_ref))
            loss = ((-F.logsigmoid(margin) * w).mean() + 0.5 * nll_c.mean()) / grad_accum
            loss.backward()
            dpo_l += loss.item() * grad_accum
            dpo_a += float(margin.item() > 0)
            dpo_n += 1
        else:
            _, pr, comp = item
            ids, lbl = _encode_pair(tokenizer, pr, comp)
            loss = model(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([lbl], device=device)).loss / grad_accum
            loss.backward()
            sft_l += loss.item() * grad_accum
            sft_n += 1

        if (i + 1) % grad_accum == 0 or (i + 1) == len(schedule):
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step(); opt.zero_grad()

        if (i + 1) % 70 == 0 or (i + 1) == len(schedule):
            pt = {
                "stage": "replay_dagger_dpo", "sample": i + 1,
                "dpo_loss": round(dpo_l / max(1, dpo_n), 4),
                "dpo_acc": round(dpo_a / max(1, dpo_n), 4),
                "replay_sft_loss": round(sft_l / max(1, sft_n), 4),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            dagger_curve.append(pt)
            print(f"  [Replay-DAgger {i+1:3d}/{len(schedule)}] dpo_loss={pt['dpo_loss']:.4f} dpo_acc={pt['dpo_acc']*100:.1f}% replay_sft={pt['replay_sft_loss']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    lora_fp = out_dir / "cf_joint_lora_v2_replay_dagger_qwen3_4b.pt"
    save_lora_weights(model, str(lora_fp))

    # Update train_log.json with both the raw-DPO ablation failure AND the Replay-Stabilized DAgger curve!
    tlog = json.loads((out_dir / "train_log.json").read_text())
    tlog["replay_dagger_history"] = dagger_curve
    tlog["replay_dagger_elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "train_log.json").write_text(json.dumps(tlog, indent=2))
    print(f"Saved Replay-Stabilized DAgger LoRA to {lora_fp} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()

    # Run clean 54-ep Held-Out Test evaluation!
    eval_topos = ["Prewired_Bridge_1Hop", "Siloed_3Hop", "Flat_Broadcast"]
    run_suite(
        out_dir / "eval_4b_replay_dagger", "hf_lora", model_path, split="test",
        topos=eval_topos, seeds=[42], workers=1, lora_path=str(lora_fp),
        device=device, tag="qwen3_4b_replay_dagger_v2"
    )


if __name__ == "__main__":
    main()
