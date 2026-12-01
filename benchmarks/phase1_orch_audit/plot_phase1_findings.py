#!/usr/bin/env python3
"""Generate publication-quality figures for Phase 1 (8,875-run ORCH 8-model x 5-arch audit)."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIR = Path("/data/gzy/selfevolve/mas_coordination_science/phase1_orch_corpus")
FIG_DIR = Path("/data/gzy/selfevolve/mas_coordination_science/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    ov = json.loads((DIR / "overview_8875_summary.json").read_text())
    p1d = json.loads((DIR / "phase1d_verification.json").read_text())
    ct = json.loads((DIR / "coordination_theater_8models.json").read_text())
    pp = json.loads((DIR / "phase_pathology_8models.json").read_text())

    models = ["ernie", "llama", "nemotron", "qwen", "deepseek", "glm", "gemma", "gpt"]
    mlabs = ["ERNIE", "Llama", "Nemotron", "Qwen", "DeepSeek", "GLM", "Gemma", "GPT"]

    # --- Figure 1: Benchmark Confounds (Exec Errors + KB Asymmetry) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.25
    emb_err = [p1d["exec_error_table"][m]["Embodied"]["rate"] * 100 for m in models]
    hmas_err = [p1d["exec_error_table"][m]["HMAS_2"]["rate"] * 100 for m in models]
    orch_err = [p1d["exec_error_table"][m]["WILDFIRE"]["rate"] * 100 for m in models]
    ax.bar(x - w, emb_err, w, label="Embodied (Baseline)", color="#d95f02")
    ax.bar(x, hmas_err, w, label="HMAS-2 (Baseline)", color="#7570b3")
    ax.bar(x + w, orch_err, w, label="ORCH / WILDFIRE (0.0%)", color="#1b9e77")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, rotation=28, ha="right")
    ax.set_ylabel("Action Execution Error Rate (%)")
    ax.set_title("(A) Action-Parser Confound Across 8 LLM Families")
    ax.legend(frameon=False)
    for i, (e1, e2) in enumerate(zip(emb_err, hmas_err)):
        if e1 > 10:
            ax.text(i - w, e1 + 1.5, f"{e1:.0f}%", ha="center", fontsize=7.5, color="#b24a00", fontweight="bold")
        if e2 > 10:
            ax.text(i, e2 + 1.5, f"{e2:.0f}%", ha="center", fontsize=7.5, color="#524d8c", fontweight="bold")

    ax = axes[1]
    buckets = ["0_task_rules (Cut_Trees)", "1-2_task_rules (Scout/Transport/Rescue_S)", "3+_task_rules (Fire/Complex_Rescue/Full)"]
    blabs = ["0 Task Rules\n(Cut Trees, N=480)", "1–2 Task Rules\n(Scout/Trans, N=200)", "3+ Task Rules\n(Fire/Full, N=320)"]
    xb = np.arange(len(buckets))
    methods = ["Embodied", "COELA", "CAMON", "HMAS_2", "WILDFIRE"]
    cols = ["#d95f02", "#e7298a", "#66a61e", "#7570b3", "#1b9e77"]
    bw = 0.15
    for j, (meth, col) in enumerate(zip(methods, cols)):
        vals = [p1d["kb_asymmetry"][b][meth]["completion"] * 100 for b in buckets]
        ax.bar(xb + (j - 2) * bw, vals, bw, label=("ORCH (WILDFIRE)" if meth == "WILDFIRE" else meth), color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(blabs)
    ax.set_ylabel("Task Completion Rate (%)")
    ax.set_title("(B) Privileged Knowledge-Base Asymmetry (N=1,000 Paired)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_orch_benchmark_confounds.png")
    plt.close(fig)

    # --- Figure 2: Coordination Theater (3.42M Recipient-Message Evaluations) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for idx_a, (meth, src_key, title) in enumerate([
        ("Embodied", "embodied", "(A) Embodied Peer Chat (2.63M Evals, 400 Runs)"),
        ("COELA", "coela", "(B) COELA Messaging (0.79M Evals, 400 Runs)"),
    ]):
        ax = axes[idx_a]
        if src_key == "embodied":
            reals = [ct["comm_permutation_audit"]["Embodied"]["by_model"][m]["r5_real_rate"] * 100 for m in models]
            nulls = [ct["comm_permutation_audit"]["Embodied"]["by_model"][m]["r5_null_rate"] * 100 for m in models]
        else:
            reals = [p1d["coela_clean_perm"][m]["real5"] * 100 for m in models]
            nulls = [p1d["coela_clean_perm"][m]["null5"] * 100 for m in models]
        x = np.arange(len(models))
        w = 0.35
        ax.bar(x - w / 2, reals, w, label="Real Message Coords (r=5)", color="#2b8cbe")
        ax.bar(x + w / 2, nulls, w, label="Within-Run Permuted Null", color="#bdbdbd")
        for i, (rv, nv) in enumerate(zip(reals, nulls)):
            lift = rv - nv
            ax.text(i, max(rv, nv) + 0.5, f"{lift:+.1f}pp", ha="center", fontsize=7.5,
                    color=("#08519c" if lift > 1.5 else "#636363"), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(mlabs, rotation=28, ha="right")
        ax.set_ylabel("New Spatial Action Alignment Rate (%)")
        ax.set_title(title)
        ax.set_ylim(0, max(max(reals), max(nulls)) + 4.5)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_coordination_theater_8models.png")
    plt.close(fig)

    # --- Figure 3: Universal Epistemic Overconfidence & Phase Pathology (3,511 Runs) ---
    # Use clean clipped calibration bias verified earlier (excluding the 39 >100% numeric outliers)
    clean_bias = {
        "deepseek": 27.9, "glm": 30.0, "ernie": 31.8, "gemma": 33.9,
        "gpt": 35.2, "llama": 36.6, "nemotron": 41.0, "qwen": 53.7,
    }
    false_comp = {m: pp["by_model"][m]["false_complete_step_rate"] * 100 for m in models}
    prem_next = {m: pp["by_model"][m]["premature_next_rate"] * 100 for m in models}
    ood_runs = {m: pp["by_model"][m]["runs_with_ood"] for m in models}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, [clean_bias[m] for m in models], w, label="Mean Overconfidence Bias (pp)", color="#e34a33")
    ax.bar(x + w / 2, [false_comp[m] for m in models], w, label="False-Complete Steps (>=85% vs <50%)", color="#fdbb84")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, rotation=28, ha="right")
    ax.set_ylabel("Percentage Points / Step Rate (%)")
    ax.set_title("(A) Managerial Epistemic Overconfidence (2,115 Runs, All 8 LLMs)")
    ax.legend(frameon=False)
    for i, m in enumerate(models):
        ax.text(i - w / 2, clean_bias[m] + 1.0, f"+{clean_bias[m]:.0f}", ha="center", fontsize=7.5, color="#b30000")

    ax = axes[1]
    ax.bar(x - w / 2, [prem_next[m] for m in models], w, label="Premature NEXT_PHASE (<100% self-report)", color="#8856a7")
    ax.bar(x + w / 2, [ood_runs[m] for m in models], w, label="Runs w/ Sci-Fi OOD Hallucinated Phases", color="#2ca25f")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, rotation=28, ha="right")
    ax.set_ylabel("Rate (%) / Run Count")
    ax.set_title("(B) Phase-Gate Failure & Ungrounded Plan Drift (3,511 Runs)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_epistemic_overconfidence_and_drift.png")
    plt.close(fig)
    print("Saved 3 Phase-1 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
