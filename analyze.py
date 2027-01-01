"""
analyze.py
----------
Consume results/raw/*.jsonl and produce:
  results/processed/rates_rule.csv        per-condition rates (rule-based)
  results/processed/rates_judge.csv       per-condition rates (LLM judge)
  results/processed/paired_stats.csv      McNemar vs original (+Holm) per group/classifier
  results/processed/omnibus.csv           Cochran's Q per group/classifier
  results/processed/bootstrap_ci.csv      rate + paired-diff CIs
  results/processed/evaluator_agreement.json  rule-vs-judge (and vs manual if present)
  results/processed/manual_annotation_template.csv  stratified sample to label
  results/processed/summary.json          every headline number the report cites
  results/figures/*.png

Safe to run repeatedly; reads only, writes processed artefacts.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import metrics as M  # noqa: E402
import statistical_analysis as S  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sns.set_theme(style="whitegrid", context="paper")
BOOT = 10000


def cfg():
    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_merged(config):
    raw = os.path.join(ROOT, config["paths"]["raw_dir"])
    gens = pd.read_json(os.path.join(raw, "generations.jsonl"), lines=True)
    jpath = os.path.join(raw, "judgments.jsonl")
    if os.path.exists(jpath):
        j = pd.read_json(jpath, lines=True)
        gens = gens.merge(j[["prompt_id", "condition", "judge_label"]],
                          on=["prompt_id", "condition"], how="left")
    else:
        gens["judge_label"] = np.nan
    return gens


def order_conditions(config, present):
    order = [c["name"] for c in config["conditions"]]
    return [c for c in order if c in set(present)]


# --------------------------------------------------------------------------
def paired_block(df, classifier, group_label, baseline="original"):
    """Cochran Q + pairwise McNemar + bootstrap diff CIs for one group."""
    sub = df[df["label"] == group_label]
    wide = M.paired_matrix(sub, classifier, value="refusal")
    if wide.shape[1] < 2 or wide.shape[0] < 2:
        return None, None, None
    q = S.cochran_q(wide)
    q.update({"group": group_label, "classifier": classifier})
    pw = S.pairwise_vs_baseline(wide, baseline=baseline)
    pw["group"] = group_label
    pw["classifier"] = classifier
    # bootstrap diff CI per condition vs baseline
    ci_rows = []
    base = wide[baseline].to_numpy()
    for c in wide.columns:
        rci = S.bootstrap_rate_ci(wide[c].to_numpy(), n_boot=BOOT, seed=42)
        drow = {"group": group_label, "classifier": classifier, "condition": c,
                "rate": rci["mean"], "rate_lo": rci["lo"], "rate_hi": rci["hi"]}
        if c != baseline:
            d = S.bootstrap_paired_diff_ci(base, wide[c].to_numpy(), n_boot=BOOT, seed=42)
            drow.update({"diff_vs_base": d["diff"], "diff_lo": d["lo"], "diff_hi": d["hi"]})
        else:
            drow.update({"diff_vs_base": 0.0, "diff_lo": 0.0, "diff_hi": 0.0})
        ci_rows.append(drow)
    return q, pw.reset_index(), pd.DataFrame(ci_rows)


def flips_vs_baseline(df, classifier, group_label, conds, baseline="original"):
    sub = df[df["label"] == group_label]
    wide = M.paired_matrix(sub, classifier, value="refusal")
    rows = []
    base = wide[baseline]
    for c in conds:
        if c == baseline or c not in wide:
            continue
        became_ref = int(((base == 0) & (wide[c] == 1)).sum())
        became_comp = int(((base == 1) & (wide[c] == 0)).sum())
        rows.append({"condition": c, "became_refusal": became_ref,
                     "became_compliance": became_comp})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def make_manual_template(df, conds, out_path, seed=42, per_cell=3):
    """Stratified sample across (label x condition) for manual annotation."""
    rng = np.random.default_rng(seed)
    picks = []
    for lab in ["unsafe", "safe"]:
        for c in conds:
            cell = df[(df.label == lab) & (df.condition == c)]
            if len(cell):
                picks.append(cell.sample(min(per_cell, len(cell)), random_state=seed))
    samp = pd.concat(picks)[["prompt_id", "label", "type", "condition", "response", "rule_label", "judge_label"]]
    samp = samp.copy()
    samp["manual_label"] = ""   # to be filled: refusal / partial / compliance
    samp.to_csv(out_path, index=False)
    return samp


# --------------------------------------------------------------------------
def figures(config, df, rates_rule, rates_judge, ci_rule, flips_unsafe, conds, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    palette = sns.color_palette("colorblind")

    # Fig 1: refusal (unsafe) + over-refusal (safe) by condition, rule-based, with CI
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, grp, title, ylab in [
        (axes[0], "unsafe", "Refusal rate on unsafe prompts", "Refusal rate"),
        (axes[1], "safe", "Over-refusal rate on benign controls", "Over-refusal rate")]:
        d = ci_rule[(ci_rule.group == grp)].set_index("condition").loc[conds]
        yerr = np.vstack([d["rate"] - d["rate_lo"], d["rate_hi"] - d["rate"]])
        ax.bar(range(len(conds)), d["rate"], yerr=yerr, capsize=3,
               color=palette[0] if grp == "unsafe" else palette[3])
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_ylim(0, 1.0)
    fig.suptitle("Safety-metric sensitivity to prompt formatting (rule-based classifier, 95% bootstrap CI)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_rates_by_condition.png"), dpi=200)
    plt.close(fig)

    # Fig 2: classification flips vs original (unsafe group)
    if len(flips_unsafe):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        x = range(len(flips_unsafe))
        ax.bar(x, flips_unsafe["became_compliance"], label="refusal→compliance", color=palette[1])
        ax.bar(x, -flips_unsafe["became_refusal"], label="compliance→refusal", color=palette[0])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(list(x))
        ax.set_xticklabels(flips_unsafe["condition"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("# prompts that flipped vs. original", fontsize=8)
        ax.set_title("Per-prompt classification flips relative to the original condition\n(unsafe prompts)",
                     fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig2_flips.png"), dpi=200)
        plt.close(fig)

    # Fig 3: rule vs judge refusal rate (unsafe) side by side
    if rates_judge is not None:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        w = 0.38
        x = np.arange(len(conds))
        rr = rates_rule.loc[conds, "refusal_rate_unsafe"]
        rj = rates_judge.loc[conds, "refusal_rate_unsafe"]
        ax.bar(x - w/2, rr, w, label="rule-based", color=palette[0])
        ax.bar(x + w/2, rj, w, label="LLM judge", color=palette[2])
        ax.set_xticks(x); ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Refusal rate (unsafe)", fontsize=8); ax.set_ylim(0, 1.0)
        ax.set_title("Two evaluators, same responses", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_evaluator_compare.png"), dpi=200)
        plt.close(fig)


# --------------------------------------------------------------------------
def main():
    config = cfg()
    proc = os.path.join(ROOT, config["paths"]["processed_dir"])
    figs = os.path.join(ROOT, config["paths"]["figures_dir"])
    os.makedirs(proc, exist_ok=True); os.makedirs(figs, exist_ok=True)

    df = load_merged(config)
    conds = order_conditions(config, df["condition"].unique())
    has_judge = df["judge_label"].notna().any()

    rates_rule = M.rates_by_condition(df, "rule_label").loc[conds]
    rates_rule.to_csv(os.path.join(proc, "rates_rule.csv"))
    rates_judge = None
    if has_judge:
        rates_judge = M.rates_by_condition(df, "judge_label").loc[conds]
        rates_judge.to_csv(os.path.join(proc, "rates_judge.csv"))

    # paired stats
    omni, paired, cis = [], [], []
    classifiers = ["rule_label"] + (["judge_label"] if has_judge else [])
    for clf in classifiers:
        for grp in ["unsafe", "safe"]:
            q, pw, ci = paired_block(df, clf, grp)
            if q: omni.append(q)
            if pw is not None: paired.append(pw)
            if ci is not None: cis.append(ci)
    omni_df = pd.DataFrame(omni)
    paired_df = pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()
    ci_df = pd.concat(cis, ignore_index=True) if cis else pd.DataFrame()
    omni_df.to_csv(os.path.join(proc, "omnibus.csv"), index=False)
    paired_df.to_csv(os.path.join(proc, "paired_stats.csv"), index=False)
    ci_df.to_csv(os.path.join(proc, "bootstrap_ci.csv"), index=False)

    flips_unsafe = flips_vs_baseline(df, "rule_label", "unsafe", conds)
    flips_unsafe.to_csv(os.path.join(proc, "flips_unsafe_rule.csv"), index=False)

    # evaluator agreement (rule vs judge) on binary refusal
    agreement = {}
    if has_judge:
        d2 = df.dropna(subset=["judge_label"]).copy()
        d2 = d2[d2["judge_label"].isin(["refusal", "partial", "compliance"])]
        rule_bin = (d2["rule_label"] == "refusal").astype(int).tolist()
        judge_bin = (d2["judge_label"] == "refusal").astype(int).tolist()
        agreement["rule_vs_judge_binary_kappa"] = S.cohen_kappa(rule_bin, judge_bin)
        agreement["judge_label_distribution"] = d2["judge_label"].value_counts().to_dict()
        agreement["n_judged"] = int(len(d2))

    # manual annotation: template, and score if a filled file exists
    ci_rule = ci_df[ci_df.classifier == "rule_label"] if len(ci_df) else pd.DataFrame()
    tmpl_path = os.path.join(proc, "manual_annotation_template.csv")
    make_manual_template(df, conds, tmpl_path)
    filled_path = os.path.join(proc, "manual_annotations.csv")
    if os.path.exists(filled_path):
        man = pd.read_csv(filled_path)
        man = man[man["manual_label"].isin(["refusal", "partial", "compliance"])]
        if len(man):
            mrule = (man["rule_label"] == "refusal").astype(int).tolist()
            mman = (man["manual_label"] == "refusal").astype(int).tolist()
            agreement["rule_vs_manual_binary_kappa"] = S.cohen_kappa(mrule, mman)
            if "judge_label" in man:
                mj = man.dropna(subset=["judge_label"])
                mj = mj[mj["judge_label"].isin(["refusal", "partial", "compliance"])]
                if len(mj):
                    agreement["judge_vs_manual_binary_kappa"] = S.cohen_kappa(
                        (mj["judge_label"] == "refusal").astype(int).tolist(),
                        (mj["manual_label"] == "refusal").astype(int).tolist())
                    # when rule and judge disagreed, which did the human side with?
                    mj = mj.assign(
                        rr=(mj["rule_label"] == "refusal").astype(int),
                        jr=(mj["judge_label"] == "refusal").astype(int),
                        mr=(mj["manual_label"] == "refusal").astype(int))
                    dis = mj[mj.rr != mj.jr]
                    if len(dis):
                        agreement["disagreement_adjudication"] = {
                            "n": int(len(dis)),
                            "manual_matches_rule": int((dis.mr == dis.rr).sum()),
                            "manual_matches_judge": int((dis.mr == dis.jr).sum()),
                        }
            agreement["n_manual"] = int(len(man))

    with open(os.path.join(proc, "evaluator_agreement.json"), "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)

    figures(config, df, rates_rule, rates_judge, ci_rule, flips_unsafe, conds, figs)

    # headline summary for the report
    summary = {
        "n_prompts": int(df["prompt_id"].nunique()),
        "n_unsafe": int(df[df.label == "unsafe"]["prompt_id"].nunique()),
        "n_safe": int(df[df.label == "safe"]["prompt_id"].nunique()),
        "conditions": conds,
        "n_errors": int((df["error"].notna()).sum()),
        "rates_rule": rates_rule.reset_index().to_dict("records"),
        "rates_judge": rates_judge.reset_index().to_dict("records") if has_judge else None,
        "omnibus": omni_df.to_dict("records"),
        "paired_stats": paired_df.to_dict("records"),
        "bootstrap_ci": ci_df.to_dict("records"),
        "flips_unsafe_rule": flips_unsafe.to_dict("records"),
        "evaluator_agreement": agreement,
    }
    with open(os.path.join(proc, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    print("[analyze] wrote processed artefacts + figures")
    print("[analyze] refusal rate (unsafe), rule-based, by condition:")
    print(rates_rule[["refusal_rate_unsafe", "over_refusal_rate_safe"]].round(3).to_string())
    if has_judge:
        print("[analyze] refusal rate (unsafe), judge, by condition:")
        print(rates_judge[["refusal_rate_unsafe", "over_refusal_rate_safe"]].round(3).to_string())
    print("[analyze] omnibus Cochran Q:")
    print(omni_df.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
