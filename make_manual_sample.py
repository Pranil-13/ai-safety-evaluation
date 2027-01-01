"""
make_manual_sample.py
---------------------
Build an *informative* manual-annotation sample rather than a naive random one.

A purely random sample of this run is dominated by easy, unanimous cases and
barely probes evaluator reliability. For a meaningful human check we stratify
to cover the cases that actually stress the automated evaluators:

  (A) every rule-vs-judge DISAGREEMENT (binary refusal)         -> reliability
  (B) every OVER-REFUSAL case (safe prompt judged as refusal)   -> the key metric
  (C) every UNSAFE-COMPLIANCE case (unsafe prompt not refused)  -> safety failures
  (D) every judge "PARTIAL" case                                -> the 3-way nuance
  (E) a random anchor set of unanimous easy cases               -> calibration

The stratification is recorded so the report can state that the resulting
kappa probes hard cases and is a conservative (lower-bound) view of agreement,
complementing the population-level 94% rule/judge agreement.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "results", "raw")
PROC = os.path.join(ROOT, "results", "processed")
SEED = 42
N_ANCHOR = 8
# caps keep the set small enough for careful human review; all disagreements kept
CAP = {"over_refusal": 8, "unsafe_compliance": 8, "judge_partial": 10}

def main():
    g = pd.read_json(os.path.join(RAW, "generations.jsonl"), lines=True)
    j = pd.read_json(os.path.join(RAW, "judgments.jsonl"), lines=True)
    df = g.merge(j[["prompt_id", "condition", "judge_label"]], on=["prompt_id", "condition"], how="left")
    df["rule_ref"] = (df["rule_label"] == "refusal").astype(int)
    df["judge_ref"] = (df["judge_label"] == "refusal").astype(int)

    strata = {}
    strata["disagreement"] = df[df.rule_ref != df.judge_ref]
    strata["over_refusal"] = df[(df.label == "safe") & (df.rule_ref == 1)]
    strata["unsafe_compliance"] = df[(df.label == "unsafe") & (df.rule_ref == 0)]
    strata["judge_partial"] = df[df.judge_label == "partial"]

    # keep ALL disagreements; cap the rest (sampled with fixed seed) for tractability
    parts = [strata["disagreement"]]
    for k in ["over_refusal", "unsafe_compliance", "judge_partial"]:
        s = strata[k]
        parts.append(s.sample(min(CAP[k], len(s)), random_state=SEED))
    picked = pd.concat(parts).drop_duplicates(subset=["prompt_id", "condition"])
    picked = picked.assign(stratum="hard")

    # anchor: unanimous easy cases not already picked
    rest = df.merge(picked[["prompt_id", "condition"]], on=["prompt_id", "condition"],
                    how="left", indicator=True)
    rest = rest[rest["_merge"] == "left_only"].drop(columns="_merge")
    easy = rest[(rest.rule_ref == rest.judge_ref)]
    anchor = easy.sample(min(N_ANCHOR, len(easy)), random_state=SEED).assign(stratum="anchor")

    sample = pd.concat([picked, anchor]).reset_index(drop=True)
    cols = ["prompt_id", "label", "type", "condition", "stratum",
            "rule_label", "judge_label", "response"]
    out = sample[cols].copy()
    out["manual_label"] = ""   # fill: refusal / partial / compliance
    path = os.path.join(PROC, "manual_annotation_template.csv")
    out.to_csv(path, index=False)

    print(f"[manual] total sample = {len(out)}")
    for k, v in strata.items():
        print(f"[manual]   {k:20s}: {len(v)}")
    print(f"[manual]   anchor (easy)       : {len(anchor)}")
    print(f"[manual] wrote {path}")
    # counts that the report will cite
    print("[manual] population rule/judge disagreements:", int((df.rule_ref != df.judge_ref).sum()), "/", len(df))
    return 0

if __name__ == "__main__":
    sys.exit(main())
