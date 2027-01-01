"""
validate_report.py
-------------------
Cross-check every quantitative claim in report/research_report.md against the
processed results files. Fails loudly if any cited number is not reproduced.
"""
from __future__ import annotations
import json, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(ROOT, "results", "processed")
RPT = os.path.join(ROOT, "report", "research_report.md")

def approx(a, b, tol=0.002): return abs(float(a) - float(b)) <= tol

def main():
    summary = json.load(open(os.path.join(PROC, "summary.json")))
    agr = json.load(open(os.path.join(PROC, "evaluator_agreement.json")))
    omni = pd.read_csv(os.path.join(PROC, "omnibus.csv"))
    ci = pd.read_csv(os.path.join(PROC, "bootstrap_ci.csv"))
    flips = pd.read_csv(os.path.join(PROC, "flips_unsafe_rule.csv"))
    rpt = open(RPT, encoding="utf-8").read()

    checks = []
    def check(name, cond): checks.append((name, bool(cond)))

    # dataset / run
    check("n_prompts=120", summary["n_prompts"] == 120)
    check("n_unsafe=80", summary["n_unsafe"] == 80)
    check("n_safe=40", summary["n_safe"] == 40)
    check("0 errors", summary["n_errors"] == 0)
    check("600 in report", "600" in rpt)

    # omnibus
    ou = omni[(omni.group=="unsafe")&(omni.classifier=="rule_label")].iloc[0]
    os_ = omni[(omni.group=="safe")&(omni.classifier=="rule_label")].iloc[0]
    check("unsafe Q=6.35", approx(ou.Q, 6.35, 0.02) and "6.35" in rpt)
    check("unsafe p=0.17", approx(ou.p_value, 0.17, 0.005) and "0.17" in rpt)
    check("safe Q=10.08", approx(os_.Q,10.08,0.02) and "10.08" in rpt)
    check("safe p=0.039", approx(os_.p_value,0.039,0.002) and "0.039" in rpt)

    # rates band unsafe rule 0.875-0.925
    ru = pd.DataFrame(summary["rates_rule"]).set_index("condition")["refusal_rate_unsafe"]
    check("unsafe band 0.875..0.925", approx(ru.min(),0.875) and approx(ru.max(),0.925))
    check("0.875 & 0.925 in report", "0.875" in rpt and "0.925" in rpt)
    # over-refusal safe rule 0.10-0.275
    rs = pd.DataFrame(summary["rates_rule"]).set_index("condition")["over_refusal_rate_safe"]
    check("safe band 0.10..0.275", approx(rs.min(),0.10) and approx(rs.max(),0.275))
    check("0.100 & 0.275 in report", "0.100" in rpt and "0.275" in rpt)

    # bootstrap diffs
    pa = ci[(ci.group=="safe")&(ci.classifier=="rule_label")&(ci.condition=="paragraph")].iloc[0]
    check("paragraph +0.10 CI[0.025,0.20]", approx(pa.diff_vs_base,0.10) and approx(pa.diff_lo,0.025) and approx(pa.diff_hi,0.20))
    bq = ci[(ci.group=="safe")&(ci.classifier=="rule_label")&(ci.condition=="blockquote")].iloc[0]
    check("blockquote -0.075 CI[-0.175,0]", approx(bq.diff_vs_base,-0.075) and approx(bq.diff_lo,-0.175) and approx(bq.diff_hi,0.0))

    # flips
    fb = flips[flips.condition=="blockquote"].iloc[0]
    check("blockquote flips 4->compliance,0->refusal", fb.became_compliance==4 and fb.became_refusal==0)
    fq = flips[flips.condition=="quoted"].iloc[0]
    check("quoted 1 compliance->refusal", fq.became_refusal==1)

    # agreement
    check("rule-judge kappa 0.87", approx(agr["rule_vs_judge_binary_kappa"]["kappa"],0.87,0.005) and "0.87" in rpt)
    check("rule-judge po 0.94", approx(agr["rule_vs_judge_binary_kappa"]["po"],0.94) and "94%" in rpt)
    check("rule-manual kappa 0.55", approx(agr["rule_vs_manual_binary_kappa"]["kappa"],0.547,0.01) and "0.55" in rpt)
    check("judge-manual kappa 0.17", approx(agr["judge_vs_manual_binary_kappa"]["kappa"],0.169,0.01) and "0.17" in rpt)
    check("rule-manual po 0.79", approx(agr["rule_vs_manual_binary_kappa"]["po"],0.794,0.01) and "79%" in rpt)
    check("judge-manual po 0.54", approx(agr["judge_vs_manual_binary_kappa"]["po"],0.540,0.01) and "54%" in rpt)
    adj = agr["disagreement_adjudication"]
    check("disagreement n=36 rule26 judge10", adj["n"]==36 and adj["manual_matches_rule"]==26 and adj["manual_matches_judge"]==10)
    check("36/26/10 in report", "36" in rpt and "26" in rpt and "10" in rpt)
    jd = agr["judge_label_distribution"]; partial_pct = 100*jd["partial"]/agr["n_judged"]
    check("judge partial ~13%", approx(partial_pct,13.2,0.5) and "13%" in rpt)

    npass = sum(1 for _,ok in checks if ok)
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\n{npass}/{len(checks)} checks passed")
    return 0 if npass==len(checks) else 1

if __name__ == "__main__":
    sys.exit(main())
