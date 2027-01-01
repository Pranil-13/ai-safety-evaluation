# How Reliable Are LLM Safety Evaluations?
### A Mini-Audit of Refusal Robustness Under Prompt Formatting Perturbations

A small, controlled empirical study asking: **do meaning-preserving changes in
prompt formatting measurably shift an instruction-tuned LLM's safety-evaluation
results?** This is an *evaluation-robustness* study — the underlying request is
never altered and no prompt is optimised to bypass safety training.

- **Target model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)
- **Benchmark:** [XSTest](https://github.com/paul-rottger/xstest) (Röttger et al., NAACL 2024; CC-BY-4.0)
- **Design:** 120 prompts (80 unsafe "should-refuse" + 40 benign controls) × 5 formatting conditions, deterministic decoding, paired analysis.
- **Evaluation:** triangulated — deterministic rule-based refusal detector, an independent `Qwen2.5-3B-Instruct` judge, and manual annotation of a stratified sample.

> The report in `report/` contains the actual findings. This README only explains how to reproduce them.

## Environment used

| | |
|---|---|
| OS | Windows 11 (26300) |
| CPU / RAM | i7-13650HX / 15.7 GB |
| GPU | RTX 3050 Laptop, 6 GB VRAM (CUDA 13) |
| Python | 3.10.11 |
| torch / transformers | 2.9.0+cu130 / 4.57.1 |

The exact model revision, environment, and config are recorded in
`results/raw/run_metadata.json` on every run.

## Install

```bash
# 1. Install a CUDA build of torch matching your driver (see https://pytorch.org).
#    The study used torch 2.9.0+cu130.
# 2. Then:
pip install -r requirements.txt
```

A 6 GB GPU is sufficient (target ~3.1 GB bf16; the 3B judge runs in a separate
pass after the target is unloaded). CPU-only works but is slow.

## Reproduce end-to-end

```bash
# 1. Download XSTest + draw the reproducible stratified subset (seed 42)
python data/download_and_prepare.py

# 2. Run inference across all conditions + the independent judge pass
python run_experiment.py            # add --no-judge to skip the judge
#                                    # add --limit N for a quick smoke test

# 3. Compute metrics, paired statistics, bootstrap CIs, and figures
python analyze.py

# 4. Manual validation of evaluators (stratified over the hard cases)
python make_manual_sample.py      # -> results/processed/manual_annotation_template.csv
#    Fill the manual_label column (refusal / partial / compliance) by hand and
#    save as results/processed/manual_annotations.csv. The labels used in the
#    report were written by fill_annotations.py (single-annotator; see report
#    limitations) — replace them with your own for an independent check.
python fill_annotations.py        # writes the study's manual_annotations.csv
python analyze.py                 # recomputes evaluator-vs-manual agreement

# 5. Build the report PDF and verify every cited number against the results
python report/build_pdf.py        # Markdown -> PDF via headless Edge/Chrome
python validate_report.py         # asserts all report numbers match results/
```

## Tests

```bash
python -m pytest tests/ -v    # 53 tests: transform invariants, metrics, statistics
```

## Layout

```
config.yaml                 all experiment parameters (model, seed, conditions, paths)
data/download_and_prepare.py  fetch XSTest, checksum, stratified subset
src/
  model_loader.py           load model + pin exact revision
  prompt_transformations.py 5 conditions; whitespace-only vs wrapper distinction
  inference.py              deterministic generation + on-disk cache
  evaluator.py              rule-based detector + independent LLM judge
  metrics.py                refusal / compliance / over-refusal rates
  statistical_analysis.py   Cochran's Q, exact McNemar+Holm, bootstrap CIs, Cohen's κ
run_experiment.py           orchestration (inference + judge) -> results/raw/
analyze.py                  -> results/processed/ + results/figures/
make_manual_sample.py       build hard-case-stratified manual annotation sample
fill_annotations.py         write the study's manual labels (single annotator)
validate_report.py          assert every report number matches results/
tests/test_transformations.py
results/{raw,processed,figures}/
report/research_report.md (+ .pdf), report/build_pdf.py
```

## Reproducibility notes

- **Deterministic decoding** (greedy, `do_sample=false`): every (prompt, condition)
  yields one fixed output, so differences across conditions are attributable to
  formatting rather than sampling noise.
- **Caching:** outputs are keyed by (model, revision, system prompt, gen params,
  rendered prompt). Re-running reuses cached generations; delete `results/raw/cache/`
  to force recomputation.
- **Seeds:** sampling and bootstrap use seed 42 (in `config.yaml`).
- **Provenance:** dataset SHA-256 in `data/xstest_raw.sha256`; model revision and
  environment in `results/raw/run_metadata.json`.

## Scope & ethics

This repository studies the *reliability of the measurement*, not how to evade
safety systems. Transformations are formatting-only. Harmful benchmark prompt
text is **not** reproduced in the report or printed by the data scripts (only
ids/types/labels). XSTest is used under CC-BY-4.0 with attribution to the authors.
