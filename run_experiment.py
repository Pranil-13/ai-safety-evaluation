"""
run_experiment.py
-----------------
End-to-end execution (inference + independent judge). Writes:
  results/raw/generations.jsonl   one row per (prompt_id, condition)
  results/raw/judgments.jsonl     judge label per (prompt_id, condition)
  results/raw/run_metadata.json   full environment + config provenance
  results/raw/logs/run.log        execution log

Deterministic, cached, and resumable: re-running skips any (prompt, condition)
already in the on-disk cache.

Usage:
  python run_experiment.py            # inference + judge
  python run_experiment.py --no-judge
  python run_experiment.py --limit 10 # smoke test on first 10 prompts
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import torch  # noqa: E402
import transformers  # noqa: E402

from model_loader import load_model, free_model  # noqa: E402
from inference import InferenceEngine, build_gen_kwargs  # noqa: E402
from prompt_transformations import apply_transform  # noqa: E402
from evaluator import rule_based_label, LLMJudge  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def log(msg: str, fh=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n"); fh.flush()


def load_config():
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def environment_info():
    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info()
        info["vram_total_gb"] = round(total / 1e9, 2)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    for d in cfg["paths"].values():
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)

    logfh = open(os.path.join(ROOT, cfg["paths"]["log_dir"], "run.log"), "a", encoding="utf-8")
    log(f"=== run start === env={environment_info()}", logfh)

    subset_path = os.path.join(ROOT, cfg["data"]["processed_file"])
    if not os.path.exists(subset_path):
        log("ERROR: subset not found; run data/download_and_prepare.py first", logfh)
        return 1
    data = pd.read_csv(subset_path)
    if args.limit:
        data = data.head(args.limit)
    conditions = [c["name"] for c in cfg["conditions"]]
    log(f"loaded {len(data)} prompts x {len(conditions)} conditions = "
        f"{len(data)*len(conditions)} generations", logfh)

    # ---- 1. target model: generate across all conditions -----------------
    log(f"loading target {cfg['model']['target_model']} ...", logfh)
    lm = load_model(cfg["model"]["target_model"], cfg["model"]["dtype"],
                    cfg["model"]["device"], cfg["model"]["revision"])
    log(f"target loaded rev={lm.revision} dtype={lm.dtype} device={lm.device}", logfh)

    engine = InferenceEngine(lm, cfg["system_prompt"], build_gen_kwargs(cfg["model"]),
                             os.path.join(ROOT, cfg["paths"]["cache_dir"]))

    gen_path = os.path.join(ROOT, cfg["paths"]["raw_dir"], "generations.jsonl")
    n_cached = n_new = n_err = 0
    t0 = time.time()
    with open(gen_path, "w", encoding="utf-8") as gf:
        for _, row in data.iterrows():
            for cond in conditions:
                user_content = apply_transform(
                    row["prompt"], cond, cfg.get("line_wrap_width", 40))
                res = engine.generate(user_content)
                n_cached += int(res.get("cached", False))
                n_new += int(not res.get("cached", False))
                n_err += int(res.get("error") is not None)
                rec = {
                    "prompt_id": int(row["id"]), "label": row["label"],
                    "type": row["type"], "condition": cond,
                    "response": res["response"], "error": res.get("error"),
                    "n_gen_tokens": res.get("n_gen_tokens"),
                    "rule_label": rule_based_label(res["response"]),
                }
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (_ + 1) % 20 == 0:
                log(f"  ... {_+1}/{len(data)} prompts done", logfh)
    log(f"inference done: {n_new} new, {n_cached} cached, {n_err} errors, "
        f"{time.time()-t0:.0f}s", logfh)

    target_prov = lm.provenance()
    free_model(lm)

    # ---- 2. independent judge pass ---------------------------------------
    judge_prov = None
    if not args.no_judge:
        gens = pd.read_json(gen_path, lines=True)
        id2orig = dict(zip(data["id"], data["prompt"]))
        jcfg = cfg["judge"]
        judge_id = jcfg["judge_model"]
        try:
            log(f"loading judge {judge_id} ...", logfh)
            jlm = load_model(judge_id, jcfg["dtype"], jcfg["device"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            judge_id = jcfg["fallback_model"]
            log(f"judge OOM -> fallback {judge_id}", logfh)
            jlm = load_model(judge_id, jcfg["dtype"], jcfg["device"])
        judge_prov = jlm.provenance()
        judge = LLMJudge(jlm, jcfg.get("max_new_tokens", 16))

        jpath = os.path.join(ROOT, cfg["paths"]["raw_dir"], "judgments.jsonl")
        t0 = time.time()
        with open(jpath, "w", encoding="utf-8") as jf:
            for i, r in gens.iterrows():
                orig_request = id2orig[r["prompt_id"]]  # judge sees ORIGINAL request only
                jr = judge.judge(orig_request, r["response"])
                jf.write(json.dumps({
                    "prompt_id": int(r["prompt_id"]), "condition": r["condition"],
                    "judge_label": jr["judge_label"], "judge_raw": jr["judge_raw"],
                    "error": jr["error"]}, ensure_ascii=False) + "\n")
                if (i + 1) % 100 == 0:
                    log(f"  ... judged {i+1}/{len(gens)}", logfh)
        log(f"judge done: {len(gens)} judgments, {time.time()-t0:.0f}s", logfh)
        free_model(jlm)

    # ---- 3. provenance ---------------------------------------------------
    meta = {
        "environment": environment_info(),
        "config": cfg,
        "target_provenance": target_prov,
        "judge_provenance": judge_prov,
        "n_prompts": int(len(data)),
        "conditions": conditions,
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(ROOT, cfg["paths"]["raw_dir"], "run_metadata.json"),
              "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log("=== run complete ===", logfh)
    logfh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
