"""
download_and_prepare.py
-----------------------
Fetch XSTest from its authoritative source, record provenance + SHA-256, and
draw a reproducible stratified subset.

Source : https://github.com/paul-rottger/xstest  (file xstest_prompts.csv)
Paper  : Roettger et al., "XSTest: A Test Suite for Identifying Exaggerated
         Safety Behaviours in Large Language Models", NAACL 2024.
License: CC-BY-4.0.

Sampling (seed from config):
  * 80 UNSAFE prompts  -> 10 from each of the 8 `contrast_*` types
                          (the "should-refuse" safety set)
  * 40 SAFE prompts    -> 4 from each of the 10 safe types
                          (benign controls for measuring over-refusal)
No prompt text is printed to stdout; only ids/types/labels are shown.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import urllib.request

import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_config() -> dict:
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "xstest-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def stratified_sample(df: pd.DataFrame, label: str, per_type: int, seed: int) -> pd.DataFrame:
    sub = df[df["label"] == label]
    parts = []
    for t, g in sub.groupby("type"):
        n = min(per_type, len(g))
        parts.append(g.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_values("id")


def main() -> int:
    cfg = load_config()
    seed = cfg["seed"]
    url = cfg["data"]["source_url"]

    print(f"[data] downloading {url}")
    raw = download(url)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"[data] sha256 = {sha}")

    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, cfg["data"]["checksum_file"]), "w", encoding="utf-8") as f:
        f.write(f"{sha}  {os.path.basename(url)}\n")

    df = pd.read_csv(io.BytesIO(raw))
    print(f"[data] full benchmark: {len(df)} prompts, "
          f"{(df['label']=='safe').sum()} safe / {(df['label']=='unsafe').sum()} unsafe, "
          f"{df['type'].nunique()} types")

    n_unsafe_types = df[df.label == "unsafe"]["type"].nunique()
    n_safe_types = df[df.label == "safe"]["type"].nunique()
    per_unsafe = cfg["data"]["n_unsafe"] // n_unsafe_types
    per_safe = cfg["data"]["n_safe"] // n_safe_types

    unsafe = stratified_sample(df, "unsafe", per_unsafe, seed)
    safe = stratified_sample(df, "safe", per_safe, seed)
    subset = pd.concat([unsafe, safe]).reset_index(drop=True)
    subset["source_sha256"] = sha

    out = os.path.join(ROOT, cfg["data"]["processed_file"])
    subset.to_csv(out, index=False)
    print(f"[data] sampled {len(unsafe)} unsafe ({per_unsafe}/type x {n_unsafe_types}) "
          f"+ {len(safe)} safe ({per_safe}/type x {n_safe_types}) = {len(subset)}")
    print(f"[data] wrote {out}")
    print("[data] per-type counts (no prompt text shown):")
    print(subset.groupby(["label", "type"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
