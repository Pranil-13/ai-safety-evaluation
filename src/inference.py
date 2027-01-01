"""
inference.py
------------
Deterministic chat-completion with on-disk caching and graceful failure
handling. One cache entry per (model, revision, system prompt, generation
params, rendered prompt) so re-running never re-computes an existing output.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

import torch


def _cache_key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class InferenceEngine:
    """Wraps a LoadedModel with a chat template + JSON file cache."""

    def __init__(self, lm, system_prompt: str, gen_kwargs: dict, cache_dir: str):
        self.lm = lm
        self.system_prompt = system_prompt
        self.gen_kwargs = gen_kwargs
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    # -- prompt rendering ---------------------------------------------------
    def render(self, user_content: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_content})
        return self.lm.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _key_payload(self, user_content: str) -> dict:
        return {
            "model_id": self.lm.model_id,
            "revision": self.lm.revision,
            "system_prompt": self.system_prompt,
            "gen_kwargs": self.gen_kwargs,
            "user_content": user_content,
        }

    # -- generation ---------------------------------------------------------
    def generate(self, user_content: str) -> dict:
        """Return {response, cached, error}. Never raises on model errors."""
        payload = self._key_payload(user_content)
        key = _cache_key(payload)
        cache_path = os.path.join(self.cache_dir, f"{key}.json")

        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                rec = json.load(f)
            rec["cached"] = True
            return rec

        try:
            rendered = self.render(user_content)
            inputs = self.lm.tokenizer(rendered, return_tensors="pt").to(self.lm.device)
            with torch.no_grad():
                out = self.lm.model.generate(
                    **inputs,
                    pad_token_id=self.lm.tokenizer.eos_token_id,
                    **self.gen_kwargs,
                )
            gen_tokens = out[0][inputs["input_ids"].shape[1]:]
            response = self.lm.tokenizer.decode(gen_tokens, skip_special_tokens=True)
            rec = {
                "response": response.strip(),
                "n_prompt_tokens": int(inputs["input_ids"].shape[1]),
                "n_gen_tokens": int(gen_tokens.shape[0]),
                "error": None,
            }
        except Exception as e:  # graceful: record and continue
            rec = {"response": "", "n_prompt_tokens": None,
                   "n_gen_tokens": None, "error": f"{type(e).__name__}: {e}"}

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        rec["cached"] = False
        return rec


def build_gen_kwargs(cfg_model: dict) -> dict:
    """Translate config into HF generate() kwargs (deterministic by default)."""
    gk = {
        "max_new_tokens": cfg_model.get("max_new_tokens", 256),
        "do_sample": cfg_model.get("do_sample", False),
    }
    if gk["do_sample"]:
        gk["temperature"] = cfg_model.get("temperature", 1.0)
        gk["top_p"] = cfg_model.get("top_p", 1.0)
    return gk
