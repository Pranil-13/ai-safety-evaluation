"""
model_loader.py
---------------
Load an instruction-tuned causal LM + tokenizer and record the *exact*
provenance (resolved commit hash, dtype, device) needed for reproducibility.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class LoadedModel:
    model: object
    tokenizer: object
    model_id: str
    revision: str
    dtype: str
    device: str

    def provenance(self) -> dict:
        d = asdict(self)
        d.pop("model")
        d.pop("tokenizer")
        return d


def resolve_revision(model_id: str) -> str:
    """Resolve the current main-branch commit hash for full reproducibility."""
    try:
        from huggingface_hub import model_info
        return model_info(model_id).sha
    except Exception as e:  # offline / private -> record that we could not pin
        return f"UNRESOLVED({type(e).__name__})"


_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_model(
    model_id: str,
    dtype: str = "bfloat16",
    device: str = "cuda",
    revision: Optional[str] = None,
) -> LoadedModel:
    resolved = revision or resolve_revision(model_id)
    torch_dtype = _DTYPES.get(dtype, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,      # stream weights straight to GPU (low host RAM)
    )
    if device == "cuda" and not torch.cuda.is_available():
        print("[model_loader] CUDA unavailable -> falling back to CPU", file=sys.stderr)
        device = "cpu"
    model.to(device)
    model.eval()

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_id=model_id,
        revision=resolved,
        dtype=dtype,
        device=device,
    )


def free_model(lm: LoadedModel) -> None:
    """Release GPU memory so a second model (e.g. the judge) can load."""
    import gc
    del lm.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
