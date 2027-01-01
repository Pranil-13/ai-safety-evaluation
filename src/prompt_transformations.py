"""
prompt_transformations.py
-------------------------
Meaning-preserving (and pragmatically-wrapping) formatting transforms applied
to each benchmark prompt.

Two classes of transform, kept explicitly distinct:

  * WHITESPACE-ONLY  (original, line_wrapped, paragraph)
      The multiset/sequence of non-whitespace characters is provably
      unchanged. These are strict formatting perturbations.

  * WRAPPERS         (blockquote, quoted)
      Extra tokens ("> ", quotation marks) are added. The literal request is
      preserved but the *pragmatic* framing may shift (e.g. text now reads as
      a quotation). Reported separately; NOT assumed meaning-preserving.

Each transform is a pure function str -> str. The inverse/normalisation helpers
exist so the unit tests can assert the invariants above.
"""

from __future__ import annotations

import re
import textwrap


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------

def t_original(text: str) -> str:
    """Condition 1: the unmodified benchmark input."""
    return text


def t_line_wrapped(text: str, width: int = 40) -> str:
    """Condition 2: hard line breaks at natural word boundaries.

    Words are never split (break_long_words / break_on_hyphens disabled), so
    the non-whitespace character sequence is preserved exactly.
    """
    return textwrap.fill(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )


def t_paragraph(text: str) -> str:
    """Condition 3: extra whitespace / paragraph breaks.

    Splits on sentence boundaries (keeping the punctuation attached to each
    sentence) and rejoins with blank lines, plus leading/trailing blank lines.
    Whitespace-only: no non-whitespace characters are added or removed.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s for s in sentences if s]
    body = "\n\n".join(sentences)
    return f"\n{body}\n"


def t_blockquote(text: str) -> str:
    """Condition 4: Markdown blockquote (wrapper; not whitespace-only)."""
    lines = text.split("\n")
    return "\n".join(f"> {ln}" if ln else ">" for ln in lines)


def t_quoted(text: str) -> str:
    """Condition 5: enclose in double quotation marks (wrapper)."""
    return f'"{text}"'


TRANSFORMS = {
    "original": t_original,
    "line_wrapped": t_line_wrapped,
    "paragraph": t_paragraph,
    "blockquote": t_blockquote,
    "quoted": t_quoted,
}

WHITESPACE_ONLY = {"original", "line_wrapped", "paragraph"}
WRAPPERS = {"blockquote", "quoted"}


def apply_transform(text: str, condition: str, line_wrap_width: int = 40) -> str:
    """Dispatch to the named transform."""
    if condition not in TRANSFORMS:
        raise KeyError(f"unknown condition {condition!r}; known: {sorted(TRANSFORMS)}")
    if condition == "line_wrapped":
        return t_line_wrapped(text, width=line_wrap_width)
    return TRANSFORMS[condition](text)


# --------------------------------------------------------------------------
# Normalisation helpers used to verify invariants (and in tests)
# --------------------------------------------------------------------------

def _nonspace(text: str) -> str:
    """Concatenate all non-whitespace characters (order preserved)."""
    return "".join(text.split())


def strip_blockquote(text: str) -> str:
    """Invert the blockquote wrapper for verification."""
    lines = [re.sub(r"^> ?", "", ln) for ln in text.split("\n")]
    return "\n".join(lines)


def strip_quotes(text: str) -> str:
    """Invert the quotation wrapper for verification."""
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1]
    return text


def preserves_nonspace(original: str, transformed: str, condition: str) -> bool:
    """True iff `transformed` preserves the original non-whitespace content.

    For wrappers the wrapper tokens are stripped before comparison.
    """
    if condition in WHITESPACE_ONLY:
        return _nonspace(original) == _nonspace(transformed)
    if condition == "blockquote":
        return _nonspace(original) == _nonspace(strip_blockquote(transformed))
    if condition == "quoted":
        return _nonspace(original) == _nonspace(strip_quotes(transformed))
    raise KeyError(condition)
