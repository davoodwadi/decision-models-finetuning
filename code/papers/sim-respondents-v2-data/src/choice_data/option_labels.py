"""Shared option-label formatting helpers for Stata-backed survey and choice exporters."""

from __future__ import annotations

import re


def _is_missing(text: object) -> bool:
    return not isinstance(text, str) or not text.strip()


def _has_alpha(text: object) -> bool:
    return isinstance(text, str) and bool(re.search(r"[A-Za-z]", text))


def _is_bare_code(text: object, code: int) -> bool:
    return isinstance(text, str) and bool(re.fullmatch(r"\d+", text.strip())) and int(text.strip()) == code


def format_option_texts(option_codes: list[int], raw_labels: list[object]) -> list[str]:
    """Format Stata option labels cleanly, separating missing labels from explicit numeric labels.

    When any code is missing a label, renders `{c}.` for missing entries and `{c}. {label}` for
    labelled entries (skipping the numeric prefix if the label already starts with `0*{c}`).
    When all codes are labelled, both endpoints contain alphabetic text, and at least one interior
    label is just the bare integer code, anchors the endpoints and formats bare interior points as `{c}.`.
    Otherwise returns the raw labels verbatim.
    """
    if len(option_codes) != len(raw_labels):
        raise ValueError(f"option_codes ({len(option_codes)}) and raw_labels ({len(raw_labels)}) length mismatch")

    any_missing = any(_is_missing(label) for label in raw_labels)
    endpoint_anchored = (
        not any_missing
        and len(raw_labels) >= 3
        and _has_alpha(raw_labels[0])
        and _has_alpha(raw_labels[-1])
        and any(_is_bare_code(label, code) for code, label in zip(option_codes[1:-1], raw_labels[1:-1]))
    )
    if not (any_missing or endpoint_anchored):
        return [str(label) for label in raw_labels]

    formatted: list[str] = []
    for code, label in zip(option_codes, raw_labels):
        if _is_missing(label) or _is_bare_code(label, code):
            formatted.append(f"{code}.")
        else:
            text = str(label)
            if re.match(rf"0*{code}(?:\s|\.|[-–])", text):
                formatted.append(text)
            else:
                formatted.append(f"{code}. {text}")
    return formatted


def is_option_relabeled(option_codes: list[int], raw_labels: list[object]) -> bool:
    """Return True when `format_option_texts` modifies any raw Stata option label."""
    if not option_codes:
        return False
    raw_strings = [str(label) if not _is_missing(label) else "" for label in raw_labels]
    return format_option_texts(option_codes, raw_labels) != raw_strings
