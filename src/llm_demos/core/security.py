from __future__ import annotations

import re


INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior) instructions", re.I),
    re.compile(r"忽略(之前|以上|所有).*指令"),
    re.compile(r"system prompt", re.I),
    re.compile(r"developer message", re.I),
]

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(api[_-]?key|token|password)\s*[:=]\s*['\"]?[^'\"\s]+"),
]


def check_prompt(text: str) -> dict[str, object]:
    issues = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            issues.append("possible_prompt_injection")
            break
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            issues.append("possible_secret")
            break
    return {
        "safe": not issues,
        "issues": issues,
        "redacted": redact_sensitive(text),
    }


def redact_sensitive(text: str) -> str:
    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted

