from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def analyze_text(text: str) -> dict[str, Any]:
    words = [item.lower() for item in WORD_RE.findall(text)]
    counts = Counter(words)
    preview = {
        "original": text[:80],
        "as_json": json.dumps({"text": text}, ensure_ascii=False),
        "has_error": False,
    }
    return {
        "chars": len(text),
        "words": len(words),
        "unique_words": len(counts),
        "top_words": counts.most_common(5),
        "json_preview": preview,
    }

