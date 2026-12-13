from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable, Mapping


def stable_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TextItem:
    title: str
    tokens: tuple[int, ...]


def build_text_items(
    records: Iterable[Mapping[str, Any]], tokenizer: Any
) -> tuple[dict[str, TextItem], dict[str, int]]:
    """Encode titles once and resolve ambiguous outcomes before splitting."""
    special_ids = set(tokenizer.all_special_ids)
    items = {}
    metadata = {}
    counts: Counter[str] = Counter()
    for record in records:
        raw_id = str(record["raw_item_id"])
        title = record.get("title")
        if not isinstance(title, str) or not title.strip():
            counts["missing_title"] += 1
            continue
        title = " ".join(unicodedata.normalize("NFC", title).split())
        tokens = tuple(tokenizer.encode(title, add_special_tokens=False))
        if not tokens or special_ids.intersection(tokens):
            counts["invalid_title"] += 1
            continue
        items[raw_id] = TextItem(title, tokens)
        metadata[raw_id] = record

    text_counts = Counter(item.title for item in items.values())
    token_counts = Counter(item.tokens for item in items.values())
    for raw_id, item in items.items():
        if max(text_counts[item.title], token_counts[item.tokens]) == 1:
            continue
        record = metadata[raw_id]
        details = record.get("details")
        fields = dict(details) if isinstance(details, Mapping) else {}
        fields.update(record)
        fields = {str(key).casefold(): value for key, value in fields.items()}
        qualifiers = []
        for key in ("release year", "year", "release date", "edition", "format"):
            value = fields.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                value = " ".join(str(value).split())
                if key in {"year", "release year", "release date"}:
                    match = re.search(r"\b(?:18|19|20)\d{2}\b", value)
                    value = match[0] if match else ""
                if value and value not in qualifiers:
                    qualifiers.append(value)
        if qualifiers:
            title = f"{item.title} ({', '.join(qualifiers)})"
            tokens = tuple(tokenizer.encode(title, add_special_tokens=False))
            if tokens and not special_ids.intersection(tokens):
                items[raw_id] = TextItem(title, tokens)

    text_counts = Counter(item.title for item in items.values())
    token_counts = Counter(item.tokens for item in items.values())
    unique = {
        raw_id: item for raw_id, item in items.items()
        if text_counts[item.title] == token_counts[item.tokens] == 1
    }
    counts["ambiguous_title"] = len(items) - len(unique)
    counts["usable_titles"] = len(unique)
    return unique, dict(counts)


class TextCatalog:
    """One canonical title and one EOS-terminated path per FlowRec item ID."""

    def __init__(self, id2item: list[str], items: Mapping[str, TextItem], *, eos_id: int):
        self.raw_ids = tuple(id2item)
        self.eos_id = eos_id
        self.titles = ("", *(items[raw_id].title for raw_id in id2item[1:]))
        self.paths = ((), *(items[raw_id].tokens + (eos_id,) for raw_id in id2item[1:]))
        if len(self.paths) < 2 or len(set(self.paths)) != len(self.paths):
            raise ValueError("Text catalog must be nonempty with unique token paths")
        if any(len(path) < 2 or eos_id in path[:-1] for path in self.paths[1:]):
            raise ValueError("EOS must occur exactly once, after each nonempty title")
        self.max_tokens = max(map(len, self.paths))
        self.fingerprint = stable_digest([self.raw_ids, self.titles, self.paths])

    def __len__(self) -> int:
        return len(self.paths) - 1
