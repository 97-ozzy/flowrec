from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from flowrec.data.collators import SequenceBatchCollator
from flowrec.item_representation.text_catalog import TextCatalog


def pad_tokens(
    rows: Sequence[Sequence[int]], pad_id: int, *, left: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, rows))
    values = [([pad_id] * (width - len(row)) + list(row)) if left
              else (list(row) + [pad_id] * (width - len(row))) for row in rows]
    lengths = torch.tensor(list(map(len, rows)), device=device)
    positions = torch.arange(width, device=device)
    mask = positions >= width - lengths[:, None] if left else positions < lengths[:, None]
    return torch.tensor(values, dtype=torch.long, device=device), mask


@dataclass
class TextBatchCollator:
    items: SequenceBatchCollator
    catalog: TextCatalog
    tokenizer: Any
    pad_id: int
    max_context_tokens: int

    def __post_init__(self) -> None:
        self.prompt_budget = self.max_context_tokens - self.catalog.max_tokens
        if self.prompt_budget < len(self._render([])):
            raise ValueError("Context budget cannot hold the prompt and longest catalog title")

    def _render(self, history: list[int]) -> list[int]:
        titles = "\n".join(f"- {self.catalog.titles[item]}" for item in history)
        prompt = (
            "Recommend the next movie or TV item for this viewing history. "
            "Respond with only the item title.\n\n"
            f"History, oldest first:\n{titles}"
        )
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=True,
        )
        return list(encoded["input_ids"])

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.items(examples)
        prompts, retained = [], []
        for history in batch["history_item_ids"].masked_fill(
            ~batch["history_mask"].bool(), 0
        ).tolist():
            history = [item for item in history if item]
            tokens = self._render(history)
            while len(tokens) > self.prompt_budget and len(history) > 1:
                history = history[1:]
                tokens = self._render(history)
            if len(tokens) > self.prompt_budget:
                raise ValueError("Context budget cannot hold the most recent item and longest completion")
            prompts.append(tokens)
            retained.append(history)
        batch["prompt_ids"], batch["prompt_mask"] = pad_tokens(prompts, self.pad_id, left=True)
        batch["target_token_ids"], batch["target_token_mask"] = pad_tokens(
            [self.catalog.paths[int(item)] for item in batch["target_item_ids"]], self.pad_id
        )
        batch["retained_history_item_ids"] = retained
        return batch
