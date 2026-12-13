from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from flowrec.ft_methods.gflow.config import GFLOW_REWARD_EPSILON
from flowrec.item_representation.text_catalog import TextCatalog, stable_digest
from flowrec.models.base import Batch


class CatalogReward(Protocol):
    def select(self, batch: Batch, item_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return candidate rewards and the full-catalog reward sum per context."""
        ...

    def catalog_rewards(self, batch: Batch) -> torch.Tensor:
        ...


class PopularityReward:
    def __init__(self, counts: np.ndarray) -> None:
        self.counts = np.asarray(counts, dtype=np.float64)
        if self.counts.ndim != 1 or not len(self.counts) or not np.isfinite(self.counts).all() or (self.counts < 0).any():
            raise ValueError("Expected finite nonnegative train counts for the catalog")
        self.rewards = torch.from_numpy(np.maximum(self.counts, GFLOW_REWARD_EPSILON)).float()

    def select(self, batch: Batch, item_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rewards = self.rewards.to(item_ids.device)
        return rewards[item_ids - 1], rewards.sum().expand(item_ids.size(0))

    def catalog_rewards(self, batch: Batch) -> torch.Tensor:
        prompt = batch["prompt_ids"]
        return self.rewards.to(prompt.device).expand(prompt.size(0), -1)


def reward_context_keys(batch: Batch, catalog: TextCatalog) -> list[tuple[str, int, str]]:
    return [
        (str(user), int(position), stable_digest([catalog.raw_ids[item] for item in history]))
        for user, position, history in zip(
            batch["raw_user_ids"], batch["target_positions"].tolist(),
            batch["retained_history_item_ids"], strict=True,
        )
    ]


class PrecomputedSASRecReward:
    """Use mmap-backed SASRec scores with explicitly ordered axes."""

    def __init__(
        self, logits_path: Path, manifest_path: Path, *, split: str, split_sha256: str,
        train_sha256: str, catalog: TextCatalog, popularity: PopularityReward,
        temperature: float = 1.0, row_chunk_size: int = 16,
    ) -> None:
        if not np.isfinite(temperature) or temperature <= 0 or row_chunk_size < 1:
            raise ValueError("SASRec temperature and row_chunk_size must be positive")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["version"] != 1 or manifest["split"] != split
            or manifest["split_sha256"] != split_sha256
            or manifest["teacher_training_split"] != "train"
            or manifest["teacher_train_sha256"] != train_sha256
            or not manifest.get("teacher_checkpoint")
        ):
            raise ValueError("SASRec manifest is incompatible with the FlowRec split or teacher provenance")
        keys = [tuple(row) for row in manifest["rows"]]
        if any(
            len(row) != 3 or not isinstance(row[0], str)
            or type(row[1]) is not int or not isinstance(row[2], str)
            for row in keys
        ):
            raise ValueError("Expected manifest rows [raw_user_id, target_position, history_sha256]")
        self.rows = {key: row for row, key in enumerate(keys)}
        columns = {raw: column for column, raw in enumerate(manifest["item_raw_ids"])}
        if len(self.rows) != len(keys) or len(columns) != len(manifest["item_raw_ids"]):
            raise ValueError("Duplicate SASRec row keys or item columns")
        if any(raw not in columns for raw in catalog.raw_ids[1:]):
            raise ValueError("SASRec logits do not cover the final catalog")
        self.columns = np.asarray([columns[raw] for raw in catalog.raw_ids[1:]])
        self.logits = np.load(logits_path, mmap_mode="r", allow_pickle=False)
        if self.logits.shape != (len(keys), len(columns)) or self.logits.dtype.kind != "f":
            raise ValueError("SASRec logits shape or dtype disagrees with manifest")
        self.catalog = catalog
        self.popularity = popularity.rewards.numpy().astype(np.float64)
        self.temperature = temperature
        self.row_chunk_size = row_chunk_size
        self.max_logits = np.empty(len(keys), dtype=np.float64)
        self.log_denominators = np.empty(len(keys), dtype=np.float64)
        self.reward_sums = np.empty(len(keys), dtype=np.float64)
        for start in range(0, len(keys), row_chunk_size):
            stop = min(start + row_chunk_size, len(keys))
            logits = self.logits[start:stop, self.columns].astype(np.float64)
            if not np.isfinite(logits).all():
                raise ValueError(f"SASRec logits contain non-finite scores in rows {start}:{stop}")
            maxima = logits.max(1)
            scaled = (logits - maxima[:, None]) / temperature
            log_denom = np.log(np.exp(scaled).sum(1))
            self.max_logits[start:stop] = maxima
            self.log_denominators[start:stop] = log_denom
            rows = np.arange(start, stop)
            self.reward_sums[start:stop] = self._rewards(scaled, rows, self.popularity).sum(1)

    def _rewards(self, scaled: np.ndarray, rows: np.ndarray, popularity: np.ndarray) -> np.ndarray:
        probability = np.exp(scaled - self.log_denominators[rows, None])
        return np.maximum(popularity * probability, GFLOW_REWARD_EPSILON)

    def _row_indices(self, batch: Batch) -> np.ndarray:
        keys = reward_context_keys(batch, self.catalog)
        try:
            return np.asarray([self.rows[key] for key in keys], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"SASRec logits do not cover a requested user/history: {error.args[0]}") from error

    def select(self, batch: Batch, item_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self._row_indices(batch)
        items = item_ids.detach().cpu().numpy() - 1
        logits = self.logits[rows[:, None], self.columns[items]].astype(np.float64)
        scaled = (logits - self.max_logits[rows, None]) / self.temperature
        rewards = self._rewards(scaled, rows, self.popularity[items])
        return (
            torch.as_tensor(rewards, device=item_ids.device, dtype=torch.float32),
            torch.as_tensor(self.reward_sums[rows], device=item_ids.device, dtype=torch.float32),
        )

    def catalog_rewards(self, batch: Batch) -> torch.Tensor:
        rows = self._row_indices(batch)
        logits = self.logits[np.ix_(rows, self.columns)].astype(np.float64)
        scaled = (logits - self.max_logits[rows, None]) / self.temperature
        return torch.as_tensor(
            self._rewards(scaled, rows, self.popularity),
            device=batch["prompt_ids"].device, dtype=torch.float32,
        )
