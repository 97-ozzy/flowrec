from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import time
from typing import Iterable

import numpy as np
from scipy.stats import rankdata
import torch

from flowrec.evaluation.ranking import aggregate_rank_metrics
from flowrec.ft_methods.base import FlowRecMethod, MethodOutput
from flowrec.models.base import Batch
from flowrec.models.text_causal import TextCausalRecModel
from flowrec.rewards.text import CatalogReward
from flowrec.training.trainer import move_to_device


def _ranks(items: np.ndarray, targets: np.ndarray) -> np.ndarray:
    matches = items == targets[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, np.inf)


def _accuracy(ranks: np.ndarray, ks: tuple[int, ...]) -> dict[str, float]:
    result = aggregate_rank_metrics(ranks, ks)
    return {f"{name}@{k}": result[f"{source}@{k}"] for k in ks
            for name, source in (("hr", "recall"), ("ndcg", "ndcg"))}


def _entropy(counts: np.ndarray) -> float:
    positive = counts[counts > 0]
    if not len(positive):
        return 0.0
    p = positive / positive.sum()
    return float(-np.dot(p, np.log(p)))


def _divergence(log_model: torch.Tensor, rewards: torch.Tensor) -> dict[str, torch.Tensor]:
    log_model = log_model.log_softmax(dim=1)
    log_target = rewards.log().log_softmax(dim=1)
    log_mean = torch.logaddexp(log_model, log_target) - np.log(2.0)
    p, q = log_target.exp(), log_model.exp()
    return {
        "kl_target_model": (p * (log_target - log_model)).sum(dim=1).clamp_min(0),
        "js": (0.5 * (p * (log_target - log_mean) + q * (log_model - log_mean)).sum(dim=1)).clamp_min(0),
    }


@dataclass(frozen=True)
class TextEvalConfig:
    ks: tuple[int, ...] = (5, 10)
    beam_width: int | None = None
    score_chunk_size: int = 32
    distribution_batches: int = 0
    max_batches: int | None = None

    def __post_init__(self) -> None:
        if (not self.ks or min(self.ks) < 1 or len(set(self.ks)) != len(self.ks)
                or self.distribution_batches < 0 or self.score_chunk_size < 1
                or (self.max_batches is not None and self.max_batches < 1)
                or (self.beam_width is not None and self.beam_width < max(self.ks))):
            raise ValueError("Invalid text evaluation sizes")

    def rank_batch(
        self, model: TextCausalRecModel, batch: Batch,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        k = min(max(self.ks), len(model.catalog))
        if self.beam_width is None:
            logprobs = model.catalog_logprobs(batch, chunk_size=self.score_chunk_size)
            return logprobs.argsort(dim=1, descending=True, stable=True)[:, :k] + 1, logprobs
        return model.generate(batch, num_beams=self.beam_width, num_return_sequences=k), None


class TextExperimentMethod(FlowRecMethod):
    """Use the same item-level validation for each training objective."""

    def __init__(self, training_method: FlowRecMethod, scoring: TextEvalConfig) -> None:
        super().__init__()
        self.training_method = training_method
        self.method_name = training_method.method_name
        self.scoring = scoring

    def compute_loss(self, model, batch, *, stage="train", step=None) -> MethodOutput:
        if stage == "train":
            return self.training_method.compute_loss(model, batch, stage=stage, step=step)
        predictions, _ = self.scoring.rank_batch(model, batch)
        metrics = _accuracy(_ranks(predictions.cpu().numpy(), batch["target_item_ids"].cpu().numpy()), self.scoring.ks)
        loss = torch.as_tensor(1.0 - metrics[f"ndcg@{max(self.scoring.ks)}"], device=predictions.device)
        return MethodOutput(loss=loss, metrics=metrics)


@torch.no_grad()
def evaluate_text(
    model: TextCausalRecModel, loader: Iterable[Batch], cfg: TextEvalConfig,
    *, train_counts: np.ndarray, reward: CatalogReward, reward_name: str,
) -> dict:
    was_training = model.training
    model.eval()
    device = model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    counts = {k: np.zeros(len(model.catalog), dtype=np.int64) for k in cfg.ks}
    ranks = []
    divergence = Counter()
    distribution_examples = 0
    ranking_seconds = 0.0
    try:
        for index, raw_batch in enumerate(loader):
            if cfg.max_batches is not None and index >= cfg.max_batches:
                break
            batch = move_to_device(raw_batch, device)
            rank_start = time.perf_counter()
            items, logprobs = cfg.rank_batch(model, batch)
            predictions = items.cpu().numpy()
            ranking_seconds += time.perf_counter() - rank_start
            ranks.append(_ranks(predictions, batch["target_item_ids"].cpu().numpy()))
            for k, histogram in counts.items():
                histogram += np.bincount(predictions[:, :k].ravel() - 1, minlength=len(histogram))
            if index < cfg.distribution_batches:
                if logprobs is None:
                    logprobs = model.catalog_logprobs(batch, chunk_size=cfg.score_chunk_size)
                for key, values in _divergence(logprobs, reward.catalog_rewards(batch)).items():
                    divergence[key] += values.sum().item()
                distribution_examples += items.size(0)
    finally:
        model.train(was_training)
    if not ranks:
        raise ValueError("Evaluation split has no examples")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    all_ranks = np.concatenate(ranks)
    metrics = _accuracy(all_ranks, cfg.ks)
    positive = train_counts > 0
    percentile = rankdata(train_counts[positive], method="average") / max(positive.sum(), 1)
    groups = np.zeros(len(train_counts), dtype=int)
    groups[positive] = np.where(percentile <= .5, 1, np.where(percentile <= .8, 2, 3))
    group_names = ("unseen", "tail", "middle", "head")
    active_groups = np.bincount(groups, minlength=4) > 0
    base_exposure = np.bincount(groups, weights=train_counts, minlength=4) / train_counts.sum()
    for k, histogram in counts.items():
        metrics[f"coverage@{k}"] = float(np.count_nonzero(histogram) / len(histogram))
        metrics[f"item_entropy@{k}"] = _entropy(histogram)
        words = Counter()
        for index in np.flatnonzero(histogram):
            for word in re.findall(r"[a-z]+(?:'[a-z]+)?", model.catalog.titles[index + 1].lower()):
                words[word] += histogram[index]
        word_counts = np.array(list(words.values()))
        metrics[f"word_entropy@{k}"] = _entropy(word_counts)
        metrics[f"type_token_ratio@{k}"] = float(len(words) / max(word_counts.sum(), 1))
        exposure = np.bincount(groups, weights=histogram, minlength=4) / histogram.sum()
        unfairness = (exposure - base_exposure)[active_groups]
        metrics[f"dgu@{k}"] = float(np.ptp(unfairness))
        metrics[f"mgu@{k}"] = float(np.abs(unfairness).mean())
        for name, value in zip(group_names, exposure, strict=True):
            metrics[f"exposure_{name}@{k}"] = float(value)
    metrics.update({
        "examples": len(all_ranks), "evaluation_seconds": elapsed,
        "ranking_seconds": ranking_seconds,
        "examples_per_second": len(all_ranks) / max(ranking_seconds, 1e-9),
        "distribution_examples": distribution_examples,
    })
    if distribution_examples:
        metrics["distribution_reward"] = reward_name
        metrics.update({key: value / distribution_examples for key, value in divergence.items()})
    if device.type == "cuda":
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return metrics
