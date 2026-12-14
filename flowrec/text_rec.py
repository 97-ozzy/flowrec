"""Reusable data and model setup for text-based next-item recommendation."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from functools import partial
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from flowrec.data.datamodule import AmazonReviewDataConfig, AmazonReviewDataModule
from flowrec.data.datasets import SequenceDataset
from flowrec.data.preprocessors import load_metadata_frame
from flowrec.data.text_batches import TextBatchCollator
from flowrec.item_representation.text_catalog import TextCatalog, build_text_items, stable_digest
from flowrec.models.text_causal import TextCausalRecModel

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class TextRecommendationData:
    """Prepared Amazon splits and a matching catalog of tokenized titles."""

    data: AmazonReviewDataModule
    catalog: TextCatalog
    tokenizer: PreTrainedTokenizerFast
    pad_id: int
    max_context_tokens: int
    title_stats: dict[str, int]
    split_fingerprints: dict[str, str]
    train_counts: np.ndarray


def _split_fingerprint(dataset: SequenceDataset) -> str:
    digest = hashlib.sha256()
    columns = ["raw_user_id", "target_position", "target_timestamp", "target_raw_item", "history_raw_items"]
    for user, position, timestamp, target, history in dataset.examples[columns].itertuples(index=False, name=None):
        key = [user, int(position), int(timestamp), target, list(history)]
        digest.update(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def prepare_text_data(
    config: AmazonReviewDataConfig,
    tokenizer: PreTrainedTokenizerFast,
    *,
    eos_token: str = "<|im_end|>",
    max_context_tokens: int = 512,
    max_title_tokens: int = 96,
    allowed_raw_item_ids: Collection[str] | None = None,
) -> TextRecommendationData:
    """Prepare a text catalog and attach token batches to FlowRec's Amazon loaders."""
    if (
        config.metadata_path is None or config.semantic_id_path is not None
        or config.train_example_layout != "prefix_target" or config.train_prefix_from_dense
        or config.pad_item_id != 0
    ):
        raise ValueError("Text recommendations require metadata, prefix_target and item padding ID 0")
    eos_id = tokenizer.convert_tokens_to_ids(eos_token)
    pad_id = tokenizer.pad_token_id
    if eos_id is None or eos_id == tokenizer.unk_token_id or eos_id not in tokenizer.all_special_ids or pad_id is None:
        raise ValueError("Configure a known EOS token and tokenizer padding")
    if max_title_tokens < 1:
        raise ValueError("max_title_tokens must be positive")

    metadata = load_metadata_frame(config.metadata_path, item_key=config.metadata_item_key)
    if allowed_raw_item_ids is not None:
        metadata = metadata.loc[metadata["raw_item_id"].isin(allowed_raw_item_ids)]
    items, title_stats = build_text_items(metadata.to_dict(orient="records"), tokenizer)
    title_stats["overlong_title"] = sum(len(item.tokens) > max_title_tokens for item in items.values())
    items = {raw: item for raw, item in items.items() if len(item.tokens) <= max_title_tokens}
    del metadata

    data = AmazonReviewDataModule(
        replace(config, metadata_ids_only=True, include_raw_in_batch=True),
        allowed_raw_item_ids=set(items),
    )
    data.setup()
    datasets = {"train": data.train_dataset, "val": data.val_dataset, "test": data.test_dataset}
    fingerprints = {}
    for split, dataset in datasets.items():
        if dataset is None or not len(dataset):
            raise ValueError("Text filtering and splitting must leave train, validation and test examples")
        fingerprints[split] = _split_fingerprint(dataset)
    catalog = TextCatalog(data.id2item, items, eos_id=eos_id)
    data.prefix_collator_factory = partial(
        TextBatchCollator, catalog=catalog, tokenizer=tokenizer, pad_id=pad_id,
        max_context_tokens=max_context_tokens,
    )
    counts = np.array([data.train_item_counts_by_raw_id.get(item, 0) for item in catalog.raw_ids[1:]])
    if counts.sum() <= 0:
        raise ValueError("Final catalog has no training interactions")
    return TextRecommendationData(
        data=data,
        catalog=catalog,
        tokenizer=tokenizer,
        pad_id=pad_id,
        max_context_tokens=max_context_tokens,
        title_stats=title_stats,
        split_fingerprints=fingerprints,
        train_counts=counts,
    )


def build_text_model(
    backbone: nn.Module,
    prepared: TextRecommendationData,
    *,
    pretrained: str | None = None,
    revision: str | None = None,
) -> TextCausalRecModel:
    """Wrap a supplied causal LM and record its data and tokenizer provenance."""
    tokenizer = prepared.tokenizer
    return TextCausalRecModel(backbone, prepared.catalog, pad_id=prepared.pad_id, provenance={
        "pretrained": pretrained,
        "revision": getattr(backbone.config, "_commit_hash", None) or revision,
        "tokenizer_sha256": stable_digest([tokenizer.backend_tokenizer.to_str(), tokenizer.chat_template]),
        "max_context_tokens": prepared.max_context_tokens,
        "splits_sha256": prepared.split_fingerprints,
    })


def read_text_checkpoint(path: str | Path, model: TextCausalRecModel) -> dict:
    """Read a compatible Trainer checkpoint on CPU."""
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("model_type") != model.model_type or payload.get("model_config") != model.config_dict():
        raise ValueError("Checkpoint and current model, tokenizer, catalog or split disagree")
    return payload
