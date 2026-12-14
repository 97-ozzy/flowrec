from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from flowrec.data.text_batches import pad_tokens
from flowrec.ft_methods.gflow.config import GFLOW_REWARD_EPSILON
from flowrec.models.base import Batch
from flowrec.models.text_causal import TextCausalRecModel
from flowrec.rewards.text import CatalogReward
from flowrec.trajectories.semantic import SemanticTrajectoryBatch


@dataclass
class TextTrajectoryInputs:
    reward: CatalogReward
    num_samples: int = 4
    sampler: Literal["random", "policy"] = "random"
    include_target: bool = True

    def __post_init__(self) -> None:
        if self.num_samples < 1 or self.sampler not in {"random", "policy"}:
            raise ValueError("Choose a text sampler (random or policy) and num_samples >= 1")

    def __call__(self, model: TextCausalRecModel, batch: Batch):
        targets = batch["target_item_ids"]
        if self.sampler == "policy":
            was_training = model.training
            model.eval()
            try:
                items = model.generate(batch, do_sample=True, num_return_sequences=self.num_samples)
            finally:
                model.train(was_training)
        else:
            items = torch.randint(1, len(model.catalog) + 1, (targets.numel(), self.num_samples),
                                  device=targets.device)
        if self.include_target:
            items = torch.cat((targets[:, None], items), dim=1)
        paths = [model.catalog.paths[item] for item in items.flatten().tolist()]
        tokens, mask = pad_tokens(paths, model.pad_id, device=targets.device)
        trajectories = SemanticTrajectoryBatch(
            tokens.reshape(*items.shape, -1), mask.reshape(*items.shape, -1),
            items.eq(targets[:, None]), extra={"candidate_item_ids": items},
        )
        rewards, reward_sum = self.reward.select(batch, items)
        return trajectories, rewards, reward_sum.log(), {}

    def prefix_log_flows(
        self, model: TextCausalRecModel, batch: Batch, candidate_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        return model.trie.prefix_log_flows(
            candidate_item_ids, self.reward.catalog_rewards(batch), reward_epsilon=GFLOW_REWARD_EPSILON,
        )
