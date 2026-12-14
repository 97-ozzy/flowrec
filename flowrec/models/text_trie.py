from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import torch

from flowrec.item_representation.text_catalog import TextCatalog


class TextTrie:
    """Sparse catalog trie. EOS has its own edge and leads to an item."""

    def __init__(self, catalog: TextCatalog) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.items = [0]
        self.path_nodes: list[tuple[int, ...]] = [()]
        self.terminal_nodes = [0]
        for item_id, path in enumerate(catalog.paths[1:], start=1):
            node = 0
            parents = []
            for token in path:
                parents.append(node)
                if token not in self.children[node]:
                    self.children[node][token] = len(self.children)
                    self.children.append({})
                    self.items.append(0)
                node = self.children[node][token]
            self.items[node] = item_id
            self.path_nodes.append(tuple(parents))
            self.terminal_nodes.append(node)

    @cached_property
    def _reward_intervals(self) -> tuple[list[int], list[tuple[int, int]]]:
        # A depth-first leaf ordering makes each subtree a contiguous interval.
        order: list[int] = []
        intervals = [(0, 0)] * len(self.children)
        stack = [(0, False)]
        while stack:
            node, closing = stack.pop()
            if self.items[node]:
                intervals[node] = len(order), len(order) + 1
                order.append(self.items[node] - 1)
            elif closing:
                intervals[node] = intervals[node][0], len(order)
            else:
                intervals[node] = len(order), 0
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(self.children[node].values()))
        return order, intervals

    @torch.no_grad()
    def prefix_log_flows(
        self, candidate_item_ids: torch.Tensor, catalog_rewards: torch.Tensor, *, reward_epsilon: float,
    ) -> torch.Tensor:
        """Return log subtree reward sums for root through EOS, with zero padding."""
        order, intervals = self._reward_intervals
        if candidate_item_ids.ndim != 2 or not candidate_item_ids.numel():
            raise ValueError("Expected nonempty candidate_item_ids [B, N]")
        if catalog_rewards.shape != (candidate_item_ids.size(0), len(order)):
            raise ValueError("Expected one reward per context and catalog item")
        item_ids = candidate_item_ids.detach().cpu().flatten().tolist()
        if min(item_ids) < 1 or max(item_ids) > len(order):
            raise ValueError("Candidate item ID is outside the text catalog")
        paths = [(*self.path_nodes[item], self.terminal_nodes[item]) for item in item_ids]
        width = max(map(len, paths))
        bounds = torch.tensor(
            [[intervals[node] for node in path] + [(0, 0)] * (width - len(path)) for path in paths],
            device=catalog_rewards.device,
        ).reshape(*candidate_item_ids.shape, width, 2)
        start, stop = bounds.unbind(dim=-1)
        # FP64 preserves small subtree masses when subtracting large prefix sums.
        sums = catalog_rewards[:, order].clamp_min(reward_epsilon).cumsum(dim=1, dtype=torch.float64)
        sums = torch.cat((sums.new_zeros((sums.size(0), 1)), sums), dim=1)
        context = torch.arange(sums.size(0), device=sums.device)[:, None, None]
        flows = sums[context, stop] - sums[context, start]
        return flows.clamp_min(reward_epsilon).log().float().masked_fill(start == stop, 0.0)

    def legal_logprobs(
        self, logits: torch.Tensor, nodes: Sequence[int], *, logit_rows: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, list[int], list[int]]:
        """Gather legal edges in row order and normalize each row in FP32."""
        rows, tokens, offsets = [], [], [0]
        for row, node in enumerate(nodes):
            actions = self.children[node]
            if not actions:
                raise ValueError("Cannot score actions from a terminal trie node")
            rows.extend([row] * len(actions))
            tokens.extend(actions)
            offsets.append(len(tokens))
        row_ids = torch.as_tensor(rows, dtype=torch.long, device=logits.device)
        token_ids = torch.as_tensor(tokens, dtype=torch.long, device=logits.device)
        values = logits[row_ids if logit_rows is None else logit_rows[row_ids], token_ids].float()
        maxima = values.new_full((len(nodes),), float("-inf"))
        maxima.scatter_reduce_(0, row_ids, values.detach(), reduce="amax")
        shifted = values - maxima[row_ids]
        totals = values.new_zeros(len(nodes)).scatter_add(0, row_ids, shifted.exp())
        return shifted - totals[row_ids].log(), tokens, offsets
