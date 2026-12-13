from __future__ import annotations

from collections.abc import Sequence

import torch

from flowrec.item_representation.text_catalog import TextCatalog


class TextTrie:
    """Sparse catalog trie. EOS has its own edge and leads to an item."""

    def __init__(self, catalog: TextCatalog) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.items = [0]
        self.path_nodes: list[tuple[int, ...]] = [()]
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
