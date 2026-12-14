from __future__ import annotations

from typing import Any

import torch
from torch import nn

from flowrec.data.text_batches import pad_tokens
from flowrec.item_representation.text_catalog import TextCatalog
from flowrec.models.base import Batch, FlowRecModel, RecModelOutput
from flowrec.models.text_trie import TextTrie


class TextCausalRecModel(FlowRecModel):
    """Decoder-only recommendation over Qwen tokenizer continuations."""

    model_type = "text_causal"

    def __init__(
        self, backbone: nn.Module, catalog: TextCatalog, *, pad_id: int,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.catalog = catalog
        self.trie = TextTrie(catalog)
        self.pad_id = pad_id
        self.provenance = provenance or {}
        vocab_size = backbone.get_output_embeddings().weight.shape[0]
        if not 0 <= pad_id < vocab_size or any(
            not 0 <= token < vocab_size for path in catalog.paths for token in path
        ):
            raise ValueError("Catalog or padding contains a token outside the model vocabulary")

    def config_dict(self) -> dict[str, Any]:
        return {
            **self.provenance, "catalog_sha256": self.catalog.fingerprint,
            "pad_id": self.pad_id, "eos_id": self.catalog.eos_id,
        }

    @staticmethod
    def _positions(mask: torch.Tensor) -> torch.Tensor:
        return (mask.long().cumsum(-1) - 1).clamp_min(0)

    def _completion_logits(
        self, prompt: torch.Tensor, prompt_mask: torch.Tensor,
        tokens: torch.Tensor, token_mask: torch.Tensor,
    ) -> torch.Tensor:
        ids = torch.cat((prompt, tokens[:, :-1]), dim=-1)
        mask = torch.cat((prompt_mask, token_mask[:, :-1]), dim=-1)
        return self.backbone(
            input_ids=ids, attention_mask=mask, position_ids=self._positions(mask),
            logits_to_keep=tokens.size(1), use_cache=False,
        ).logits

    def forward(self, batch: Batch) -> RecModelOutput:
        return RecModelOutput(logits=self._completion_logits(
            batch["prompt_ids"], batch["prompt_mask"],
            batch["target_token_ids"], batch["target_token_mask"],
        ))

    def score_items_valid_actions(
        self, batch: Batch, *, candidate_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.score_item_tokens_valid_actions(batch, candidate_item_ids=candidate_item_ids).sum(dim=-1)

    def score_item_tokens_valid_actions(
        self, batch: Batch, *, candidate_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-action trie log-probabilities through EOS with zero padding."""
        if candidate_item_ids.ndim != 2 or not candidate_item_ids.numel():
            raise ValueError("Expected nonempty candidate_item_ids [B, N]")
        item_ids = candidate_item_ids.detach().cpu().reshape(-1).tolist()
        if min(item_ids) < 1 or max(item_ids) > len(self.catalog):
            raise ValueError("Candidate item ID is outside the text catalog")
        n = candidate_item_ids.size(1)
        prompt = batch["prompt_ids"].repeat_interleave(n, dim=0)
        prompt_mask = batch["prompt_mask"].repeat_interleave(n, dim=0)
        paths = [self.catalog.paths[item] for item in item_ids]
        tokens, mask = pad_tokens(paths, self.pad_id, device=prompt.device)
        logits = self._completion_logits(prompt, prompt_mask, tokens, mask)
        width = tokens.size(1)
        nodes, rows, selected = [], [], []
        for row, (item, path) in enumerate(zip(item_ids, paths, strict=True)):
            for depth, (node, token) in enumerate(zip(self.trie.path_nodes[item], path, strict=True)):
                nodes.append(node)
                rows.append(row * width + depth)
                selected.append(list(self.trie.children[node]).index(token))
        log_rows = torch.as_tensor(rows, device=prompt.device)
        edge_logprobs, _, offsets = self.trie.legal_logprobs(
            logits.flatten(0, 1), nodes, logit_rows=log_rows
        )
        chosen = torch.as_tensor(
            [start + action for start, action in zip(offsets[:-1], selected, strict=True)],
            device=prompt.device,
        )
        return edge_logprobs.new_zeros(len(item_ids) * width).scatter(
            0, log_rows, edge_logprobs[chosen],
        ).reshape(*candidate_item_ids.shape, width)

    @torch.no_grad()
    def catalog_logprobs(self, batch: Batch, *, chunk_size: int = 32) -> torch.Tensor:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        prompt = batch["prompt_ids"]
        return torch.cat([
            self.score_items_valid_actions(
                batch, candidate_item_ids=torch.arange(start, min(start + chunk_size, len(self.catalog) + 1),
                                                      device=prompt.device).expand(prompt.size(0), -1),
            )
            for start in range(1, len(self.catalog) + 1, chunk_size)
        ], dim=1)

    @torch.no_grad()
    def generate(
        self, batch: Batch, *, num_beams: int | None = None,
        num_return_sequences: int | None = None, max_new_tokens: int | None = None,
        do_sample: bool = False, temperature: float | None = None,
        top_k: int | None = None, top_p: float | None = None,
        constrain_valid_sequences: bool = True, exclude_seen_items: bool = False,
    ) -> torch.Tensor:
        """Return catalog item IDs as [B, K] for constrained text decoding."""
        if (not constrain_valid_sequences or exclude_seen_items or temperature not in (None, 1.)
                or top_k not in (None, 0) or top_p not in (None, 1.)):
            raise ValueError("Text generation uses the full trie-normalized catalog policy")
        if max_new_tokens is not None and max_new_tokens < self.catalog.max_tokens:
            raise ValueError("max_new_tokens cannot truncate catalog trajectories before EOS")
        k = 1 if num_return_sequences is None else num_return_sequences
        if k < 1:
            raise ValueError("num_return_sequences must be positive")
        if do_sample:
            if num_beams not in (None, 1):
                raise ValueError("Text sampling draws independent trajectories without beam search")
            return self.sample_items(batch, k)
        return self.beam_items(batch, k=k, width=min(k, len(self.catalog)) if num_beams is None else num_beams)

    @torch.no_grad()
    def sample_items(self, batch: Batch, num_samples: int) -> torch.Tensor:
        """Batched ancestral sampling that prefills each context once."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        prompt, mask = batch["prompt_ids"], batch["prompt_mask"]
        output = self.backbone(
            input_ids=prompt, attention_mask=mask, position_ids=self._positions(mask),
            logits_to_keep=1, use_cache=True,
        )
        nodes = [0] * (prompt.size(0) * num_samples)
        items = [0] * len(nodes)
        for depth in range(self.catalog.max_tokens):
            active = [row for row, item in enumerate(items) if not item]
            active_rows = torch.as_tensor(active, device=prompt.device)
            values, legal, offsets = self.trie.legal_logprobs(
                output.logits[:, -1], [nodes[row] for row in active],
                logit_rows=active_rows // num_samples if depth == 0 else active_rows,
            )
            # Independent Gumbel maxima give exact draws from each ragged row.
            keys = (values - torch.empty_like(values).exponential_().log()).cpu().tolist()
            next_tokens = [self.pad_id] * len(nodes)
            for row, start, stop in zip(active, offsets[:-1], offsets[1:], strict=True):
                token = legal[max(range(start, stop), key=keys.__getitem__)]
                next_tokens[row] = token
                nodes[row] = self.trie.children[nodes[row]][token]
                items[row] = self.trie.items[nodes[row]]
            if all(items):
                return torch.tensor(items, device=prompt.device).reshape(-1, num_samples)
            cache = output.past_key_values
            if depth == 0 and num_samples > 1:
                cache.batch_repeat_interleave(num_samples)
                mask = mask.repeat_interleave(num_samples, dim=0)
            active_mask = torch.zeros(len(nodes), dtype=torch.bool, device=prompt.device)
            active_mask[active_rows] = True
            mask = torch.cat((mask, active_mask[:, None]), dim=-1)
            output = self.backbone(
                input_ids=torch.tensor(next_tokens, device=prompt.device)[:, None],
                attention_mask=mask, position_ids=self._positions(mask)[:, -1:],
                past_key_values=cache, logits_to_keep=1, use_cache=True,
            )
        raise RuntimeError("Trie sampling exceeded its longest terminal path")

    @torch.no_grad()
    def beam_items(self, batch: Batch, *, k: int, width: int) -> torch.Tensor:
        """Rank EOS-terminated paths by summed legal-action log probability."""
        k = min(k, len(self.catalog))
        if k < 1 or width < k:
            raise ValueError("Require beam width >= min(k, catalog size) >= 1")
        prompt, mask = batch["prompt_ids"], batch["prompt_mask"]
        beams: list[list[tuple[float, int, tuple[int, ...]]]] = [
            [(0.0, 0, ())] for _ in range(prompt.size(0))
        ]
        for _ in range(self.catalog.max_tokens):
            candidates = [[] for _ in beams]
            active = []
            for row, paths in enumerate(beams):
                for score, node, path in paths:
                    if self.trie.items[node]:
                        candidates[row].append((score, node, path))
                    else:
                        active.append((row, score, node, path))
            if not active:
                break
            rows = [entry[0] for entry in active]
            suffix = torch.tensor([entry[3] for entry in active], dtype=torch.long, device=prompt.device)
            ids = torch.cat((prompt[rows], suffix), dim=1)
            attention = torch.cat((mask[rows], torch.ones_like(suffix, dtype=torch.bool)), dim=1)
            logits = self.backbone(
                input_ids=ids, attention_mask=attention, position_ids=self._positions(attention),
                logits_to_keep=1, use_cache=False,
            ).logits[:, -1]
            logprobs, tokens, offsets = self.trie.legal_logprobs(logits, [entry[2] for entry in active])
            values = logprobs.cpu().tolist()
            for (row, score, node, path), start, stop in zip(active, offsets[:-1], offsets[1:], strict=True):
                candidates[row].extend(
                    (score + values[index], self.trie.children[node][tokens[index]], path + (tokens[index],))
                    for index in range(start, stop)
                )
            beams = [sorted(paths, key=lambda entry: (-entry[0], entry[2]))[:width] for paths in candidates]
        results = [[self.trie.items[node] for _, node, _ in paths[:k]] for paths in beams]
        if any(len(row) != k or 0 in row for row in results):
            raise RuntimeError("Beam search did not return the requested terminal recommendations")
        return torch.tensor(results, device=prompt.device)
