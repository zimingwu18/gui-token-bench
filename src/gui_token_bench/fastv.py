"""Single-image Qwen2-VL decoder with layer-local KV caches."""
import math
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class Policy:
    after: int
    drop: float

    def validate(self, layers):
        if not 1 <= self.after < layers or not 0 <= self.drop < 1:
            raise ValueError("Use 1 <= pruning layer < decoder depth and 0 <= drop < 1")


def select_positions(visual, scores, drop):
    """Keep all text and at least one image position, preserving input order."""
    if not 0 <= drop < 1 or visual.ndim != 1 or scores.shape != visual.shape:
        raise ValueError("Invalid pruning inputs")
    image = visual.nonzero(as_tuple=True)[0]
    count = min(max(0, len(image) - 1), math.floor(len(image) * drop))
    if not count:
        return torch.arange(len(visual), device=visual.device)
    ranks = scores[image].argsort(descending=True, stable=True)
    selected = ~visual
    selected[image[ranks[:len(image) - count]]] = True
    return selected.nonzero(as_tuple=True)[0]


def causal_mask(hidden):
    n = hidden.shape[1]
    return torch.full((1, 1, n, n), torch.finfo(hidden.dtype).min,
                      device=hidden.device, dtype=hidden.dtype).triu(diagonal=1)


@dataclass
class Prefill:
    logits: torch.Tensor
    cache: DynamicCache
    prompt_length: int
    rope_delta: torch.Tensor
    image_tokens: int
    kept_image_tokens: int
    layer_lengths: list[int]
    cut_events: tuple | None


class QwenDecoder:
    """Shared upstream decoder layers for baseline and pruning."""

    def __init__(self, model):
        self.model = model
        self.decoder = model.model

    def prefill(self, inputs, hidden, policy):
        ids = inputs["input_ids"]
        if ids.shape[0] != 1 or not bool(inputs["attention_mask"].all()):
            raise ValueError("Expected one unpadded example")
        positions, delta = self.model.get_rope_index(
            ids, image_grid_thw=inputs["image_grid_thw"], attention_mask=inputs["attention_mask"],
        )
        visual = ids[0].eq(self.model.config.image_token_id)
        n_visual = int(visual.sum())
        mask = causal_mask(hidden)
        cache = DynamicCache()
        rope = self.decoder.rotary_emb(hidden, positions)
        lengths = []
        kept = n_visual
        events = None
        for i, layer in enumerate(self.decoder.layers, start=1):
            lengths.append(hidden.shape[1])
            cut = bool(policy.drop and i == policy.after)
            out = layer(hidden, attention_mask=mask, past_key_value=cache, use_cache=True,
                        position_embeddings=rope, output_attentions=cut)
            hidden = out[0]
            if cut:
                if hidden.is_cuda:
                    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    events[0].record()
                scores = out[1][0, :, -1, :].float().mean(dim=0)
                keep = select_positions(visual, scores, policy.drop)
                hidden = hidden.index_select(1, keep)
                rope = tuple(value.index_select(-2, keep) for value in rope)
                mask = causal_mask(hidden)
                kept = n_visual - (ids.shape[1] - hidden.shape[1])
                if events:
                    events[1].record()
                del out
        logits = self.model.lm_head(self.decoder.norm(hidden[:, -1:, :]))
        return Prefill(logits, cache, ids.shape[1], delta, n_visual, kept, lengths, events)

    def step(self, token, state, generated_before):
        hidden = self.decoder.embed_tokens(token)
        # Logical positions follow the original prompt, not the shortened storage.
        position = (state.rope_delta + state.prompt_length + generated_before).reshape(1, 1, 1)
        rope = self.decoder.rotary_emb(hidden, position.expand(3, 1, 1))
        for layer in self.decoder.layers:
            # One new query can attend to every key in each layer's cache.
            hidden = layer(hidden, past_key_value=state.cache, use_cache=True, position_embeddings=rope)[0]
        return self.model.lm_head(self.decoder.norm(hidden))

