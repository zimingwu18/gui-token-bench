"""Pinned ShowUI checkpoint and normalized click prompt."""
import os
from time import perf_counter

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from .fastv import Policy, QwenDecoder

MODEL_ID = "showlab/ShowUI-2B"
MODEL_REVISION = "cabec4fcc48d15ffd3efe0b33ea9bc7d41509d60"
PROMPT = (
    "Based on the screenshot of the page, I give a text description and you give its corresponding "
    "location. The coordinate represents a clickable location [x, y] for an element, which is a "
    "relative coordinate on the screenshot, scaled from 0 to 1."
)


def create_processor(model_path, max_image_tokens):
    minimum, maximum = 128 * 28 * 28, max_image_tokens * 28 * 28
    # The upstream checkpoint uses legacy size keys. Transformers 4.51
    # validates the new schema before applying its min/max overrides.
    return AutoProcessor.from_pretrained(
        model_path, revision=MODEL_REVISION, min_pixels=minimum, max_pixels=maximum,
        size={"shortest_edge": minimum, "longest_edge": maximum}, use_fast=False,
    )


class Runner:
    def __init__(self, max_image_tokens, dtype):
        if not torch.cuda.is_available():
            raise RuntimeError("Benchmark requires a working CUDA PyTorch build")
        if dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("This GPU needs --dtype fp16")
        model_path = os.environ.get("GUI_BENCH_MODEL_DIR", MODEL_ID)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, revision=MODEL_REVISION, torch_dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[dtype],
            attn_implementation="eager", low_cpu_mem_usage=True, device_map={"": 0},
        ).eval()
        self.processor = create_processor(model_path, max_image_tokens)
        self.decoder = QwenDecoder(self.model)
        eos = self.model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos or [])

    def prepare(self, image, instruction):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": PROMPT}, {"type": "image", "image": image},
            {"type": "text", "text": instruction},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt").to("cuda:0")

    def embeddings(self, inputs):
        ids = inputs["input_ids"]
        hidden = self.model.model.embed_tokens(ids)
        features = self.model.visual(inputs["pixel_values"].to(self.model.visual.get_dtype()),
                                     grid_thw=inputs["image_grid_thw"])
        image = ids[0].eq(self.model.config.image_token_id)
        if int(image.sum()) != len(features):
            raise ValueError("Visual placeholder and encoder output counts differ")
        hidden[0, image] = features.to(hidden.dtype)
        return hidden

    def greedy(self, state, limit):
        logits = state.logits
        for step in range(limit):
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            code = int(token.item())
            yield code
            if code in self.eos or step + 1 == limit:
                break
            logits = self.decoder.step(token, state, step)

    @torch.inference_mode()
    def check_reference(self, image, instruction, limit):
        inputs = self.prepare(image, instruction)
        reference = self.model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=limit)
        expected = reference[0, inputs["input_ids"].shape[1]:].tolist()
        state = self.decoder.prefill(inputs, self.embeddings(inputs), Policy(2, 0))
        actual = list(self.greedy(state, limit))
        if actual != expected:
            raise RuntimeError(f"R=0 token mismatch. Upstream {expected}, runner {actual}")
        return len(actual)

    @torch.inference_mode()
    def run(self, image, instruction, policy, limit):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        inputs = self.prepare(image, instruction)
        inputs_ready = perf_counter()
        before, vision_end, after = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        before.record()
        hidden = self.embeddings(inputs)
        vision_end.record()
        state = self.decoder.prefill(inputs, hidden, policy)
        after.record()
        stream = self.greedy(state, limit)
        first = next(stream)
        first_ready = perf_counter()
        output_ids = [first, *stream]
        output = self.processor.tokenizer.decode(output_ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
        end = perf_counter()
        lengths = [state.cache.get_seq_length(i) for i in range(len(state.layer_lengths))]
        expected = [n + len(output_ids) - 1 for n in state.layer_lengths]
        if lengths != expected:
            raise RuntimeError(f"Unexpected cache lengths {lengths}, expected {expected}")
        return {
            "output": output, "generated_tokens": len(output_ids), "ttft_ms": 1000 * (first_ready - start),
            "preprocess_ms": 1000 * (inputs_ready - start), "total_ms": 1000 * (end - start),
            "vision_cuda_ms": before.elapsed_time(vision_end),
            "decoder_prefill_cuda_ms": vision_end.elapsed_time(after),
            "selection_cuda_ms": state.cut_events[0].elapsed_time(state.cut_events[1]) if state.cut_events else 0,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "image_tokens": state.image_tokens, "kept_image_tokens": state.kept_image_tokens,
            "layer_input_lengths": state.layer_lengths, "layer_kv_lengths": lengths,
        }

