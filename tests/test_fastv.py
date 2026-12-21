import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration

from gui_token_bench.fastv import Policy, QwenDecoder, select_positions


def test_retention_and_stable_ties():
    visual = torch.tensor([False, True, True, True, True, False])
    scores = torch.tensor([99., .1, .7, .7, .4, 100.])
    assert select_positions(visual, scores, .5).tolist() == [0, 2, 3, 5]
    assert select_positions(visual, scores, 0).tolist() == list(range(6))
    assert select_positions(visual, scores, .99).tolist() == [0, 2, 5]


@torch.inference_mode()
def test_qwen_prefill_matches_and_cache_shrinks():
    torch.manual_seed(42)
    config = Qwen2VLConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        image_token_id=59, video_token_id=58, vision_start_token_id=57, vision_end_token_id=56,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
        vision_config={"depth": 1, "embed_dim": 32, "hidden_size": 32, "num_heads": 4},
    )
    config._attn_implementation = "eager"
    model = Qwen2VLForConditionalGeneration(config).eval()
    runner = QwenDecoder(model)
    ids = torch.tensor([[4, 57, 59, 59, 59, 59, 56, 6]])
    inputs = {"input_ids": ids, "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "attention_mask": torch.ones_like(ids)}
    embeddings = model.model.embed_tokens(ids)
    pos, _ = model.get_rope_index(ids, image_grid_thw=inputs["image_grid_thw"],
                                  attention_mask=inputs["attention_mask"])
    reference = model(inputs_embeds=embeddings, position_ids=pos, use_cache=False).logits[:, -1:, :]
    baseline = runner.prefill(inputs, embeddings, Policy(2, 0))
    torch.testing.assert_close(baseline.logits, reference)
    pruned = runner.prefill(inputs, embeddings, Policy(2, .5))
    assert pruned.layer_lengths == [8, 8, 6, 6]
    assert pruned.kept_image_tokens == 2
    runner.step(torch.tensor([[7]]), pruned, 0)
    assert [pruned.cache.get_seq_length(i) for i in range(4)] == [9, 9, 7, 7]

