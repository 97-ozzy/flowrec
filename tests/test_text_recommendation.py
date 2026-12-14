from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel, WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer

from flowrec.data.text_batches import pad_tokens
from flowrec.ft_methods.gflow.config import GFlowConfig
from flowrec.ft_methods.gflow.losses.subtrajectory_balance import subtrajectory_balance_loss
from flowrec.ft_methods.gflow.losses.trajectory_balance import trajectory_balance_loss
from flowrec.ft_methods.gflow.method import GFlowMethod
from flowrec.ft_methods.sft.config import SFTConfig
from flowrec.ft_methods.sft.method import SFTMethod
from flowrec.item_representation.text_catalog import TextCatalog, TextItem, build_text_items
from flowrec.models.text_causal import TextCausalRecModel
from flowrec.rewards.text import PopularityReward, PrecomputedSASRecReward, reward_context_keys
from flowrec.trajectories.text import TextTrajectoryInputs
from scripts.run_text_rec import main


@pytest.fixture(scope="module", autouse=True)
def use_one_torch_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def tiny_qwen(vocab_size=40):
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=vocab_size, hidden_size=24, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
    ))


@pytest.fixture
def text_model():
    catalog = TextCatalog(["<PAD>", "a", "b", "c"], {
        "a": TextItem("Café", (3,)), "b": TextItem("Café II", (3, 4)),
        "c": TextItem("Action", (5,)),
    }, eos_id=2)
    return TextCausalRecModel(tiny_qwen(), catalog, pad_id=2).eval()


def batch_for(model):
    prompts, mask = pad_tokens([[7, 10], [7, 8, 9]], model.pad_id, left=True)
    tokens, target_mask = pad_tokens([model.catalog.paths[1], model.catalog.paths[2]], model.pad_id)
    return {
        "prompt_ids": prompts, "prompt_mask": mask,
        "target_token_ids": tokens, "target_token_mask": target_mask,
        "target_item_ids": torch.tensor([1, 2]), "raw_user_ids": ["alice", "bob"],
        "target_positions": torch.tensor([5, 2]), "retained_history_item_ids": [[2, 1], [3]],
    }


def test_qwen_padding_actions_and_sampling(text_model):
    model = text_model
    batch = batch_for(model)
    assert batch["target_token_mask"].tolist() == [[True, True, False], [True, True, True]]
    assert set(model.trie.children[model.trie.children[0][3]]) == {model.catalog.eos_id, 4}
    scores = model.catalog_logprobs(batch, chunk_size=2)
    torch.testing.assert_close(scores.exp().sum(1), torch.ones(2))
    for row in range(2):
        mask = batch["prompt_mask"][row]
        prompt = batch["prompt_ids"][row, mask][None]
        single = {"prompt_ids": prompt, "prompt_mask": torch.ones_like(prompt, dtype=torch.bool)}
        torch.testing.assert_close(scores[row], model.catalog_logprobs(single)[0])
        target = batch["target_token_ids"][row, batch["target_token_mask"][row]]
        ids = torch.cat((prompt, target[:-1][None]), dim=1)
        reference = model.backbone(input_ids=ids).logits[:, -len(target):]
        torch.testing.assert_close(model(batch).logits[row, :len(target)], reference[0])
    generated = model.generate(batch, num_return_sequences=3, num_beams=3)
    assert generated.tolist() == (scores.argsort(1, descending=True) + 1).tolist()
    torch.manual_seed(41)
    samples = model.sample_items(batch, 2000)
    empirical = torch.stack([torch.bincount(row, minlength=4)[1:] / len(row) for row in samples])
    torch.testing.assert_close(empirical, scores.exp(), atol=.045, rtol=0)


def test_distribution_fit_and_pure_gflow_skips_sft(text_model):
    rewards = torch.tensor([[1., 2., 7.]])
    logits = torch.nn.Parameter(torch.zeros(3, 10))
    optimizer = torch.optim.Adam([logits], lr=.10)
    trie = text_model.trie
    nodes = [0, trie.children[0][3]]
    for _ in range(150):
        logp, _, offsets = trie.legal_logprobs(logits[:2], nodes)
        scores = torch.stack((logp[0] + logp[offsets[1]], logp[0] + logp[offsets[1] + 1], logp[1]))[None]
        loss, _ = trajectory_balance_loss(scores, rewards, rewards.sum().log())
        optimizer.zero_grad()
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        optimizer.step()
    torch.testing.assert_close(scores.detach().exp(), rewards / rewards.sum(), atol=.002, rtol=0)

    class NoSFT(torch.nn.Module):
        def compute_loss(self, *args, **kwargs):
            pytest.fail("Pure TB called the SFT method")

    text_model.train()
    method = GFlowMethod(
        GFlowConfig(sft_weight=0), candidate_sampler=None, sft_method=NoSFT(),
        tb_inputs=TextTrajectoryInputs(PopularityReward(np.array([1, 2, 7])), sampler="policy"),
    )
    result = method.compute_loss(text_model, batch_for(text_model))
    assert result.extra["loss_components"]["sft"].item() == 0
    result.loss.backward()
    assert text_model.training
    grads = [param.grad for param in text_model.parameters() if param.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.abs().sum() > 0 for grad in grads)


def test_text_subtb_uses_subtree_rewards_and_all_valid_segments(text_model):
    items = torch.tensor([[1, 2], [3, 1]])
    catalog_rewards = torch.tensor([[1., 2., 7.], [8., 1., 1.]])
    flows = text_model.trie.prefix_log_flows(items, catalog_rewards, reward_epsilon=1e-6)
    expected = torch.tensor([[[10., 3., 1., 1.], [10., 3., 2., 2.]],
                             [[10., 1., 1., 1.], [10., 9., 8., 1.]]]).log()
    torch.testing.assert_close(flows, expected)
    mask = torch.tensor([[[True, True, False], [True, True, True]],
                         [[True, True, False], [True, True, False]]])
    rewards = catalog_rewards.gather(1, items - 1)
    tokens = flows.diff(dim=-1).masked_fill(~mask, float("nan"))
    exact, _ = subtrajectory_balance_loss(tokens, flows, rewards, candidate_token_mask=mask, reduction="sum")
    torch.testing.assert_close(exact, torch.zeros(()))

    tokens[0, 0, 1] += .5
    weighted_sum, _ = subtrajectory_balance_loss(
        tokens, flows, rewards, candidate_token_mask=mask, subtb_lambda=.5, reduction="sum",
    )
    # The short title's EOS occurs in one single-edge segment and one two-edge segment.
    torch.testing.assert_close(weighted_sum, torch.tensor(.5**2 * (.5 + .5**2)))
    per_context_mean, _ = subtrajectory_balance_loss(
        tokens, flows, rewards, candidate_token_mask=mask, subtb_lambda=.5,
    )
    first_context_weight = 5 * .5 + 3 * .5**2 + .5**3
    torch.testing.assert_close(per_context_mean, weighted_sum / first_context_weight / 2)


@pytest.mark.parametrize("objective", ["tb", "subtb"])
def test_joint_loss_backpropagates_both_objectives(text_model, objective):
    method = GFlowMethod(
        GFlowConfig(objective=objective, sft_weight=1, gflow_weight=.3, subtb_reduction="sum"),
        candidate_sampler=None,
        sft_method=SFTMethod(SFTConfig(compute_train_metrics=False)),
        tb_inputs=TextTrajectoryInputs(PopularityReward(np.array([1, 2, 7])), sampler="policy"),
    )
    output = method.compute_loss(text_model, batch_for(text_model))
    components = output.extra["loss_components"]
    torch.testing.assert_close(output.loss, components["sft"] + .3 * components["gflow"])
    weight = text_model.backbone.get_output_embeddings().weight
    for component in components.values():
        gradient, = torch.autograd.grad(component, weight, retain_graph=True)
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_sasrec_axes_and_context_alignment(tmp_path, text_model):
    batch = batch_for(text_model)
    path = tmp_path / "full_train_logits.npy"
    manifest = tmp_path / "manifest.json"
    keys = reward_context_keys(batch, text_model.catalog)
    np.save(path, np.array([[20., 4., 0., 1.], [20., 1., 2., 3.]], dtype=np.float32))
    payload = {
        "version": 1, "split": "train", "split_sha256": "split", "teacher_train_sha256": "split",
        "teacher_training_split": "train", "teacher_checkpoint": "teacher.pt",
        "rows": keys[::-1], "item_raw_ids": ["other", "c", "a", "b"],
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    kwargs = dict(split="train", split_sha256="split", train_sha256="split", catalog=text_model.catalog,
                  popularity=PopularityReward(np.array([1, 2, 7])), row_chunk_size=1)
    reward = PrecomputedSASRecReward(path, manifest, **kwargs)
    expected = torch.tensor([[2., 3., 1.], [0., 1., 4.]]).softmax(dim=1) * torch.tensor([1., 2., 7.])
    torch.testing.assert_close(reward.catalog_rewards(batch), expected)
    selected, normalizer = reward.select(batch, torch.tensor([[2, 1], [1, 3]]))
    torch.testing.assert_close(selected, expected.gather(1, torch.tensor([[1, 0], [0, 2]])))
    torch.testing.assert_close(normalizer, expected.sum(1))
    with pytest.raises(ValueError, match="user/history"):
        reward.catalog_rewards({**batch, "retained_history_item_ids": [[1, 2], [3]]})
    manifest.write_text(json.dumps({**payload, "teacher_training_split": "test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        PrecomputedSASRecReward(path, manifest, **kwargs)


def tiny_tokenizer():
    words = ["<pad>", "<unk>", "<|im_end|>", "Back", "Again", "Action", "Café",
             "Duplicate", "(2005)", "(2010)", "<prompt>", "Undated"]
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="<prompt>", unk_token="<unk>", pad_token="<pad>",
        eos_token="<|im_end|>",
        chat_template="{{ bos_token }} {{ messages[0]['content'] }} {{ bos_token }}",
    )


def test_title_collisions_and_special_tokens():
    tokenizer = tiny_tokenizer()
    items, counts = build_text_items([
        {"raw_item_id": "a", "title": "Duplicate", "year": 2005},
        {"raw_item_id": "b", "title": "Duplicate", "details": {"Release date": "2010"}},
        {"raw_item_id": "c", "title": "Undated"}, {"raw_item_id": "d", "title": "Undated"},
        {"raw_item_id": "e", "title": "Cafe\u0301"},
        {"raw_item_id": "f", "title": "<|im_end|>"},
    ], tokenizer)
    assert {key: item.title for key, item in items.items()} == {
        "a": "Duplicate (2005)", "b": "Duplicate (2010)", "e": "Café",
    }
    assert counts["ambiguous_title"] == 2
    assert counts["invalid_title"] == 1


def test_text_cli_sft_gflow_joint_and_eval(tmp_path, monkeypatch):
    pretrained = tmp_path / "model"
    tiny_qwen(vocab_size=260).save_pretrained(pretrained)
    alphabet = ["<pad>", "<unk>", "<|im_end|>", "<prompt>", *sorted(ByteLevel.alphabet())]
    tokenizer = Qwen2Tokenizer(
        vocab={word: i for i, word in enumerate(alphabet)},
        unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>", bos_token="<prompt>",
        chat_template="{{ bos_token }} {{ messages[0]['content'] }} {{ bos_token }}",
    )
    tokenizer.save_pretrained(pretrained)
    reviews = [{"user_id": user, "parent_asin": item, "timestamp": timestamp, "rating": 5.0}
               for user in ("u", "v") for timestamp, item in enumerate("abcabcab", 1)]
    metadata = [{"parent_asin": id_, "title": title}
                for id_, title in zip("abc", ("Back", "Back Again", "Action"), strict=True)]
    for name, rows in (("reviews.jsonl", reviews), ("meta.jsonl", metadata)):
        (tmp_path / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = {
        "data": dict(reviews_path="reviews.jsonl", metadata_path="meta.jsonl", item_key="parent_asin",
                     split_strategy="global_time", global_val_timestamp=5, global_test_timestamp=7,
                     batch_size=2, eval_batch_size=2, num_workers=0, pin_memory=False,
                     processed_cache_dir="cache"),
        "model": {"pretrained": "model", "max_context_tokens": 256, "gradient_checkpointing": True},
        "training": {"max_epochs": 1, "max_steps": 1, "progress_bar": False, "max_eval_batches": 1},
        "evaluation": {"ks": [1, 2], "max_batches": 1, "score_chunk_size": 2, "distribution_batches": 1},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    common = ["--config", str(config_path), "--device", "cpu"]
    with pytest.raises(RuntimeError, match="Prepared text data is missing"):
        main([*common, "--mode", "sft", "--output", str(tmp_path / "uncached"), "--require-prepared"])
    with monkeypatch.context() as prepare_only:
        def unexpected_model_load(*args, **kwargs):
            pytest.fail("CPU data preparation must not load model weights")

        prepare_only.setattr("scripts.run_text_rec.AutoModelForCausalLM.from_pretrained", unexpected_model_load)
        main([*common, "--mode", "prepare", "--output", str(tmp_path / "prepared")])

    def unexpected_metadata_load(*args, **kwargs):
        pytest.fail("A required cache must be used without rereading metadata")

    monkeypatch.setattr("flowrec.text_rec.load_metadata_frame", unexpected_metadata_load)
    monkeypatch.setattr("flowrec.data.datamodule.load_interactions_frame", unexpected_metadata_load)
    common += ["--require-prepared"]
    checkpoints: dict[str, Path] = {}
    for mode in ("sft", "gflow", "joint", "eval", "export-contexts"):
        output = tmp_path / mode
        args = [*common, "--output", str(output), "--mode", mode]
        if mode in {"gflow", "eval"}:
            args += ["--checkpoint", str(checkpoints["sft" if mode == "gflow" else "joint"])]
        if mode == "export-contexts":
            args += ["--split", "train"]
        main(args)
        if mode == "export-contexts":
            manifest = json.loads((output / "sasrec_manifest.json").read_text(encoding="utf-8"))
            assert manifest["item_raw_ids"] == ["a", "b", "c"]
            assert manifest["rows"]
            continue
        metrics = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
        assert metrics["distribution_examples"] == 2
        assert 0 <= metrics["hr@1"] <= metrics["hr@2"] <= 1
        assert 0 <= metrics["js"] < 1
        assert {"coverage@2", "word_entropy@2", "dgu@2", "mgu@2"} <= metrics.keys()
        if mode != "eval":
            checkpoints[mode] = output / "last.pt"
            payload = torch.load(checkpoints[mode], weights_only=True)
            assert payload["trainer_state"]["optimizer_step"] == 1
            assert payload["method_name"] == mode
    config["gflow"] = {
        "objective": "subtb", "weight": .005, "subtb_reduction": "sum", "sampler": "policy",
        "num_samples": 1, "include_target": False,
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    joint_subtb = tmp_path / "joint-subtb"
    main([*common, "--mode", "joint", "--output", str(joint_subtb)])
    assert (joint_subtb / "best.pt").exists()
    assert "train/gflow/subtb_loss" in (joint_subtb / "training.jsonl").read_text(encoding="utf-8")
    del config["gflow"]
    manifest["teacher_checkpoint"] = "fixture-sasrec.pt"
    manifest["rows"].reverse()
    artifact = tmp_path / "export-contexts" / "sasrec_manifest.json"
    artifact.write_text(json.dumps(manifest), encoding="utf-8")
    np.save(tmp_path / "full_train_logits.npy", np.tile([0., 1., 2.], (len(manifest["rows"]), 1)))
    config["reward"] = {
        "name": "sasrec", "train": {"logits": "full_train_logits.npy", "manifest": str(artifact)},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    personalized = tmp_path / "personalized"
    main([*common, "--mode", "gflow", "--checkpoint", str(checkpoints["sft"]), "--output", str(personalized)])
    assert (personalized / "best.pt").exists()

    config["training"].update(max_epochs=2, max_steps=2)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    continued = tmp_path / "resumed-sft"
    main([*common, "--mode", "sft", "--resume", str(checkpoints["sft"]), "--output", str(continued)])
    payload = torch.load(continued / "last.pt", weights_only=True)
    assert payload["trainer_state"]["optimizer_step"] == 2
    assert payload["trainer_state"]["epoch"] == 1
