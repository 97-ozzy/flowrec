from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowrec.data.datamodule import AmazonReviewDataConfig
from flowrec.evaluation.text import TextEvalConfig, TextExperimentMethod, evaluate_text
from flowrec.ft_methods.gflow.config import GFlowConfig
from flowrec.ft_methods.gflow.method import GFlowMethod
from flowrec.ft_methods.sft.config import SFTConfig
from flowrec.ft_methods.sft.method import SFTMethod
from flowrec.rewards.text import PopularityReward, PrecomputedSASRecReward, reward_context_keys
from flowrec.text_rec import build_text_model, prepare_text_data, read_text_checkpoint
from flowrec.training.loggers import JsonlExperimentLogger, to_jsonable
from flowrec.training.trainer import Trainer, TrainerConfig
from flowrec.trajectories.text import TextTrajectoryInputs


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(to_jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def resolve_path(value: str | Path, base: Path) -> Path:
    return (base / value).resolve()


def build_reward(config, split, *, base, catalog, popularity, fingerprints):
    reward = config.get("reward", {})
    kind = reward.get("name", "popularity")
    if kind not in {"popularity", "sasrec"}:
        raise ValueError("reward.name must be popularity or sasrec")
    source = reward.get(split) if kind == "sasrec" else None
    if kind == "sasrec" and split == "train" and source is None:
        raise ValueError("SASRec training requires reward.train.logits and reward.train.manifest")
    if not source:
        return popularity, "popularity"
    return PrecomputedSASRecReward(
        resolve_path(source["logits"], base), resolve_path(source["manifest"], base),
        split=split, split_sha256=fingerprints[split], train_sha256=fingerprints["train"],
        catalog=catalog, popularity=popularity, temperature=float(reward.get("temperature", 1)),
        row_chunk_size=int(reward.get("row_chunk_size", 16)),
    ), "sasrec"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or evaluate textual next-item recommendation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["prepare", "sft", "gflow", "joint", "eval", "export-contexts"], required=True)
    parser.add_argument("--checkpoint", type=Path, help="SFT weights for gflow, or any checkpoint for eval")
    parser.add_argument("--resume", type=Path, help="Continue the same mode from last.pt or epoch_N.pt")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--require-prepared", action="store_true", help="Require a matching prepared data cache")
    args = parser.parse_args(argv)
    if args.resume and (args.checkpoint or args.mode not in {"sft", "gflow", "joint"}):
        parser.error("--resume is only for training and is mutually exclusive with --checkpoint")
    if args.resume and not (
        args.resume.name == "last.pt" or (
            args.resume.suffix == ".pt" and args.resume.stem.startswith("epoch_")
            and args.resume.stem.removeprefix("epoch_").isdigit()
        )
    ):
        parser.error("--resume requires an epoch-boundary checkpoint from last.pt or epoch_N.pt")
    if (args.mode == "eval" or (args.mode == "gflow" and not args.resume)) and not args.checkpoint:
        parser.error("Specify --checkpoint for eval or a new gflow stage")
    if args.checkpoint and args.mode not in {"eval", "gflow"}:
        parser.error("--checkpoint is only for eval or gflow")
    if args.mode != "export-contexts" and args.split == "train":
        parser.error("Use val or test for evaluation")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.mode == "prepare" and not config["data"].get("processed_cache_dir"):
        raise ValueError("Set data.processed_cache_dir in the config before running --mode prepare")
    base = config_path.parent
    settings = config["model"]
    model_id = str(settings["pretrained"])
    local_model = resolve_path(model_id, base)
    if local_model.is_dir():
        model_id = str(local_model)
    revision = settings.get("revision")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    data_values = dict(config["data"])
    allowlist_path = data_values.pop("catalog_allowlist", None)
    allowed_items = None
    if allowlist_path:
        allowed_items = resolve_path(allowlist_path, base).read_text(encoding="utf-8").splitlines()
    for key in ("reviews_path", "metadata_path", "processed_cache_dir"):
        if data_values.get(key):
            data_values[key] = resolve_path(data_values[key], base)
    data_config = AmazonReviewDataConfig(**data_values)
    random.seed(data_config.seed)
    np.random.seed(data_config.seed)
    torch.manual_seed(data_config.seed)
    prepared = prepare_text_data(
        data_config, tokenizer, eos_token=settings.get("eos_token", "<|im_end|>"),
        max_context_tokens=int(settings.get("max_context_tokens", 512)),
        max_title_tokens=int(settings.get("max_title_tokens", 96)),
        allowed_raw_item_ids=allowed_items,
        require_prepared=args.require_prepared,
    )
    data, catalog = prepared.data, prepared.catalog
    counts, fingerprints = prepared.train_counts, prepared.split_fingerprints
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "data_summary.json", {
        "title_filter": prepared.title_stats, "data": data.summary(),
        "catalog_sha256": catalog.fingerprint, "splits_sha256": fingerprints,
    })
    write_json(out / "catalog.json", [
        {"item_id": i, "raw_item_id": raw, "title": catalog.titles[i],
         "token_ids": catalog.paths[i], "train_count": int(counts[i - 1])}
        for i, raw in enumerate(catalog.raw_ids[1:], 1)
    ])
    resolved = {**config, "data": asdict(data.cfg), "model": {**settings, "pretrained": model_id}}
    if config["data"].get("catalog_allowlist"):
        resolved["data"]["catalog_allowlist"] = resolve_path(config["data"]["catalog_allowlist"], base)
    if config.get("reward"):
        resolved["reward"] = dict(config["reward"])
        for split in ("train", "val", "test"):
            if source := resolved["reward"].get(split):
                resolved["reward"][split] = {name: resolve_path(source[name], base) for name in ("logits", "manifest")}
    write_json(out / "resolved_config.json", {"source": str(config_path), "mode": args.mode, **resolved})
    if args.mode == "prepare":
        logging.info("Prepared text data in %s", data_config.processed_cache_dir)
        return
    if args.mode == "export-contexts":
        dataset = getattr(data, f"{args.split}_dataset")
        loader = data._eval_dataloader(dataset)
        rows = []
        with (out / "contexts.jsonl").open("w", encoding="utf-8") as handle:
            for batch in loader:
                for key, history in zip(reward_context_keys(batch, catalog), batch["retained_history_item_ids"], strict=True):
                    rows.append(key)
                    handle.write(json.dumps({"key": key, "history": [catalog.raw_ids[item] for item in history]},
                                            ensure_ascii=False) + "\n")
        write_json(out / "sasrec_manifest.json", {
            "version": 1, "split": args.split, "split_sha256": fingerprints[args.split],
            "teacher_training_split": "train", "teacher_train_sha256": fingerprints["train"],
            "teacher_checkpoint": "", "item_raw_ids": catalog.raw_ids[1:], "rows": rows,
        })
        return

    checkpoint = args.checkpoint or args.resume
    logging.info("Loading Qwen weights from %s", model_id)
    backbone = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    if settings.get("gradient_checkpointing", False):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = build_text_model(backbone, prepared, pretrained=model_id, revision=revision)
    if checkpoint:
        payload = read_text_checkpoint(checkpoint, model)
        if args.mode == "gflow" and not args.resume and payload.get("method_name") != "sft":
            raise ValueError("A new gflow stage requires an SFT checkpoint")
        if args.resume and payload.get("method_name") != args.mode:
            raise ValueError("Resume checkpoint was saved by a different training mode")
        model.load_state_dict(payload["model_state_dict"])
        del payload

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    eval_values = dict(config.get("evaluation", {}))
    eval_values["ks"] = tuple(eval_values.get("ks", (5, 10)))
    evaluation = TextEvalConfig(**eval_values)
    popularity = PopularityReward(counts)
    if args.mode != "eval":
        sft = SFTMethod(SFTConfig(compute_train_metrics=False, compute_eval_metrics=False))
        method = sft
        if args.mode in {"gflow", "joint"}:
            reward, _ = build_reward(config, "train", base=base, catalog=catalog, popularity=popularity,
                                     fingerprints=fingerprints)
            gflow = dict(config.get("gflow", {}))
            weight = float(gflow.pop("weight", 1.0))
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("gflow.weight must be finite and positive")
            loss_options = {
                key: gflow.pop(key) for key in ("objective", "subtb_lambda", "subtb_max_length", "subtb_reduction")
                if key in gflow
            }
            method = GFlowMethod(
                GFlowConfig(sft_weight=float(args.mode == "joint"), gflow_weight=weight, **loss_options),
                candidate_sampler=None, sft_method=sft, tb_inputs=TextTrajectoryInputs(reward, **gflow),
            )
        experiment = TextExperimentMethod(method, evaluation)
        experiment.method_name = args.mode
        train_values = dict(config.get("training", {}))
        train_values.setdefault("monitor", f"val/ndcg@{max(evaluation.ks)}")
        train_values.setdefault("monitor_mode", "max")
        if evaluation.max_batches is not None:
            train_values.setdefault("max_eval_batches", evaluation.max_batches)
        train_values["checkpoint_dir"] = out
        trainer = Trainer.from_optimizer_config(
            model=model, method=experiment, cfg=TrainerConfig(**train_values), device=device,
            logger=JsonlExperimentLogger(out / "training.jsonl"), **config.get("optimizer", {}),
        )
        if args.resume:
            trainer.load_checkpoint(args.resume, map_location="cpu")
            trainer.state.epoch += 1
            if (
                trainer.state.epoch >= trainer.cfg.max_epochs
                or (trainer.cfg.max_steps is not None and trainer.state.global_step >= trainer.cfg.max_steps)
            ):
                raise ValueError("Increase the training budget to continue from this checkpoint")
            trainer.state.should_stop = False
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = trainer.fit(data.train_dataloader(), data.val_dataloader())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing = {"training_seconds": time.perf_counter() - start, **asdict(result.state)}
        if device.type == "cuda":
            timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            timing["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        selected = result.best_checkpoint_path
        if selected is None and args.resume:
            previous_best = args.resume.with_name("best.pt")
            if previous_best.is_file():
                best_payload = read_text_checkpoint(previous_best, model)
                if best_payload["trainer_state"].get("best_metric") == result.state.best_metric:
                    selected = str(previous_best)
                del best_payload
        selected = selected or result.last_checkpoint_path
        write_json(out / "training_summary.json", {**timing, "evaluation_checkpoint": selected})
        del trainer
        if selected:
            model.load_state_dict(read_text_checkpoint(Path(selected), model)["model_state_dict"])
    else:
        model.to(device)

    reward, reward_name = popularity, "popularity"
    if evaluation.distribution_batches:
        reward, reward_name = build_reward(config, args.split, base=base, catalog=catalog,
                                          popularity=popularity, fingerprints=fingerprints)
    loader = data.val_dataloader() if args.split == "val" else data.test_dataloader()
    metrics = evaluate_text(model, loader, evaluation, train_counts=counts, reward=reward, reward_name=reward_name)
    write_json(out / f"{args.split}_metrics.json", metrics)
    logging.info("%s metrics: %s", args.split, metrics)


if __name__ == "__main__":
    main()
