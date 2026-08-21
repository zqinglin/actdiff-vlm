from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from diffing.methods.vlm_activation_difference_lens.data import _common_prefix_len


def _resolve_model_ref(model_ref: str) -> str:
    expanded = os.path.expanduser(model_ref)
    if Path(expanded).exists():
        return str(Path(expanded).resolve())
    return model_ref


def _resolve_repo_path(path_ref: str) -> Path:
    expanded = Path(os.path.expanduser(path_ref))
    if expanded.is_absolute():
        return expanded.resolve()
    direct = expanded.resolve()
    if direct.exists():
        return direct
    return (ROOT_DIR / expanded).resolve()


def _to_portable_path_str(path_ref: str) -> str:
    resolved = _resolve_repo_path(path_ref)
    try:
        return resolved.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(resolved)


def _portable_model_ref(model_ref: str) -> str:
    text = str(model_ref).strip()
    if not text:
        return text

    normalized = text.replace("\\", "/")
    match = re.search(r"/models--([^/]+)--([^/]+)/snapshots/[^/]+/?$", normalized)
    if match:
        owner, repo = match.groups()
        return f"{owner}/{repo}"
    return text


def _load_records(path: str) -> list[dict[str, Any]]:
    resolved_path = _resolve_repo_path(path)
    with resolved_path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {resolved_path}")
    return [dict(row) for row in data]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _ensure_safe_output_dir(output_dir: Path, *, resume_from_checkpoint: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume_from_checkpoint.strip():
        return
    allowed_helper_files = {"job_summary_resolved.json"}
    remaining_entries = [
        entry.name
        for entry in output_dir.iterdir()
        if entry.name not in allowed_helper_files
    ]
    if remaining_entries:
        raise ValueError(
            f"Output dir {output_dir} is not empty. "
            "Use a fresh directory or pass --resume-from-checkpoint."
        )


def _parse_image_zips(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(part) for part in raw if str(part).strip()]
    return [str(raw)]


def _load_local_image(image_ref: Any, metadata: dict[str, Any]) -> Any | None:
    from diffing.methods.vlm_activation_difference_lens.data import _load_image_from_path

    if image_ref is None:
        return None
    if not isinstance(image_ref, str):
        return image_ref
    image_root = metadata.get("local_image_root")
    image_zips = metadata.get("local_image_zip_paths")
    return _load_image_from_path(
        image_ref,
        image_root=image_root if image_root else None,
        image_zip_paths=_parse_image_zips(image_zips),
    )


def _as_canonical_messages(record: dict[str, Any]) -> tuple[Any | None, list[dict[str, Any]], list[dict[str, Any]]]:
    messages = record.get("messages")
    image_ref = record.get("image")
    metadata = dict(record.get("metadata", {}))
    image = _load_local_image(image_ref, metadata)
    if image is None:
        return None, [], []

    if not isinstance(messages, list) or len(messages) < 2:
        return None, [], []
    user_msg = messages[0]
    assistant_msg = messages[1]
    if str(user_msg.get("role", "")).lower() != "user":
        return None, [], []
    if str(assistant_msg.get("role", "")).lower() != "assistant":
        return None, [], []

    user_content = user_msg.get("content", [])
    if not isinstance(user_content, list):
        return None, [], []
    text_parts: list[str] = []
    for item in user_content:
        if isinstance(item, dict) and item.get("type") == "text":
            text_parts.append(str(item.get("text", "")))
    user_text = "\n".join(part for part in text_parts if part.strip()).replace("<image>", "").strip()

    assistant_content = assistant_msg.get("content", [])
    assistant_parts: list[str] = []
    if isinstance(assistant_content, list):
        for item in assistant_content:
            if isinstance(item, dict) and item.get("type") == "text":
                assistant_parts.append(str(item.get("text", "")))
    assistant_text = "\n".join(part for part in assistant_parts if part.strip()).strip()
    if not user_text or not assistant_text:
        return None, [], []

    prefix_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    full_messages = [
        prefix_messages[0],
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]
    return image, prefix_messages, full_messages


class LocalCanonicalVLMDataset(Dataset):
    def __init__(self, manifest_path: str, *, max_samples: int | None = None, seed: int = 0):
        records = _load_records(manifest_path)
        rng = random.Random(seed)
        rng.shuffle(records)
        out: list[dict[str, Any]] = []
        for record in records:
            image, prefix_messages, full_messages = _as_canonical_messages(record)
            if image is None:
                continue
            payload = dict(record)
            payload["_prefix_messages"] = prefix_messages
            payload["_full_messages"] = full_messages
            out.append(payload)
            if max_samples is not None and max_samples > 0 and len(out) >= max_samples:
                break
        if not out:
            raise ValueError(f"No usable VLM samples found in {manifest_path}")
        self.records = out

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


@dataclass
class VLMTrainCollator:
    processor: Any

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        from qwen_vl_utils import process_vision_info

        prefix_lengths: list[int] = []
        full_texts: list[str] = []
        full_messages_batch: list[list[dict[str, Any]]] = []

        original_padding_side = getattr(self.processor.tokenizer, "padding_side", "right")
        self.processor.tokenizer.padding_side = "right"
        try:
            for sample in batch:
                prefix_messages = sample["_prefix_messages"]
                full_messages = sample["_full_messages"]
                prefix_text = self.processor.apply_chat_template(
                    prefix_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                full_text = self.processor.apply_chat_template(
                    full_messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                prefix_images, prefix_videos = process_vision_info(prefix_messages)
                full_images, full_videos = process_vision_info(full_messages)
                prefix_inputs = self.processor(
                    text=[prefix_text],
                    images=prefix_images,
                    videos=prefix_videos,
                    padding=False,
                    return_tensors="pt",
                )
                full_inputs_single = self.processor(
                    text=[full_text],
                    images=full_images,
                    videos=full_videos,
                    padding=False,
                    return_tensors="pt",
                )
                prefix_len = _common_prefix_len(
                    prefix_inputs["input_ids"][0].detach().cpu(),
                    full_inputs_single["input_ids"][0].detach().cpu(),
                )
                prefix_lengths.append(prefix_len)
                full_texts.append(full_text)
                full_messages_batch.append(full_messages)

            images, videos = process_vision_info(full_messages_batch)
            model_inputs = self.processor(
                text=full_texts,
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
            )
        finally:
            self.processor.tokenizer.padding_side = original_padding_side

        labels = model_inputs["input_ids"].clone()
        for row_idx, prefix_len in enumerate(prefix_lengths):
            labels[row_idx, :prefix_len] = -100
        if "attention_mask" in model_inputs:
            labels[model_inputs["attention_mask"] == 0] = -100
        model_inputs["labels"] = labels
        return model_inputs


def _build_model(
    *,
    base_model_id: str,
    dtype_name: str,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    attn_implementation: str,
    gradient_checkpointing: bool,
) -> Any:
    from peft import LoraConfig, get_peft_model

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        _resolve_model_ref(base_model_id),
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Qwen2.5-VL LoRA on canonical local VLM manifests.")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--processor-id", default="")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--save-only-adapter", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    _set_seed(args.seed)
    output_dir = Path(args.output_dir)
    _ensure_safe_output_dir(output_dir, resume_from_checkpoint=args.resume_from_checkpoint)

    processor_ref = args.processor_id.strip() or args.base_model_id
    processor = AutoProcessor.from_pretrained(
        _resolve_model_ref(processor_ref),
        trust_remote_code=True,
    )

    dataset = LocalCanonicalVLMDataset(
        args.train_manifest,
        max_samples=args.max_train_samples if args.max_train_samples > 0 else None,
        seed=args.seed,
    )
    logger.info(f"Loaded {len(dataset)} training samples from {args.train_manifest}")

    dtype_name = "bfloat16" if args.bf16 or (not args.fp16) else "float16"
    model = _build_model(
        base_model_id=args.base_model_id,
        dtype_name=dtype_name,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.dataloader_num_workers,
        bf16=bool(args.bf16 and not args.fp16),
        fp16=bool(args.fp16),
        report_to=[],
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=VLMTrainCollator(processor=processor),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    summary = {
        "base_model_id": _portable_model_ref(args.base_model_id),
        "processor_id": _portable_model_ref(processor_ref),
        "train_manifest": _to_portable_path_str(args.train_manifest),
        "num_train_samples": len(dataset),
        "seed": args.seed,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"Finished training. Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
