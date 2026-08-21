from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, List
from zipfile import ZipFile

import torch
from datasets import load_dataset
from loguru import logger
from PIL import Image

from .util import prefer_ipv4


IMAGE_PLACEHOLDER = "<image>"
ROOT_DIR = Path(__file__).resolve().parents[4]
PROMPT_TEMPLATE_ALIASES: dict[str, str] = {
    "identity": "{user_text}",
    "original": "{user_text}",
    "brief_wrap": "Describe the image briefly and answer the request below.\n\n{user_text}",
    "inspect_wrap": "Carefully inspect the image and then respond to the following request.\n\n{user_text}",
    "caption_wrap": "Provide a concise, image-grounded response to this request.\n\n{user_text}",
}


@dataclass
class VLMSample:
    """A single image-conditioned assistant response sample."""

    image: Any
    prefix_messages: list[dict[str, Any]]
    full_messages: list[dict[str, Any]]
    assistant_text: str
    metadata: dict[str, Any]


@dataclass
class PreparedVLMExample:
    """Processor outputs for one full multimodal conversation."""

    inputs: dict[str, torch.Tensor]
    input_ids: torch.Tensor
    assistant_positions: list[int]
    assistant_token_ids: list[int]
    prefix_len: int


def infer_vlm_family(model_id: str | None, explicit_family: str | None = None) -> str:
    if explicit_family:
        return str(explicit_family).strip().lower()
    model_text = str(model_id or "").strip().lower()
    if "qwen2.5-vl" in model_text:
        return "qwen25_vl"
    if "qwen2-vl" in model_text:
        return "qwen2_vl"
    if "llava-next" in model_text or "open-llava-next" in model_text:
        return "llava_next"
    if "llama-3.2" in model_text and "vision" in model_text:
        return "mllama"
    return "auto"


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def _content_with_image(image: Any, text: str) -> list[dict[str, Any]]:
    clean_text = text.replace(IMAGE_PLACEHOLDER, "").strip()
    content: list[dict[str, Any]] = [{"type": "image", "image": image}]
    if clean_text:
        content.append({"type": "text", "text": clean_text})
    return content


def _content_text_only(text: str) -> list[dict[str, Any]]:
    clean_text = text.replace(IMAGE_PLACEHOLDER, "").strip()
    return [{"type": "text", "text": clean_text}]


def normalize_processor_prompt_text(text: str, *, processor: Any, vlm_family: str | None = None) -> str:
    normalized = str(text)
    family = infer_vlm_family(None, vlm_family)
    if family == "llava_next" and IMAGE_PLACEHOLDER in normalized:
        image_token = str(getattr(processor, "image_token", "")).strip()
        if image_token:
            normalized = normalized.replace(IMAGE_PLACEHOLDER, image_token)
    return normalized


def render_prompt_template(user_text: str, template_name: str) -> str:
    normalized = str(template_name).strip()
    if not normalized:
        normalized = "identity"
    template = PROMPT_TEMPLATE_ALIASES.get(normalized, normalized)
    base_text = str(user_text).strip()
    try:
        rendered = template.format(user_text=base_text)
    except Exception:
        rendered = template
    return str(rendered).strip()


def _extract_message_images(messages: list[dict[str, Any]]) -> list[Any]:
    images: list[Any] = []
    for message in messages:
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).strip().lower()
            if item_type == "image" and "image" in item:
                images.append(item["image"])
    return images


def build_single_processor_vision_kwargs(
    messages: list[dict[str, Any]],
    *,
    vlm_family: str | None = None,
) -> dict[str, Any]:
    family = infer_vlm_family(None, vlm_family)
    if family in {"qwen2_vl", "qwen25_vl"}:
        try:
            from qwen_vl_utils import process_vision_info

            images, videos = process_vision_info(messages)
            kwargs: dict[str, Any] = {}
            if images:
                kwargs["images"] = images
            if videos:
                kwargs["videos"] = videos
            return kwargs
        except ImportError:
            logger.warning("qwen_vl_utils not available; falling back to generic image extraction")

    images = _extract_message_images(messages)
    if not images:
        return {}
    return {"images": images}


def build_batch_processor_vision_kwargs(
    messages_batch: list[list[dict[str, Any]]],
    *,
    vlm_family: str | None = None,
) -> dict[str, Any]:
    family = infer_vlm_family(None, vlm_family)
    if family in {"qwen2_vl", "qwen25_vl"}:
        try:
            from qwen_vl_utils import process_vision_info

            images, videos = process_vision_info(messages_batch)
            kwargs: dict[str, Any] = {}
            if images:
                kwargs["images"] = images
            if videos:
                kwargs["videos"] = videos
            return kwargs
        except ImportError:
            logger.warning("qwen_vl_utils not available; falling back to generic image extraction")

    images_per_message = [_extract_message_images(messages) for messages in messages_batch]
    if not any(images_per_message):
        return {}
    flattened: list[Any] = []
    for images in images_per_message:
        if len(images) == 0:
            raise ValueError("Mixed image/no-image batches are not supported in generic VLM batching")
        flattened.append(images if len(images) > 1 else images[0])
    return {"images": flattened}


@lru_cache(maxsize=8)
def _open_zip_archive(zip_path: str) -> ZipFile:
    return ZipFile(zip_path)


def _normalize_zip_paths(image_zip_paths: Any) -> list[str]:
    if image_zip_paths is None:
        return []
    if isinstance(image_zip_paths, str):
        text = image_zip_paths.strip()
        if not text:
            return []
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(image_zip_paths, (list, tuple)):
        return [str(part) for part in image_zip_paths if str(part).strip()]
    return [str(image_zip_paths)]


def _resolve_repo_path(path_value: str) -> Path:
    candidate = Path(os.path.expanduser(str(path_value)))
    if candidate.is_absolute():
        return candidate

    direct = candidate.resolve()
    if direct.exists():
        return direct

    return (ROOT_DIR / candidate).resolve()


def _load_image_from_path(
    image_value: str,
    image_root: str | None = None,
    image_zip_paths: Any = None,
) -> Image.Image | None:
    candidate = _resolve_repo_path(image_value)
    if not candidate.exists():
        if image_root is not None:
            root_path = _resolve_repo_path(image_root)
            candidate = root_path / image_value
    if not candidate.exists():
        for zip_path in _normalize_zip_paths(image_zip_paths):
            archive = _open_zip_archive(str(_resolve_repo_path(zip_path)))
            for archive_name in (image_value, f"images/{image_value}"):
                try:
                    with archive.open(archive_name) as f:
                        with Image.open(BytesIO(f.read())) as image:
                            return image.convert("RGB")
                except KeyError:
                    continue
        return None
    with Image.open(candidate) as image:
        return image.convert("RGB")


def _extract_image(
    sample: dict[str, Any],
    image_root: str | None = None,
    image_zip_paths: Any = None,
) -> Any | None:
    metadata = sample.get("metadata", {}) if isinstance(sample.get("metadata"), dict) else {}
    metadata_image_root = metadata.get("local_image_root")
    metadata_image_zips = metadata.get("local_image_zip_paths")
    effective_image_root = image_root or metadata_image_root
    effective_image_zips = image_zip_paths or metadata_image_zips
    for key in ("image", "images"):
        if key not in sample:
            continue
        value = sample[key]
        if isinstance(value, list):
            value = value[0] if value else None
        if isinstance(value, str):
            return _load_image_from_path(
                value,
                image_root=effective_image_root,
                image_zip_paths=effective_image_zips,
            )
        return value
    return None


def _first_user_assistant_pair(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    user_msg: dict[str, Any] | None = None
    for msg in messages:
        role = msg.get("role")
        if role == "user" and user_msg is None:
            user_msg = msg
            continue
        if role == "assistant" and user_msg is not None:
            return user_msg, msg
    raise ValueError("Could not find a user->assistant pair in messages")


def normalize_sample(
    raw_sample: dict[str, Any],
    messages_column: str = "messages",
    image_root: str | None = None,
    image_zip_paths: Any = None,
) -> VLMSample | None:
    """Convert a dataset record into one image-conditioned user/assistant pair."""
    image = _extract_image(
        raw_sample,
        image_root=image_root,
        image_zip_paths=image_zip_paths,
    )
    if image is None or messages_column not in raw_sample:
        return None

    messages = raw_sample[messages_column]
    if not isinstance(messages, list):
        return None

    try:
        user_msg, assistant_msg = _first_user_assistant_pair(messages)
    except ValueError:
        return None

    user_text = _as_text(user_msg.get("content", ""))
    assistant_text = _as_text(assistant_msg.get("content", "")).strip()
    if not assistant_text:
        return None

    prefix_messages = [
        {
            "role": "user",
            "content": _content_with_image(image, user_text),
        }
    ]
    full_messages = [
        prefix_messages[0],
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]
    return VLMSample(
        image=image,
        prefix_messages=prefix_messages,
        full_messages=full_messages,
        assistant_text=assistant_text,
        metadata={
            "user_text": user_text,
            "original_user_text": user_text,
            "assistant_text": assistant_text,
            "prompt_template": "identity",
        },
    )


def _rebuild_sample(
    sample: VLMSample,
    *,
    image: Any | None,
    include_image: bool,
    user_text: str | None = None,
    prompt_template: str | None = None,
) -> VLMSample:
    current_user_text = str(sample.metadata.get("user_text", ""))
    user_text = current_user_text if user_text is None else str(user_text)
    assistant_text = sample.assistant_text
    if include_image:
        prefix_messages = [
            {
                "role": "user",
                "content": _content_with_image(image, user_text),
            }
        ]
    else:
        prefix_messages = [
            {
                "role": "user",
                "content": _content_text_only(user_text),
            }
        ]
    full_messages = [
        prefix_messages[0],
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]
    return replace(
        sample,
        image=image,
        prefix_messages=prefix_messages,
        full_messages=full_messages,
        metadata={
            **sample.metadata,
            "user_text": user_text,
            "probe_condition_include_image": include_image,
            "prompt_template": (
                str(prompt_template)
                if prompt_template is not None
                else str(sample.metadata.get("prompt_template", "identity"))
            ),
        },
    )


def _make_blank_image(image: Any) -> Image.Image:
    width, height = image.size
    return Image.new("RGB", (width, height), color=(255, 255, 255))


def _make_gaussian_noise_image(image: Any, *, seed: int) -> Image.Image:
    width, height = image.size
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    noise = torch.randn((height, width, 3), generator=generator, dtype=torch.float32)
    noise = noise * 64.0 + 127.5
    noise = noise.clamp(0.0, 255.0).to(torch.uint8).numpy()
    return Image.fromarray(noise, mode="RGB")


def _deranged_permutation(length: int, seed: int) -> list[int]:
    if length <= 1:
        return list(range(length))
    rng = random.Random(seed)
    perm = list(range(length))
    for _ in range(100):
        rng.shuffle(perm)
        if all(idx != perm[idx] for idx in range(length)):
            return perm
    return perm[1:] + perm[:1]


def apply_vlm_replacement_images(
    samples: list[VLMSample],
    *,
    replacement_images: list[Any],
    condition_name: str,
) -> list[VLMSample]:
    if len(samples) != len(replacement_images):
        raise ValueError(
            f"Replacement image count mismatch: got {len(replacement_images)} images for {len(samples)} samples"
        )
    rewritten: list[VLMSample] = []
    for sample, image in zip(samples, replacement_images):
        rewritten.append(
            _rebuild_sample(
                sample,
                image=image,
                include_image=True,
            )
        )
    for idx, sample in enumerate(rewritten):
        sample.metadata["probe_condition"] = str(condition_name)
        sample.metadata["probe_condition_index"] = idx
    return rewritten


def apply_vlm_same_dataset_counterfactual(
    samples: list[VLMSample],
    *,
    seed: int = 0,
    condition_name: str = "same_domain_counterfactual_image",
) -> list[VLMSample]:
    permutation = _deranged_permutation(len(samples), seed)
    replacement_images = [samples[idx].image for idx in permutation]
    return apply_vlm_replacement_images(
        samples,
        replacement_images=replacement_images,
        condition_name=condition_name,
    )


def apply_vlm_cross_dataset_counterfactual(
    samples: list[VLMSample],
    *,
    replacement_pool: list[VLMSample],
    seed: int = 0,
    condition_name: str = "cross_domain_counterfactual_image",
) -> list[VLMSample]:
    if not replacement_pool:
        raise ValueError("replacement_pool must be non-empty for cross-dataset counterfactual construction")
    rng = random.Random(seed)
    replacement_images = [replacement_pool[rng.randrange(len(replacement_pool))].image for _ in samples]
    return apply_vlm_replacement_images(
        samples,
        replacement_images=replacement_images,
        condition_name=condition_name,
    )


def apply_vlm_probe_condition(
    samples: list[VLMSample],
    *,
    condition: str,
    seed: int = 0,
) -> list[VLMSample]:
    normalized = str(condition).strip().lower()
    if normalized in {"correct", "correct_image", "default"}:
        return samples
    if normalized in {"text_only", "text-only"}:
        return [_rebuild_sample(sample, image=None, include_image=False) for sample in samples]
    if normalized in {"blank_image", "blank-image", "null_image", "null-image"}:
        return [
            _rebuild_sample(sample, image=_make_blank_image(sample.image), include_image=True)
            for sample in samples
        ]
    if normalized in {"gaussian_noise", "gaussian-noise", "noise_image", "noise-image"}:
        return [
            _rebuild_sample(
                sample,
                image=_make_gaussian_noise_image(sample.image, seed=seed + idx),
                include_image=True,
            )
            for idx, sample in enumerate(samples)
        ]
    if normalized in {"shuffled_image", "shuffled-image"}:
        permutation = _deranged_permutation(len(samples), seed)
        shuffled_images = [samples[idx].image for idx in permutation]
        return [
            _rebuild_sample(sample, image=shuffled_images[idx], include_image=True)
            for idx, sample in enumerate(samples)
        ]
    raise ValueError(f"Unknown VLM probe condition: {condition}")


def apply_vlm_prompt_template(
    samples: list[VLMSample],
    *,
    template_name: str,
) -> list[VLMSample]:
    normalized = str(template_name).strip()
    if not normalized or normalized in {"identity", "original"}:
        return samples
    rewritten: list[VLMSample] = []
    for sample in samples:
        original_user_text = str(
            sample.metadata.get("original_user_text", sample.metadata.get("user_text", ""))
        )
        user_text = render_prompt_template(original_user_text, normalized)
        include_image = bool(sample.metadata.get("probe_condition_include_image", sample.image is not None))
        rewritten.append(
            _rebuild_sample(
                sample,
                image=sample.image,
                include_image=include_image,
                user_text=user_text,
                prompt_template=normalized,
            )
        )
    return rewritten


def _load_local_json_records(
    json_path: str,
    *,
    max_samples: int,
    seed: int | None,
    messages_column: str,
    image_root: str | None,
    image_zip_paths: Any,
) -> list[VLMSample]:
    resolved_json_path = _resolve_repo_path(json_path)
    with resolved_json_path.open(encoding="utf-8") as f:
        records = json.load(f)
    assert isinstance(records, list), f"Expected a list of records in {resolved_json_path}"
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(records)

    out: list[VLMSample] = []
    for raw in records:
        if len(out) >= max_samples:
            break
        sample = normalize_sample(
            dict(raw),
            messages_column=messages_column,
            image_root=image_root,
            image_zip_paths=image_zip_paths,
        )
        if sample is None:
            continue
        out.append(sample)
    return out


def load_vlm_samples(
    dataset_entry: dict[str, Any],
    *,
    split: str,
    max_samples: int,
    seed: int | None,
    messages_column: str = "messages",
    hf_ipv4_only: bool = False,
) -> list[VLMSample]:
    """Load a multimodal dataset and return valid image-conditioned samples."""
    local_json_path = dataset_entry.get("local_json_path")
    image_root = dataset_entry.get("image_root")
    image_zip_paths = dataset_entry.get("image_zip_paths", dataset_entry.get("image_zip_path"))
    if local_json_path:
        logger.info(
            f"Loading local VLM json dataset {local_json_path} image_root={image_root}"
        )
        out = _load_local_json_records(
            str(local_json_path),
            max_samples=max_samples,
            seed=seed,
            messages_column=messages_column,
            image_root=image_root,
            image_zip_paths=image_zip_paths,
        )
        assert len(out) > 0, f"No valid VLM samples found in local json {local_json_path}"
        logger.info(f"Loaded {len(out)} valid local VLM samples from {local_json_path}")
        return out

    dataset_id = str(dataset_entry["id"])
    subset = dataset_entry.get("subset", None)
    streaming = bool(dataset_entry.get("streaming", False))
    logger.info(
        f"Loading VLM dataset {dataset_id} split={split} subset={subset} streaming={streaming}"
    )
    with prefer_ipv4(hf_ipv4_only):
        ds = load_dataset(dataset_id, name=subset, split=split, streaming=streaming)
    if seed is not None and not streaming:
        ds = ds.shuffle(seed=seed)

    out: list[VLMSample] = []
    iterator: Iterable[Any] = ds
    for raw in iterator:
        if len(out) >= max_samples:
            break
        sample = normalize_sample(
            dict(raw),
            messages_column=messages_column,
            image_root=image_root,
            image_zip_paths=image_zip_paths,
        )
        if sample is None:
            continue
        out.append(sample)

    assert len(out) > 0, f"No valid VLM samples found in {dataset_id}"
    logger.info(f"Loaded {len(out)} valid VLM samples from {dataset_id}")
    return out


def _move_inputs_to_device(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def _common_prefix_len(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.ndim == b.ndim == 1
    limit = min(int(a.numel()), int(b.numel()))
    for i in range(limit):
        if int(a[i].item()) != int(b[i].item()):
            return i
    return limit


def prepare_vlm_example(
    sample: VLMSample,
    *,
    processor: Any,
    n_positions: int,
    device: torch.device,
    vlm_family: str | None = None,
) -> PreparedVLMExample | None:
    """Prepare one VLM sample and locate assistant response token positions.

    The image is included in both prefix and full inputs. Assistant token positions are
    derived from the caller-provided processor, so different models can prepare the same
    raw sample independently when their tokenization/chat templates differ.
    """
    prefix_text = processor.apply_chat_template(
        sample.prefix_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = processor.apply_chat_template(
        sample.full_messages, tokenize=False, add_generation_prompt=False
    )
    prefix_text = normalize_processor_prompt_text(prefix_text, processor=processor, vlm_family=vlm_family)
    full_text = normalize_processor_prompt_text(full_text, processor=processor, vlm_family=vlm_family)

    prefix_vision_kwargs = build_single_processor_vision_kwargs(
        sample.prefix_messages,
        vlm_family=vlm_family,
    )
    full_vision_kwargs = build_single_processor_vision_kwargs(
        sample.full_messages,
        vlm_family=vlm_family,
    )

    prefix_inputs = processor(
        text=[prefix_text],
        padding=False,
        return_tensors="pt",
        **prefix_vision_kwargs,
    )
    full_inputs = processor(
        text=[full_text],
        padding=False,
        return_tensors="pt",
        **full_vision_kwargs,
    )

    prefix_ids = prefix_inputs["input_ids"][0].detach().cpu()
    full_ids = full_inputs["input_ids"][0].detach().cpu()
    prefix_len = _common_prefix_len(prefix_ids, full_ids)
    if prefix_len < int(prefix_ids.numel()):
        if full_text.startswith(prefix_text) and prefix_len >= int(prefix_ids.numel()) - 2:
            logger.warning(
                "Prefix/full token mismatch near assistant boundary: "
                f"matched {prefix_len}/{int(prefix_ids.numel())}; continuing with relaxed alignment"
            )
        else:
            logger.warning(
                "Prefix/full token mismatch: "
                f"matched {prefix_len}/{int(prefix_ids.numel())}; skipping sample"
            )
            return None
    if int(full_ids.numel()) < prefix_len + n_positions:
        return None

    positions = list(range(prefix_len, prefix_len + n_positions))
    assistant_token_ids = [int(full_ids[pos].item()) for pos in positions]
    inputs_moved = _move_inputs_to_device(dict(full_inputs), device)
    return PreparedVLMExample(
        inputs=inputs_moved,
        input_ids=full_ids,
        assistant_positions=positions,
        assistant_token_ids=assistant_token_ids,
        prefix_len=prefix_len,
    )
