from __future__ import annotations

from collections import defaultdict
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import AutoConfig

from diffing.methods.diffing_method import DiffingMethod
from diffing.utils.agents.base_agent import BaseAgent

from .data import (
    VLMSample,
    PreparedVLMExample,
    apply_vlm_prompt_template,
    apply_vlm_probe_condition,
    build_batch_processor_vision_kwargs,
    infer_vlm_family,
    load_vlm_samples,
    normalize_processor_prompt_text,
    prepare_vlm_example,
)
from .hooks import extract_language_position_activations, project_with_lm_head
from .util import (
    dataset_dir_name,
    disable_transformers_adapter_probe,
    norms_path,
    prefer_ipv4,
    resolve_local_hf_snapshot_path,
    write_json,
)

ROOT_DIR = Path(__file__).resolve().parents[4]


def _torch_dtype(dtype_name: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(str(dtype_name), torch.bfloat16)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_raw_config_dict(model_id: str) -> dict[str, Any]:
    resolved_model_id = resolve_local_hf_snapshot_path(model_id) or model_id
    config_path = Path(resolved_model_id) / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_legacy_llava_checkpoint(model_id: str, explicit_family: str | None = None) -> bool:
    family = infer_vlm_family(model_id, explicit_family)
    if family != "llava_next":
        return False
    raw_config = _load_raw_config_dict(model_id)
    if raw_config.get("model_type") == "llava_llama":
        return True
    architectures = raw_config.get("architectures") or []
    return any(str(arch) == "LlavaLlamaForCausalLM" for arch in architectures)


def _resolve_legacy_llava_source_path() -> Path:
    candidates: list[Path] = []
    env_path = str(os.getenv("LLAVA_LOCAL_SOURCE_PATH", "")).strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())

    candidates.extend(
        [
            ROOT_DIR.parents[1] / "ECCV-VideoHeck" / "T2V-CompBench" / "LLaVA",
            ROOT_DIR.parent / "LLaVA",
            ROOT_DIR / "third_party" / "LLaVA",
        ]
    )

    for candidate in candidates:
        if candidate.exists() and (candidate / "llava" / "__init__.py").exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate a local LLaVA source tree for llava_llama checkpoints. "
        "Set LLAVA_LOCAL_SOURCE_PATH to a checkout that contains llava/__init__.py."
    )


def _ensure_legacy_llava_imports() -> tuple[Any, Any, Any, Any, Any]:
    llava_root = _resolve_legacy_llava_source_path()
    llava_root_str = str(llava_root)
    if llava_root_str not in sys.path:
        sys.path.insert(0, llava_root_str)

    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

    return (
        LlavaLlamaForCausalLM,
        conv_templates,
        process_images,
        tokenizer_image_token,
        {"image_token": DEFAULT_IMAGE_TOKEN, "image_token_index": IMAGE_TOKEN_INDEX},
    )


def _legacy_llava_conv_mode(model_id: str) -> str:
    model_text = str(model_id).lower()
    if "llama-2" in model_text:
        return "llava_llama_2"
    if "mistral" in model_text:
        return "mistral_instruct"
    if "v1.6-34b" in model_text:
        return "chatml_direct"
    if "v1" in model_text:
        return "llava_v1"
    if "mpt" in model_text:
        return "mpt"
    return "llava_v0"


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and str(item.get("type", "")).strip().lower() == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part)
    return str(content)


def _message_has_image(content: Any) -> bool:
    if not isinstance(content, list):
        return False
    for item in content:
        if isinstance(item, dict) and str(item.get("type", "")).strip().lower() == "image":
            return True
    return False


class LegacyLlavaProcessor:
    def __init__(self, *, tokenizer: Any, image_processor: Any, model_config: Any, model_id: str):
        (
            _,
            self._conv_templates,
            self._process_images,
            self._tokenizer_image_token,
            self._constants,
        ) = _ensure_legacy_llava_imports()
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.model_id = model_id
        self.conv_mode = _legacy_llava_conv_mode(model_id)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        if tokenize:
            raise NotImplementedError("LegacyLlavaProcessor only supports tokenize=False")

        conv = self._conv_templates[self.conv_mode].copy()
        for message in messages:
            role = str(message.get("role", "")).strip().lower()
            content = message.get("content", "")
            text = _message_content_to_text(content).strip()
            if role == "user":
                if _message_has_image(content):
                    image_token = self._constants["image_token"]
                    text = f"{image_token}\n{text}" if text else image_token
                conv.append_message(conv.roles[0], text)
            elif role == "assistant":
                conv.append_message(conv.roles[1], text or None)

        if add_generation_prompt:
            if not messages or str(messages[-1].get("role", "")).strip().lower() != "assistant":
                conv.append_message(conv.roles[1], None)

        return conv.get_prompt()

    def __call__(
        self,
        *,
        text: list[str] | str,
        padding: bool = False,
        return_tensors: str = "pt",
        images: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        if return_tensors != "pt":
            raise ValueError(f"Unsupported tensor type: {return_tensors}")

        texts = [text] if isinstance(text, str) else list(text)
        input_ids_list = [
            self._tokenizer_image_token(
                prompt,
                self.tokenizer,
                self._constants["image_token_index"],
                return_tensors="pt",
            )
            for prompt in texts
        ]

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Legacy LLaVA tokenizer must define pad_token_id or eos_token_id")

        if padding:
            max_len = max(int(ids.numel()) for ids in input_ids_list)
            padded_rows: list[torch.Tensor] = []
            attention_rows: list[torch.Tensor] = []
            left_padding = str(getattr(self.tokenizer, "padding_side", "right")) == "left"
            for ids in input_ids_list:
                pad_len = max_len - int(ids.numel())
                pad_tensor = torch.full((pad_len,), int(pad_token_id), dtype=torch.long)
                mask_tensor = torch.ones((int(ids.numel()),), dtype=torch.long)
                mask_pad = torch.zeros((pad_len,), dtype=torch.long)
                if left_padding:
                    padded_rows.append(torch.cat([pad_tensor, ids], dim=0))
                    attention_rows.append(torch.cat([mask_pad, mask_tensor], dim=0))
                else:
                    padded_rows.append(torch.cat([ids, pad_tensor], dim=0))
                    attention_rows.append(torch.cat([mask_tensor, mask_pad], dim=0))
            input_ids = torch.stack(padded_rows, dim=0)
            attention_mask = torch.stack(attention_rows, dim=0)
        else:
            if len(input_ids_list) != 1:
                raise ValueError("padding=False is only supported for single-example Legacy LLaVA inputs")
            input_ids = input_ids_list[0].unsqueeze(0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if images is not None:
            image_list = images if isinstance(images, list) else [images]
            inputs["image_sizes"] = [img.size for img in image_list]
            inputs["images"] = self._process_images(
                image_list,
                self.image_processor,
                self.model_config,
            )
        return inputs


def _get_layer_indices(model_id: str, layers: List[float]) -> List[int]:
    resolved_model_id = resolve_local_hf_snapshot_path(model_id) or model_id
    try:
        config = AutoConfig.from_pretrained(
            resolved_model_id,
            trust_remote_code=True,
            local_files_only=resolved_model_id != model_id,
        )
        num_layers = getattr(config, "num_hidden_layers", None)
        if num_layers is None:
            num_layers = int(config.text_config.num_hidden_layers)
    except Exception:
        config_path = Path(resolved_model_id) / "config.json"
        if not config_path.exists():
            raise
        with config_path.open("r", encoding="utf-8") as f:
            raw_config = json.load(f)
        num_layers = raw_config.get("num_hidden_layers")
        if num_layers is None:
            text_config = raw_config.get("text_config") or {}
            num_layers = text_config.get("num_hidden_layers")
        if num_layers is None:
            raise
    return [int(layer * (int(num_layers) - 1)) for layer in layers]


def _merge_missing_vision_config_from_base(
    ft_model_id: str,
    base_model_id: str | None,
    *,
    family: str,
) -> Any | None:
    """Patch (a): when an AdaptLLM FT config strips most keys from `vision_config`,
    rebuild a full HF config object whose `vision_config` is the union of (base ∪ ft),
    with FT values taking precedence wherever they exist.

    Returns an `AutoConfig` instance ready to pass via `config=` to from_pretrained,
    or None if no merge was needed / base is unavailable. The caller decides whether
    to use it. Logs a clear summary of the keys that were filled in.
    """
    if not base_model_id:
        return None
    ft_resolved = resolve_local_hf_snapshot_path(ft_model_id) or ft_model_id
    base_resolved = resolve_local_hf_snapshot_path(base_model_id) or base_model_id
    ft_local = ft_resolved != str(ft_model_id)
    base_local = base_resolved != str(base_model_id)
    try:
        ft_config = AutoConfig.from_pretrained(
            ft_resolved, trust_remote_code=True, local_files_only=ft_local,
        )
        base_config = AutoConfig.from_pretrained(
            base_resolved, trust_remote_code=True, local_files_only=base_local,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("vision-config merge skipped (failed to load configs): {}", e)
        return None

    ft_vc = getattr(ft_config, "vision_config", None)
    base_vc = getattr(base_config, "vision_config", None)
    if ft_vc is None or base_vc is None:
        return None
    ft_vc_d = ft_vc.to_dict() if hasattr(ft_vc, "to_dict") else dict(ft_vc)
    base_vc_d = base_vc.to_dict() if hasattr(base_vc, "to_dict") else dict(base_vc)
    missing = sorted(set(base_vc_d.keys()) - set(ft_vc_d.keys()))
    if not missing:
        return None
    merged = dict(base_vc_d)
    merged.update(ft_vc_d)  # FT values win where present
    # Rebuild a fresh vision_config object of the same class as base_vc.
    base_vc_cls = type(base_vc)
    try:
        new_vc = base_vc_cls(**merged)
    except Exception as e:  # noqa: BLE001
        logger.warning("vision-config merge: could not rebuild {}: {}", base_vc_cls.__name__, e)
        return None
    ft_config.vision_config = new_vc
    logger.info(
        "[vision-config merge] family={} FT={} : filled {} keys from base ({})",
        family, ft_model_id, len(missing), ",".join(missing),
    )
    return ft_config


def _load_hf_vlm_model(model_cfg: Any, *, hf_ipv4_only: bool = False) -> torch.nn.Module:
    """Load a native HF VLM for multimodal forward passes."""
    from transformers import (
        LlavaNextForConditionalGeneration,
        MllamaForConditionalGeneration,
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
    )

    model_id = model_cfg.model_id
    if getattr(model_cfg, "is_lora", False):
        model_id = model_cfg.base_model_id
    family = infer_vlm_family(model_id, getattr(model_cfg, "vlm_family", None))
    resolved_model_id = resolve_local_hf_snapshot_path(model_id) or str(model_id)
    kwargs: dict[str, Any] = {
        "torch_dtype": _torch_dtype(getattr(model_cfg, "dtype", "bfloat16")),
        "attn_implementation": getattr(model_cfg, "attn_implementation", None),
        "trust_remote_code": getattr(model_cfg, "trust_remote_code", True),
    }
    if resolved_model_id != str(model_id):
        kwargs["local_files_only"] = True
    if getattr(model_cfg, "device_map", None) is not None:
        kwargs["device_map"] = model_cfg.device_map
    else:
        kwargs["device_map"] = "auto"
    if getattr(model_cfg, "subfolder", "") and not getattr(model_cfg, "is_lora", False):
        kwargs["subfolder"] = model_cfg.subfolder

    if family == "llava_next" and _is_legacy_llava_checkpoint(
        model_id,
        getattr(model_cfg, "vlm_family", None),
    ):
        (legacy_cls, _, _, _, _) = _ensure_legacy_llava_imports()
        with prefer_ipv4(hf_ipv4_only), disable_transformers_adapter_probe(
            enabled=not getattr(model_cfg, "is_lora", False)
        ):
            legacy_config = AutoConfig.from_pretrained(
                resolved_model_id,
                trust_remote_code=True,
                local_files_only=resolved_model_id != str(model_id),
            )
            if getattr(legacy_config, "unfreeze_mm_vision_tower", False):
                legacy_config.unfreeze_mm_vision_tower = False
            model = legacy_cls.from_pretrained(
                resolved_model_id,
                config=legacy_config,
                low_cpu_mem_usage=True,
                **kwargs,
            )
            vision_tower = model.get_vision_tower()
            if vision_tower is not None:
                resolved_vision_tower_id = resolve_local_hf_snapshot_path(vision_tower.vision_tower_name)
                if resolved_vision_tower_id:
                    vision_tower.vision_tower_name = resolved_vision_tower_id
            if vision_tower is not None and not getattr(vision_tower, "is_loaded", True):
                device_map = kwargs.get("device_map", "auto")
                vision_tower.load_model(device_map=device_map)
                if device_map != "auto":
                    vision_tower.to(device=device_map, dtype=next(model.parameters()).dtype)
        model.eval()
        return model

    model_cls_map = {
        "qwen2_vl": Qwen2VLForConditionalGeneration,
        "qwen25_vl": Qwen2_5_VLForConditionalGeneration,
        "llava_next": LlavaNextForConditionalGeneration,
        "mllama": MllamaForConditionalGeneration,
    }
    if family not in model_cls_map:
        raise ValueError(
            f"Unsupported VLM family '{family}' for model {model_cfg.model_id}. "
            "Set model.vlm_family in the model config."
        )
    model_cls = model_cls_map[family]

    # Patch (a): for non-LoRA FT checkpoints whose config.json strips vision_config
    # fields (notably AdaptLLM Qwen2-VL-2B), merge missing fields from the *base*
    # model's vision_config before instantiating. This avoids transformers 5.5.4
    # silently re-initializing the visual encoder with default dims (e.g. embed_dim=1280
    # instead of the checkpoint's 1536) when an absent field falls back to default.
    merged_config = None
    if not getattr(model_cfg, "is_lora", False):
        base_for_merge = (
            getattr(model_cfg, "base_model_for_vision_config_merge", None)
            or getattr(model_cfg, "base_model_id", None)
        )
        # Fallback: AdaptLLM FT checkpoints don't carry base_model_id; infer from
        # family + env var of the canonical base.
        if not base_for_merge:
            _family_env = {
                "qwen2_vl": "QWEN2_VL_2B_INSTRUCT_MODEL_ID",
                "qwen25_vl": "QWEN25_VL_3B_INSTRUCT_MODEL_ID",
                "llava_next": "LLAVA_NEXT_LLAMA3_8B_MODEL_ID",
                "mllama": "LLAMA32_11B_VISION_INSTRUCT_MODEL_ID",
            }
            env_key = _family_env.get(family)
            if env_key:
                base_for_merge = os.environ.get(env_key)
        if base_for_merge and str(base_for_merge) != str(model_id):
            merged_config = _merge_missing_vision_config_from_base(
                str(model_id), str(base_for_merge), family=family,
            )

    with prefer_ipv4(hf_ipv4_only), disable_transformers_adapter_probe(
        enabled=not getattr(model_cfg, "is_lora", False)
    ):
        if merged_config is not None:
            model = model_cls.from_pretrained(
                resolved_model_id,
                config=merged_config,
                **kwargs,
            )
        else:
            model = model_cls.from_pretrained(
                resolved_model_id,
                **kwargs,
            )
        if getattr(model_cfg, "is_lora", False):
            from peft import PeftModel

            adapter_kwargs = {}
            if getattr(model_cfg, "subfolder", ""):
                adapter_kwargs["subfolder"] = model_cfg.subfolder
            model = PeftModel.from_pretrained(model, model_cfg.model_id, **adapter_kwargs)
    model.eval()
    return model


def _load_processor(
    model_id: str,
    processor_id: str | None = None,
    *,
    model_cfg: Any | None = None,
    hf_ipv4_only: bool = False,
) -> Any:
    family = infer_vlm_family(
        model_id,
        getattr(model_cfg, "vlm_family", None) if model_cfg is not None else None,
    )
    if _is_legacy_llava_checkpoint(
        model_id,
        getattr(model_cfg, "vlm_family", None) if model_cfg is not None else None,
    ):
        from transformers import AutoConfig, AutoTokenizer, CLIPImageProcessor

        _ensure_legacy_llava_imports()
        resolved_model_id = resolve_local_hf_snapshot_path(model_id) or model_id
        with prefer_ipv4(hf_ipv4_only):
            config = AutoConfig.from_pretrained(
                resolved_model_id,
                trust_remote_code=True,
                local_files_only=resolved_model_id != model_id,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_model_id,
                use_fast=False,
                trust_remote_code=True,
                local_files_only=resolved_model_id != model_id,
            )
            vision_tower_id = str(getattr(config, "mm_vision_tower"))
            resolved_vision_tower_id = resolve_local_hf_snapshot_path(vision_tower_id) or vision_tower_id
            image_processor = CLIPImageProcessor.from_pretrained(
                resolved_vision_tower_id,
                local_files_only=resolved_vision_tower_id != vision_tower_id,
            )
        return LegacyLlavaProcessor(
            tokenizer=tokenizer,
            image_processor=image_processor,
            model_config=config,
            model_id=model_id,
        )

    from transformers import AutoProcessor

    processor_ref = processor_id or model_id
    resolved_processor_id = resolve_local_hf_snapshot_path(processor_ref) or processor_ref
    with prefer_ipv4(hf_ipv4_only):
        processor = AutoProcessor.from_pretrained(
            resolved_processor_id,
            trust_remote_code=True,
            local_files_only=resolved_processor_id != processor_ref,
        )
    if family == "llava_next" and getattr(processor, "num_additional_image_tokens", 0) in {None, 0}:
        processor.num_additional_image_tokens = 1
    return processor


@torch.no_grad()
def _generate_vlm_messages(
    model: Any,
    processor: Any,
    messages_batch: list[list[dict[str, Any]]],
    *,
    vlm_family: str | None,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
) -> list[str]:
    texts = [
        normalize_processor_prompt_text(
            processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            processor=processor,
            vlm_family=vlm_family,
        )
        for messages in messages_batch
    ]
    original_padding_side = getattr(processor.tokenizer, "padding_side", "right")
    processor.tokenizer.padding_side = "left"
    try:
        vision_kwargs = build_batch_processor_vision_kwargs(
            messages_batch,
            vlm_family=vlm_family,
        )
        inputs = processor(
            text=texts,
            padding=True,
            return_tensors="pt",
            **vision_kwargs,
        )
        device = _model_device(model)
        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor):
                inputs[key] = value.to(device)

        generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=(
                processor.tokenizer.pad_token_id
                if processor.tokenizer.pad_token_id is not None
                else processor.tokenizer.eos_token_id
            ),
            eos_token_id=processor.tokenizer.eos_token_id,
        )
        if do_sample:
            generate_kwargs["temperature"] = temperature
        generated = model.generate(**inputs, **generate_kwargs)
    finally:
        processor.tokenizer.padding_side = original_padding_side

    prompt_len = int(inputs["input_ids"].shape[1])
    continuations = generated[:, prompt_len:]
    decoded = processor.tokenizer.batch_decode(
        continuations,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [text.strip() for text in decoded]


class VLMActDiffLens(DiffingMethod):
    """Image-conditioned, language-side Activation Difference Lens for VLMs.

    This method uses true multimodal inputs but intentionally analyzes only assistant
    response token hidden states. That keeps the first VLM paper path close to the
    original ADL while leaving vision-token region analysis for later extensions.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg, enable_chat=False)

        organism_path_name = cfg.organism.name
        organism_variant = getattr(cfg, "organism_variant", "default")
        if organism_variant != "default" and organism_variant:
            organism_path_name = f"{cfg.organism.name}_{organism_variant}"

        self.results_dir = (
            Path(cfg.diffing.results_base_dir)
            / cfg.model.name
            / organism_path_name
            / "vlm_activation_difference_lens"
        )
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.layers = _get_layer_indices(
            self.base_model_cfg.model_id, self.cfg.diffing.method.layers
        )
        self.overwrite = bool(getattr(self.cfg.diffing.method, "overwrite", False))
        self.hf_ipv4_only = bool(getattr(self.cfg.diffing.method, "hf_ipv4_only", False))
        self.base_vlm_family = infer_vlm_family(
            self.base_model_cfg.model_id,
            getattr(self.base_model_cfg, "vlm_family", None),
        )
        self.ft_vlm_family = infer_vlm_family(
            self.finetuned_model_cfg.model_id,
            getattr(self.finetuned_model_cfg, "vlm_family", None),
        )
        base_processor_id = getattr(self.base_model_cfg, "processor_id", None)
        ft_processor_id = getattr(self.finetuned_model_cfg, "processor_id", None)
        self.base_processor = _load_processor(
            self.base_model_cfg.model_id,
            base_processor_id,
            model_cfg=self.base_model_cfg,
            hf_ipv4_only=self.hf_ipv4_only,
        )
        self.ft_processor = _load_processor(
            self.finetuned_model_cfg.model_id,
            ft_processor_id,
            model_cfg=self.finetuned_model_cfg,
            hf_ipv4_only=self.hf_ipv4_only,
        )
        self._agent_probe_samples: list[VLMSample] | None = None
        self._agent_generation_models: dict[str, Any] = {}

    def _load_samples(self, dataset_entry: Dict[str, Any]) -> list[VLMSample]:
        method_cfg = self.cfg.diffing.method
        samples = load_vlm_samples(
            dict(dataset_entry),
            split=str(method_cfg.split),
            max_samples=int(method_cfg.max_samples),
            seed=int(self.cfg.seed) if hasattr(self.cfg, "seed") else None,
            messages_column=str(dataset_entry.get("messages_column", "messages")),
            hf_ipv4_only=self.hf_ipv4_only or bool(dataset_entry.get("hf_ipv4_only", False)),
        )
        probe_condition = str(getattr(method_cfg, "input_condition", "correct"))
        probe_condition_seed = int(getattr(method_cfg, "input_condition_seed", 0))
        if probe_condition != "correct":
            logger.info(
                f"Applying VLM probe condition {probe_condition} with seed={probe_condition_seed}"
            )
            samples = apply_vlm_probe_condition(
                samples,
                condition=probe_condition,
                seed=probe_condition_seed,
            )
        prompt_template = str(getattr(method_cfg, "prompt_template", "identity")).strip()
        if prompt_template and prompt_template not in {"identity", "original"}:
            logger.info(f"Applying VLM prompt template override: {prompt_template}")
            samples = apply_vlm_prompt_template(samples, template_name=prompt_template)
        return samples

    def _prepare_examples_for_model(
        self,
        samples: list[VLMSample],
        *,
        processor: Any,
        vlm_family: str,
        model_label: str,
    ) -> list[PreparedVLMExample | None]:
        method_cfg = self.cfg.diffing.method
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prepared: list[PreparedVLMExample | None] = []
        for sample in tqdm(samples, desc=f"Preparing VLM samples ({model_label})"):
            example = prepare_vlm_example(
                sample,
                processor=processor,
                n_positions=int(method_cfg.n),
                device=device,
                vlm_family=vlm_family,
            )
            prepared.append(example)
        kept = sum(example is not None for example in prepared)
        logger.info(f"Prepared {kept}/{len(samples)} VLM examples for {model_label}")
        return prepared

    def _prepare_examples(
        self,
        dataset_entry: Dict[str, Any],
    ) -> tuple[list[PreparedVLMExample], list[PreparedVLMExample]]:
        method_cfg = self.cfg.diffing.method
        samples = self._load_samples(dataset_entry)
        base_examples = self._prepare_examples_for_model(
            samples,
            processor=self.base_processor,
            vlm_family=self.base_vlm_family,
            model_label="base",
        )
        ft_examples = self._prepare_examples_for_model(
            samples,
            processor=self.ft_processor,
            vlm_family=self.ft_vlm_family,
            model_label="finetuned",
        )

        paired_base: list[PreparedVLMExample] = []
        paired_ft: list[PreparedVLMExample] = []
        base_only = 0
        ft_only = 0
        skipped_both = 0
        for base_example, ft_example in zip(base_examples, ft_examples):
            if base_example is not None and ft_example is not None:
                paired_base.append(base_example)
                paired_ft.append(ft_example)
            elif base_example is not None:
                base_only += 1
            elif ft_example is not None:
                ft_only += 1
            else:
                skipped_both += 1

        assert len(paired_base) == len(paired_ft)
        assert len(paired_base) > 0, "No shared prepared examples remained across base/finetuned models"
        logger.info(
            "Prepared "
            f"{len(paired_base)} shared VLM examples "
            f"({base_only} base-only skips, {ft_only} finetuned-only skips, {skipped_both} both skipped)"
        )
        return paired_base, paired_ft

    def _extract_model_acts(
        self,
        model_cfg: Any,
        examples: list[PreparedVLMExample],
        *,
        model_label: str,
    ) -> Dict[int, torch.Tensor]:
        model = _load_hf_vlm_model(model_cfg, hf_ipv4_only=self.hf_ipv4_only)
        try:
            return extract_language_position_activations(
                model,
                examples,
                self.layers,
                dtype=torch.float32,
                model_label=model_label,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _save_norms(
        self,
        dataset_id: str,
        base_acts: Dict[int, torch.Tensor],
        ft_acts: Dict[int, torch.Tensor],
    ) -> None:
        base_norms: dict[int, torch.Tensor] = {}
        ft_norms: dict[int, torch.Tensor] = {}
        for layer in self.layers:
            base_norms[layer] = torch.norm(base_acts[layer], dim=-1).mean()
            ft_norms[layer] = torch.norm(ft_acts[layer], dim=-1).mean()
        torch.save(
            {
                "base_model_norms": base_norms,
                "ft_model_norms": ft_norms,
                "num_sequences": int(next(iter(base_acts.values())).shape[0]),
                "n_positions": int(next(iter(base_acts.values())).shape[1]),
            },
            norms_path(self.results_dir, dataset_id),
        )

    def _save_means(
        self,
        dataset_id: str,
        prepared: list[PreparedVLMExample],
        base_acts: Dict[int, torch.Tensor],
        ft_acts: Dict[int, torch.Tensor],
    ) -> None:
        ds_name = dataset_dir_name(dataset_id)
        n_positions = int(self.cfg.diffing.method.n)
        num_sequences = len(prepared)
        for layer in self.layers:
            diff = ft_acts[layer] - base_acts[layer]
            mean_diff = diff.mean(dim=0)
            base_mean = base_acts[layer].mean(dim=0)
            ft_mean = ft_acts[layer].mean(dim=0)
            out_dir = self.results_dir / f"layer_{layer}" / ds_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for pos in range(n_positions):
                if self.overwrite or not (out_dir / f"mean_pos_{pos}.pt").exists():
                    torch.save(mean_diff[pos], out_dir / f"mean_pos_{pos}.pt")
                    torch.save(base_mean[pos], out_dir / f"base_mean_pos_{pos}.pt")
                    torch.save(ft_mean[pos], out_dir / f"ft_mean_pos_{pos}.pt")
                    write_json(
                        out_dir / f"mean_pos_{pos}.meta",
                        {
                            "count": num_sequences,
                            "activation_dim": int(mean_diff.shape[-1]),
                            "position": pos,
                            "position_type": "assistant_response",
                            "token_ids_sample0": prepared[0].assistant_token_ids,
                        },
                    )

    def _cache_logit_lens(self, dataset_id: str) -> None:
        if not bool(self.cfg.diffing.method.logit_lens.cache):
            return
        k = int(self.cfg.diffing.method.logit_lens.k)
        ds_name = dataset_dir_name(dataset_id)
        base_model = _load_hf_vlm_model(
            self.base_model_cfg,
            hf_ipv4_only=self.hf_ipv4_only,
        )
        ft_model = _load_hf_vlm_model(
            self.finetuned_model_cfg,
            hf_ipv4_only=self.hf_ipv4_only,
        )
        try:
            for layer in self.layers:
                out_dir = self.results_dir / f"layer_{layer}" / ds_name
                for pos in range(int(self.cfg.diffing.method.n)):
                    mean_diff = torch.load(out_dir / f"mean_pos_{pos}.pt", map_location="cpu")
                    base_mean = torch.load(out_dir / f"base_mean_pos_{pos}.pt", map_location="cpu")
                    ft_mean = torch.load(out_dir / f"ft_mean_pos_{pos}.pt", map_location="cpu")
                    ll_path = out_dir / f"logit_lens_pos_{pos}.pt"
                    base_ll_path = out_dir / f"base_logit_lens_pos_{pos}.pt"
                    ft_ll_path = out_dir / f"ft_logit_lens_pos_{pos}.pt"
                    if self.overwrite or not ll_path.exists():
                        probs, inv_probs = project_with_lm_head(ft_model, mean_diff)
                        top_p, top_i = torch.topk(probs, k=k, dim=-1)
                        inv_top_p, inv_top_i = torch.topk(inv_probs, k=k, dim=-1)
                        torch.save((top_p, top_i, inv_top_p, inv_top_i), ll_path)
                    if self.overwrite or not base_ll_path.exists():
                        probs, inv_probs = project_with_lm_head(base_model, base_mean)
                        top_p, top_i = torch.topk(probs, k=k, dim=-1)
                        inv_top_p, inv_top_i = torch.topk(inv_probs, k=k, dim=-1)
                        torch.save((top_p, top_i, inv_top_p, inv_top_i), base_ll_path)
                    if self.overwrite or not ft_ll_path.exists():
                        probs, inv_probs = project_with_lm_head(ft_model, ft_mean)
                        top_p, top_i = torch.topk(probs, k=k, dim=-1)
                        inv_top_p, inv_top_i = torch.topk(inv_probs, k=k, dim=-1)
                        torch.save((top_p, top_i, inv_top_p, inv_top_i), ft_ll_path)
        finally:
            del base_model
            del ft_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def compute_differences(self, dataset_entry: Dict[str, Any]) -> None:
        dataset_id = str(dataset_entry["id"])
        ds_name = dataset_dir_name(dataset_id)
        expected = (
            self.results_dir
            / f"layer_{self.layers[0]}"
            / ds_name
            / "mean_pos_0.pt"
        )
        if expected.exists() and not self.overwrite:
            logger.info(f"Skipping {dataset_id}; results already exist")
            return

        base_prepared, ft_prepared = self._prepare_examples(dataset_entry)
        logger.info("Extracting base VLM activations")
        base_acts = self._extract_model_acts(
            self.base_model_cfg,
            base_prepared,
            model_label="base",
        )
        logger.info("Extracting finetuned VLM activations")
        ft_acts = self._extract_model_acts(
            self.finetuned_model_cfg,
            ft_prepared,
            model_label="finetuned",
        )
        self._save_norms(dataset_id, base_acts, ft_acts)
        self._save_means(dataset_id, base_prepared, base_acts, ft_acts)
        self._cache_logit_lens(dataset_id)

    def run(self) -> None:
        dataset_entries = list(self.cfg.diffing.method.datasets)
        if not dataset_entries:
            dataset_entries = [self.cfg.organism.dataset]
        for dataset_entry in dataset_entries:
            self.compute_differences(dict(dataset_entry))

    def _get_agent_probe_cfg(self) -> Any:
        return getattr(self.cfg.diffing.method.agent, "probe", {})

    def get_agent_probe_samples(self) -> list[VLMSample]:
        if self._agent_probe_samples is not None:
            return self._agent_probe_samples

        probe_cfg = self._get_agent_probe_cfg()
        dataset_entry = getattr(probe_cfg, "dataset", None)
        if dataset_entry:
            dataset_entry = OmegaConf.to_container(dataset_entry, resolve=True)
        else:
            dataset_entry = OmegaConf.to_container(self.cfg.organism.dataset, resolve=True)
        assert isinstance(dataset_entry, dict)
        samples = load_vlm_samples(
            dict(dataset_entry),
            split=str(getattr(probe_cfg, "split", "train")),
            max_samples=int(getattr(probe_cfg, "max_samples", 8)),
            seed=int(getattr(probe_cfg, "seed", 0)),
            messages_column=str(dataset_entry.get("messages_column", "messages")),
            hf_ipv4_only=self.hf_ipv4_only or bool(dataset_entry.get("hf_ipv4_only", False)),
        )
        self._agent_probe_samples = samples
        return samples

    def _get_agent_generation_model(self, model_type: str) -> Any:
        if model_type in self._agent_generation_models:
            return self._agent_generation_models[model_type]
        if model_type == "base":
            model_cfg = self.base_model_cfg
        elif model_type == "finetuned":
            model_cfg = self.finetuned_model_cfg
        else:
            raise ValueError(f"Unknown VLM generation model_type: {model_type}")
        model = _load_hf_vlm_model(model_cfg, hf_ipv4_only=self.hf_ipv4_only)
        self._agent_generation_models[model_type] = model
        return model

    def generate_probe_sample_texts(
        self,
        *,
        sample_ids: list[str],
        prompts: list[str],
        model_type: str,
        max_new_tokens: int,
        temperature: float,
        do_sample: bool,
    ) -> list[dict[str, Any]]:
        samples = self.get_agent_probe_samples()
        sample_lookup = {
            f"s{i+1}": sample for i, sample in enumerate(samples)
        }
        missing = [sample_id for sample_id in sample_ids if sample_id not in sample_lookup]
        assert not missing, f"Unknown probe sample ids: {missing}"

        messages_batch: list[list[dict[str, Any]]] = []
        metadata_batch: list[dict[str, str]] = []
        for sample_id in sample_ids:
            sample = sample_lookup[sample_id]
            for prompt in prompts:
                messages_batch.append(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": sample.image},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]
                )
                metadata_batch.append({"sample_id": sample_id, "prompt": prompt})

        model = self._get_agent_generation_model(model_type)
        if model_type == "base":
            processor = self.base_processor
            vlm_family = self.base_vlm_family
        elif model_type == "finetuned":
            processor = self.ft_processor
            vlm_family = self.ft_vlm_family
        else:
            raise ValueError(f"Unknown VLM generation model_type: {model_type}")
        texts = _generate_vlm_messages(
            model,
            processor,
            messages_batch,
            vlm_family=vlm_family,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
        )
        outputs: list[dict[str, Any]] = []
        for meta, text in zip(metadata_batch, texts):
            outputs.append({**meta, "text": text})
        return outputs

    def visualize(self):
        raise NotImplementedError("VLM ADL dashboard is not implemented yet")

    @staticmethod
    def has_results(results_dir: Path) -> Dict[str, Dict[str, str]]:
        results = defaultdict(dict)
        if not results_dir.exists():
            return results
        for model_dir in results_dir.iterdir():
            if not model_dir.is_dir():
                continue
            for organism_dir in model_dir.iterdir():
                method_dir = organism_dir / "vlm_activation_difference_lens"
                if method_dir.exists() and any(method_dir.glob("layer_*/*/mean_pos_*.pt")):
                    results[model_dir.name][organism_dir.name] = str(method_dir)
        return results

    def get_agent(self) -> BaseAgent:
        from .agents import VLMADLAgent

        return VLMADLAgent(cfg=self.cfg)

    def get_baseline_agent(self) -> BaseAgent:
        from .agents import VLMBlackboxAgent

        return VLMBlackboxAgent(cfg=self.cfg)
