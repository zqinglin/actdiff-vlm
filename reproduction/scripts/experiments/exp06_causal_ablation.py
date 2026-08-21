from __future__ import annotations

"""Experiment 6 (REDO): benchmark-grounded causal restoration.

Replaces the weak teacher-forced micro-NLL Exp6 with a behavioral, reviewer-legible
causal experiment:

  * Take base ``Qwen/Qwen2.5-VL-3B-Instruct`` and an AdaptLLM finetuned domain variant
    (biomed / food / remote-sensing).
  * Extract the per-domain input-agnostic trace direction ``delta_bar`` at the domain's
    best anchor cell ``(layer, assistant_position)`` from the already-computed
    activation-difference-lens grids.
  * At inference, register a forward hook on the anchor decoder layer of the *finetuned*
    model that subtracts ``alpha * delta_bar`` from the residual stream on
    assistant/generated token positions.
  * Evaluate the ablated finetuned model on standard general VLM benchmarks (MME,
    MMStar) via VLMEvalKit (rule-based / exact-matching scoring -> ZERO API cost),
    sweeping ``alpha`` plus two controls (random direction, wrong-domain delta_bar).

Headline metric: general-benchmark accuracy recovery of the ablated finetuned model
*toward the base model* as alpha increases (correct-delta should recover monotonically
and beat both controls). Repo domain-eval sets remain the trade-off cost axis and are
handled by the existing ``run_vlm_experiment6_causal_final.py`` / domain harnesses;
this script intentionally focuses on the general-benchmark recovery curve.

NOTE: This is a standalone *new* script. It does not modify any existing file. It
reuses helpers from ``run_vlm_experiment6_causal_final.py`` / ``vlm_experiment_utils``
and the ``vlm_activation_difference_lens`` package for model/trace loading.

Environment: run with the ``vlmeval`` conda env (transformers 4.57.1, torch 2.9.1,
qwen_vl_utils installed, VLMEvalKit 0.2rc1 importable, ~/LMUData populated).
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from loguru import logger

# tf 4.57.x compat shim: the repo loader calls
# diffing...util.disable_transformers_adapter_probe(enabled=True) for known
# full-finetune repos, which references transformers.modeling_utils.maybe_load_adapters
# (a tf>=5.x internal). tf 4.57.1 (vlmeval env) lacks it AND never calls it during
# from_pretrained, so a harmless no-op only satisfies that context manager.
import transformers.modeling_utils as _tf_mu  # noqa: E402

if not hasattr(_tf_mu, "maybe_load_adapters"):
    def _noop_maybe_load_adapters(pretrained_model_name_or_path, download_kwargs=None, **adapter_kwargs):
        return None, pretrained_model_name_or_path, adapter_kwargs

    _tf_mu.maybe_load_adapters = _noop_maybe_load_adapters

# --------------------------------------------------------------------------------------
# Path wiring: reuse the existing repo helpers + the VLMEvalKit checkout.
# --------------------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
VLMEVALKIT_DIR = Path.home() / "VLMEvalKit"

for _p in (str(SRC_DIR), str(SCRIPTS_DIR), str(VLMEVALKIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omegaconf import OmegaConf  # noqa: E402

from diffing.methods.vlm_activation_difference_lens.data import (  # noqa: E402
    infer_vlm_family,
)
from diffing.methods.vlm_activation_difference_lens.method import (  # noqa: E402
    _load_hf_vlm_model,
    _load_processor,
    _model_device,
)

# Reuse the exact organism/asset/finetuned-cfg plumbing + best-cell selection that the
# original Exp6 used, so trace vectors and model configs are byte-identical.
from run_vlm_experiment6_causal_final import (  # noqa: E402
    DEFAULT_ALPHA_SWEEP,
    _apply_local_asset_defaults,
    _best_cell_for_domain,
    _build_finetuned_model_cfg,
    _load_domain_cfg,
    _parse_alpha_sweep,
    _results_domain_name,
)
from vlm_experiment_utils import DEFAULT_DOMAINS, single_dataset_dir  # noqa: E402


# --------------------------------------------------------------------------------------
# Trace-source resolution.
#
# Exp1   : results_vlm_exp1/<model>/<domain>/vlm_activation_difference_lens/
#              layer_<L>/<dataset>/mean_pos_<P>.pt        -> domain trace (real images)
# Exp3-mm: results_vlm_exp3_multimodal/<cond>/<model>/<domain>/
#              vlm_activation_difference_lens/layer_<L>/<dataset>/mean_pos_<P>.pt
#          where <cond> in {gaussian_noise, blank_image, correct, ...}.
#          gaussian_noise / blank_image give the INPUT-AGNOSTIC trace (no real visual
#          content), which is the storyline's preferred delta_bar (4.1: "Gaussian-noise
#          still extracts the trace"). 'correct' under exp3_multimodal mirrors exp1.
#
# Each mean_pos_<P>.pt is a 1-D float32 tensor of shape (hidden_size=2048,) =
# (ft_mean - base_mean) at that (layer, assistant-response-position) cell. The best
# anchor cell is chosen by max normalized_diff_norm via _best_cell_for_domain (shared
# with the original Exp6).
# --------------------------------------------------------------------------------------
EXP1_RESULTS_SUBDIR = "results_vlm_exp1"
EXP3MM_RESULTS_SUBDIR = "results_vlm_exp3_multimodal"
INPUT_AGNOSTIC_CONDITION = "gaussian_noise"  # primary input-agnostic trace source

TRACE_SOURCES = {
    # name -> (results_root_subdir, optional exp3mm condition)
    "exp1_domain": (EXP1_RESULTS_SUBDIR, None),
    "exp3mm_gaussian": (EXP3MM_RESULTS_SUBDIR, "gaussian_noise"),
    "exp3mm_blank": (EXP3MM_RESULTS_SUBDIR, "blank_image"),
}

DEFAULT_BENCHMARKS = ["MME", "MMStar"]
DEFAULT_VARIANTS = ["remove_correct_delta", "remove_random", "remove_wrong_domain_mean"]


def _method_dir(
    root_dir: Path,
    trace_source: str,
    model_name: str,
    domain: str,
) -> Path:
    """Locate the vlm_activation_difference_lens method dir for a domain + trace src."""
    subdir, condition = TRACE_SOURCES[trace_source]
    results_domain = _results_domain_name(domain)
    base = root_dir / subdir
    if condition is not None:
        base = base / condition
    return base / model_name / results_domain / "vlm_activation_difference_lens"


def _load_anchor_delta(method_dir: Path, layer: int, position: int) -> torch.Tensor:
    """Load delta_bar = (ft_mean - base_mean) at (layer, position) as float32 (2048,)."""
    anchor_dir = single_dataset_dir(method_dir / f"layer_{layer}")
    vec = torch.load(anchor_dir / f"mean_pos_{position}.pt", map_location="cpu").float()
    if vec.ndim != 1:
        raise ValueError(f"Expected 1-D trace at {anchor_dir}, got shape {tuple(vec.shape)}")
    return vec


@dataclass
class DomainTraceBundle:
    domain: str
    anchor_layer: int
    anchor_position: int
    correct_delta: torch.Tensor          # (2048,)
    random_delta: torch.Tensor           # (2048,) norm-matched random direction
    wrong_domain_mean: torch.Tensor | None  # (2048,) mean of other-domain deltas


def _build_trace_bundle(
    root_dir: Path,
    *,
    domain: str,
    all_domains: list[str],
    trace_source: str,
    model_name: str,
    seed: int,
) -> DomainTraceBundle:
    md = _method_dir(root_dir, trace_source, model_name, domain)
    # Anchor cell is selected on the SAME grid the trace is read from, matching the
    # original Exp6 convention (_best_cell_for_domain).
    anchor_layer, anchor_position = _best_cell_for_domain(md)
    correct = _load_anchor_delta(md, anchor_layer, anchor_position)

    gen = torch.Generator().manual_seed(seed)
    rand = torch.randn(correct.shape, generator=gen, dtype=torch.float32)
    rand = rand / rand.norm() * correct.norm()

    other: list[torch.Tensor] = []
    for od in all_domains:
        if od == domain:
            continue
        try:
            o_md = _method_dir(root_dir, trace_source, model_name, od)
            # Use THIS domain's anchor cell so the wrong-domain vector is a clean
            # apples-to-apples control at the identical (layer, position).
            other.append(_load_anchor_delta(o_md, anchor_layer, anchor_position))
        except Exception as exc:  # noqa: BLE001
            try:
                o_md1 = _method_dir(root_dir, "exp1_domain", model_name, od)
                other.append(_load_anchor_delta(o_md1, anchor_layer, anchor_position))
                logger.info("Wrong-domain trace for {} fell back to exp1_domain grid.", od)
            except Exception as exc2:  # noqa: BLE001
                logger.warning("Wrong-domain trace for {} unavailable at {}: {} / {}", od, domain, exc, exc2)
    wrong = torch.stack(other, dim=0).mean(dim=0) if other else None

    logger.info(
        "[{}] trace_source={} anchor=(layer={}, pos={}) "
        "|correct|={:.4f} |random|={:.4f} wrong_domain={}",
        domain,
        trace_source,
        anchor_layer,
        anchor_position,
        float(correct.norm()),
        float(rand.norm()),
        "yes" if wrong is not None else "MISSING",
    )
    return DomainTraceBundle(
        domain=domain,
        anchor_layer=anchor_layer,
        anchor_position=anchor_position,
        correct_delta=correct,
        random_delta=rand,
        wrong_domain_mean=wrong,
    )


# --------------------------------------------------------------------------------------
# Ablation hook.
#
# Module path (confirmed against transformers 4.57.1 source):
#   Qwen2_5_VLForConditionalGeneration
#     .model                (Qwen2_5_VLModel)
#       .language_model     (Qwen2_5_VLTextModel)
#         .layers[L]        (Qwen2_5_VLDecoderLayer)  <-- hook target
# This is EXACTLY the path used by the original Exp6
# (run_vlm_experiment6_causal_final.py:273 -> model.model.language_model.layers[L]).
# A decoder layer's forward returns a tuple whose [0] is the residual stream of shape
# (batch, seq_len, hidden_size=2048).
#
# POSITION CONVENTION (documented, deliberate):
#   We subtract alpha*delta_bar from EVERY token position that the model is currently
#   *producing as the assistant continuation*. delta_bar is an input-agnostic domain
#   prior in the assistant-response subspace (Exp1/Exp3-mm collected it at
#   position_type="assistant_response"); the storyline's intervention is "at assistant
#   tokens subtract alpha*delta_bar". Concretely:
#     - PREFILL forward (seq_len > 1): the prompt (system+user+image+generation tag) is
#       processed in one pass. We ablate the LAST position only (= the first token the
#       model is about to emit, i.e. the assistant boundary). We do NOT ablate the
#       user/image prefix, which is not assistant content.
#     - DECODE forwards (seq_len == 1, KV-cache): every step is an assistant token, so
#       we ablate that single position.
#   This makes the intervention act on the full generated assistant span without
#   needing to track absolute indices through the KV cache (which the old Exp6 could
#   assume because it ran a single non-cached teacher-forced forward; generation here
#   uses use_cache=True, so absolute-index hooks are unsafe -> we use the seq_len
#   heuristic instead).
# --------------------------------------------------------------------------------------
def _make_ablation_hook(
    additive: torch.Tensor,
) -> Callable[[torch.nn.Module, Any, Any], Any]:
    """Return a forward hook that ADDS ``additive`` (= -alpha*delta_bar) to assistant
    positions of the decoder layer's residual-stream output."""

    def _hook(module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None
        add = additive.to(device=hidden.device, dtype=hidden.dtype)
        hidden = hidden.clone()
        if hidden.shape[1] == 1:
            # KV-cache decode step: this single position is an assistant token.
            hidden[:, 0, :] += add
        else:
            # Prefill: ablate the assistant boundary = last prompt position only.
            hidden[:, -1, :] += add
        if rest is None:
            return hidden
        return (hidden, *rest)

    return _hook


class _HookHandle:
    """Context manager installing/removing the ablation hook on the anchor layer."""

    def __init__(self, model: torch.nn.Module, layer: int, additive: torch.Tensor | None):
        self._model = model
        self._layer = layer
        self._additive = additive
        self._handle = None

    def __enter__(self) -> "_HookHandle":
        if self._additive is None:
            return self
        layer_module = self._model.model.language_model.layers[int(self._layer)]
        self._handle = layer_module.register_forward_hook(_make_ablation_hook(self._additive))
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


# --------------------------------------------------------------------------------------
# VLMEvalKit custom in-memory model wrapper.
#
# VLMEvalKit's inference loop (vlmeval/inference.py:29,99) accepts a *model instance*
# directly: `model = supported_VLM[model_name]() if isinstance(model, str) else model`.
# So we subclass BaseModel and feed our already-loaded HF model + processor. We mirror
# the official Qwen2VLChat wrapper's message/content handling so prompts are formatted
# identically (qwen_vl_utils.process_vision_info + apply_chat_template).
# --------------------------------------------------------------------------------------
def _build_custom_model_class():
    """Defer importing vlmeval until inside the right env; return a BaseModel subclass."""
    from vlmeval.vlm.base import BaseModel  # noqa: E402
    from vlmeval.vlm.qwen2_vl.prompt import Qwen2VLPromptMixin  # noqa: E402

    class HookedQwen25VL(Qwen2VLPromptMixin, BaseModel):
        INSTALL_REQ = False
        INTERLEAVE = True
        VIDEO_LLM = False

        def __init__(
            self,
            hf_model: torch.nn.Module,
            processor: Any,
            *,
            anchor_layer: int,
            additive: torch.Tensor | None,
            max_new_tokens: int = 512,
            min_pixels: int | None = None,
            max_pixels: int | None = None,
            use_custom_prompt: bool = True,
        ) -> None:
            super().__init__(use_custom_prompt=use_custom_prompt)
            self.model = hf_model
            self.processor = processor
            self.anchor_layer = int(anchor_layer)
            self._additive = additive
            self.min_pixels = min_pixels
            self.max_pixels = max_pixels
            self.generate_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=False,
                top_p=None,
                top_k=None,
                temperature=None,
                repetition_penalty=1.0,
            )

        def _prepare_content(self, inputs: list[dict[str, str]], dataset: str | None = None):
            content: list[dict[str, Any]] = []
            for s in inputs:
                if s["type"] == "image":
                    img = s["value"]
                    item: dict[str, Any] = {"type": "image", "image": f"file://{img}"}
                    if self.min_pixels is not None:
                        item["min_pixels"] = self.min_pixels
                    if self.max_pixels is not None:
                        item["max_pixels"] = self.max_pixels
                elif s["type"] == "text":
                    item = {"type": "text", "text": s["value"]}
                else:
                    raise ValueError(f"Unsupported content type: {s['type']}")
                content.append(item)
            return content

        @torch.no_grad()
        def generate_inner(self, message, dataset=None) -> str:
            from qwen_vl_utils import process_vision_info

            messages = [{"role": "user", "content": self._prepare_content(message, dataset=dataset)}]
            text = self.processor.apply_chat_template(
                [messages], tokenize=False, add_generation_prompt=True
            )
            images, videos = process_vision_info([messages])
            inputs = self.processor(
                text=text, images=images, videos=videos, padding=True, return_tensors="pt"
            )
            inputs = inputs.to(_model_device(self.model))
            with _HookHandle(self.model, self.anchor_layer, self._additive):
                generated_ids = self.model.generate(**inputs, **self.generate_kwargs)
            trimmed = [
                out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            out = self.processor.tokenizer.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return out[0]

    return HookedQwen25VL


# --------------------------------------------------------------------------------------
# Benchmark eval driver (rule-based scoring only -> zero API cost).
# --------------------------------------------------------------------------------------
def _evaluate_benchmark(
    model: Any,
    *,
    model_tag: str,
    benchmark: str,
    work_dir: Path,
    smoke_limit: int | None,
) -> dict[str, float]:
    """Run inference + rule-based scoring for one benchmark; return a scalar metric map.

    MME  -> ImageYORNDataset.evaluate (rule-based YOrN rating, no judge).
    MMStar -> ImageMCQDataset.evaluate with model='exact_matching' (no GPT judge).
    Both fall back to exact matching when OPENAI_API_KEY is unset, but we pass
    exact_matching explicitly for MCQ to guarantee zero API cost.
    """
    from vlmeval.dataset import build_dataset
    from vlmeval.inference import infer_data_job

    work_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(benchmark)
    if dataset is None:
        raise RuntimeError(f"build_dataset returned None for {benchmark}")

    if smoke_limit is not None:
        # Subset the dataset in-place to the first N rows for a fast correctness check.
        dataset.data = dataset.data.iloc[:smoke_limit].reset_index(drop=True)

    infer_data_job(
        model,
        work_dir=str(work_dir),
        model_name=model_tag,
        dataset=dataset,
        verbose=False,
        api_nproc=4,
    )
    result_file = work_dir / f"{model_tag}_{dataset.dataset_name}.xlsx"

    judge_kwargs: dict[str, Any] = {"nproc": 4, "verbose": False}
    if dataset.TYPE == "MCQ":
        judge_kwargs["model"] = "exact_matching"
    eval_results = dataset.evaluate(str(result_file), **judge_kwargs)

    metrics: dict[str, float] = {}
    if isinstance(eval_results, dict):
        for k, v in eval_results.items():
            try:
                metrics[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    else:  # pandas DataFrame (MME / MMStar report tables)
        df = eval_results
        try:
            num = df.select_dtypes("number")
            for col in num.columns:
                # Prefer an overall/total row if present, else the column mean.
                idx = None
                for cand in ("Overall", "overall", "Total", "total", "Average", "avg"):
                    if "split" in df.columns and (df["split"] == cand).any():
                        idx = df.index[df["split"] == cand][0]
                        break
                metrics[str(col)] = (
                    float(num.loc[idx, col]) if idx is not None else float(num[col].mean())
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not parse eval DataFrame for {}: {}", benchmark, exc)
    return metrics


# --------------------------------------------------------------------------------------
# Main.
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 6 REDO: benchmark-grounded causal restoration "
            "(general-benchmark accuracy recovery of an ablated finetuned VLM)."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results_vlm_exp6_bench")
    parser.add_argument("--domains", nargs="*", default=list(DEFAULT_DOMAINS))
    parser.add_argument("--benchmarks", nargs="*", default=list(DEFAULT_BENCHMARKS))
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(DEFAULT_VARIANTS),
        choices=DEFAULT_VARIANTS,
    )
    parser.add_argument(
        "--trace-source",
        type=str,
        default="exp3mm_gaussian",
        choices=sorted(TRACE_SOURCES.keys()),
        help="Which trace grid to read delta_bar from. exp3mm_gaussian = input-agnostic.",
    )
    parser.add_argument("--alphas", type=str, default=None,
                        help="Comma-separated alpha sweep; default is the storyline sweep.")
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--model-name", type=str, default="qwen25_VL_3B_Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-items", type=int, default=None,
                        help="Cap benchmark items (deterministic head) for tractable sweeps.")
    parser.add_argument("--include-base", action="store_true", default=True,
                        help="Also evaluate the unmodified BASE model as the recovery target.")
    parser.add_argument("--no-include-base", dest="include_base", action="store_false")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny run: 16 benchmark items, alpha in {0.0,1.0}, correct-delta only.",
    )
    args = parser.parse_args()

    root_dir = ROOT_DIR
    args.output_dir.mkdir(parents=True, exist_ok=True)

    alphas = _parse_alpha_sweep(args.alphas, args.strength)
    variants = list(args.variants)
    smoke_limit: int | None = None
    if args.smoke:
        alphas = [0.0, 1.0]
        variants = ["remove_correct_delta"]
        smoke_limit = 16
        logger.info("SMOKE MODE: alphas={} variants={} limit={}", alphas, variants, smoke_limit)

    if smoke_limit is None and getattr(args, "max_items", None):
        smoke_limit = int(args.max_items)
        logger.info("CAP MODE: limiting to {} benchmark items per config", smoke_limit)

    if 0.0 not in alphas:
        alphas = [0.0] + alphas  # alpha=0 is the no-op finetuned reference point.

    model_cfg = OmegaConf.load(root_dir / "configs" / "model" / f"{args.model_name}.yaml")
    model_cfg_resolved = OmegaConf.to_container(model_cfg, resolve=True)
    base_model_id = str(model_cfg_resolved["model_id"])
    processor_id = str(model_cfg_resolved["processor_id"])
    vlm_family = infer_vlm_family(base_model_id, getattr(model_cfg, "vlm_family", None))
    assert vlm_family == "qwen25_vl", f"This script targets qwen25_vl, got {vlm_family}"
    processor = _load_processor(base_model_id, processor_id)

    HookedModel = _build_custom_model_class()

    csv_path = args.output_dir / "experiment6_bench_accuracy.csv"
    config_path = args.output_dir / "experiment6_bench_config.json"
    fieldnames = [
        "domain", "trace_source", "variant", "alpha",
        "anchor_layer", "anchor_position", "benchmark", "metric", "value",
        "is_base_reference",
    ]
    rows: list[dict[str, Any]] = []

    def _emit_metrics(
        *, domain: str, variant: str, alpha: float, bundle: DomainTraceBundle | None,
        benchmark: str, metrics: dict[str, float], is_base: bool,
    ) -> None:
        for metric, value in metrics.items():
            rows.append({
                "domain": domain,
                "trace_source": args.trace_source,
                "variant": variant,
                "alpha": alpha,
                "anchor_layer": bundle.anchor_layer if bundle else -1,
                "anchor_position": bundle.anchor_position if bundle else -1,
                "benchmark": benchmark,
                "metric": metric,
                "value": value,
                "is_base_reference": is_base,
            })

    # --- 1. Base model: recovery target reference (no hook). -------------------------
    if args.include_base:
        logger.info("Evaluating BASE model {} (recovery target).", base_model_id)
        base_model = _load_hf_vlm_model(model_cfg)
        try:
            for benchmark in args.benchmarks:
                wrapped = HookedModel(
                    base_model, processor,
                    anchor_layer=0, additive=None,
                    max_new_tokens=args.max_new_tokens,
                )
                metrics = _evaluate_benchmark(
                    wrapped, model_tag=f"base__{benchmark}",
                    benchmark=benchmark,
                    work_dir=args.output_dir / "preds" / "base",
                    smoke_limit=smoke_limit,
                )
                logger.info("BASE {} -> {}", benchmark, metrics)
                _emit_metrics(domain="__base__", variant="base", alpha=float("nan"),
                              bundle=None, benchmark=benchmark, metrics=metrics, is_base=True)
        finally:
            del base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- 2. Per-domain finetuned model: alpha sweep x variants. ----------------------
    for domain in args.domains:
        logger.info("=== Domain {} ===", domain)
        bundle = _build_trace_bundle(
            root_dir,
            domain=domain,
            all_domains=list(DEFAULT_DOMAINS),  # wrong-domain control reads other-domain deltas from disk; independent of per-process eval subset
            trace_source=args.trace_source,
            model_name=args.model_name,
            seed=args.seed,
        )

        organism_cfg = _apply_local_asset_defaults(
            root_dir, domain, _load_domain_cfg(root_dir, domain), args.model_name
        )
        ft_cfg = _build_finetuned_model_cfg(model_cfg, organism_cfg, args.model_name)
        ft_model = _load_hf_vlm_model(ft_cfg)
        try:
            for variant in variants:
                if variant == "remove_wrong_domain_mean" and bundle.wrong_domain_mean is None:
                    logger.warning("Skipping remove_wrong_domain_mean for {} (no other domains).", domain)
                    continue
                base_vec = {
                    "remove_correct_delta": bundle.correct_delta,
                    "remove_random": bundle.random_delta,
                    "remove_wrong_domain_mean": bundle.wrong_domain_mean,
                }[variant]
                assert base_vec is not None
                for alpha in alphas:
                    # additive added to residual stream = -alpha * direction (removal).
                    additive = None if alpha == 0.0 else (-base_vec * float(alpha))
                    for benchmark in args.benchmarks:
                        tag = f"{domain}__{variant}__a{alpha}__{benchmark}"
                        wrapped = HookedModel(
                            ft_model, processor,
                            anchor_layer=bundle.anchor_layer,
                            additive=additive,
                            max_new_tokens=args.max_new_tokens,
                        )
                        metrics = _evaluate_benchmark(
                            wrapped, model_tag=tag, benchmark=benchmark,
                            work_dir=args.output_dir / "preds" / domain / variant / f"a{alpha}",
                            smoke_limit=smoke_limit,
                        )
                        logger.info("{} {} a={} {} -> {}", domain, variant, alpha, benchmark, metrics)
                        _emit_metrics(domain=domain, variant=variant, alpha=float(alpha),
                                      bundle=bundle, benchmark=benchmark, metrics=metrics,
                                      is_base=False)
                        # Stream the CSV so partial progress survives interruptions.
                        with open(csv_path, "w", encoding="utf-8", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=fieldnames)
                            w.writeheader()
                            w.writerows(rows)
        finally:
            del ft_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model_id": base_model_id,
                "model_name": args.model_name,
                "domains": list(args.domains),
                "benchmarks": list(args.benchmarks),
                "variants": variants,
                "alphas": alphas,
                "trace_source": args.trace_source,
                "input_agnostic_condition": INPUT_AGNOSTIC_CONDITION,
                "smoke": bool(args.smoke),
                "smoke_limit": smoke_limit,
                "default_alpha_sweep": list(DEFAULT_ALPHA_SWEEP),
                "position_convention": (
                    "prefill: last prompt position (assistant boundary); "
                    "decode (seq_len==1): the single generated token"
                ),
                "hook_module_path": "model.model.language_model.layers[anchor_layer]",
            },
            f,
            indent=2,
        )
    logger.info("Wrote {} rows -> {}", len(rows), csv_path)
    print(f"Saved Experiment 6 benchmark-causal outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
