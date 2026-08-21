# Reproduction guide

Every experiment in the paper with the exact command that produces its
result and the inputs it reads.

All commands are run from the release root.

## Experiment → script → output

| Experiment (paper §) | Script | Output (in `results/`) |
| --- | --- | --- |
| Exp 01 — persistent trace per (layer, position) (§4.2) | `scripts/experiments/exp01_extract_persistent_trace.py` | `exp01_main_matrix/` |
| Exp 02 — domain-identification confusion (App.) | `scripts/experiments/exp02_domain_id_confusion.py` | `appendix_exp2_confusion/` |
| Exp 03 — multimodal-condition stability (§4.2) | `scripts/experiments/exp03_multimodal_conditions.py` | `exp03_multimodal/` |
| Exp 06 — causal ablation on MMStar (§4.4) | `scripts/experiments/exp06_causal_ablation.py` | `exp06_bench_v2/`, `exp06_multilayer/`, `exp06_mseed_random/` |
| Exp 11 — image-grounding sensitivity gap (§4.3) | `scripts/experiments/exp11_sensitivity_gap.py` | `exp11_sensitivity/seed_{0,1,2}/` |
| Exp 11 — cross-family (App.) | `scripts/experiments/exp11_cross_family_probe.py` + `exp11_aggregate_cross_family.py` | `exp11_cross_family/` |
| Exp 12 — formation dynamics (§4.5) | `scripts/experiments/exp12_formation_dynamics.py` | `exp12_formation/` |
| Exp 13a — generic-mixing baseline (§4.5) | `scripts/experiments/exp13a_generic_mixing.py` | `exp13a_mixing/` |
| Exp 13b — method-aligned regularisers (§4.5) | `scripts/experiments/exp13b_method_aligned.py` | `exp13b_cross_domain/` |
| Exp 13c — fiber localisation (§4.5) | `scripts/experiments/exp13c_fiber_localization.py` | `exp13c_fiber/` |
| Exp 13d — marginalised-KL variants (§4.5) | `scripts/experiments/exp13d_marginalised_kl_eval.py` + `exp13cd_aggregate.py` | `exp13c_fiber/` |
| Exp 14 — cross-family causal recovery (App.) | `scripts/experiments/exp06_causal_ablation.py` per family + `exp14_aggregate.py` | `exp14_cross_family/` |

## Experiment runners

The full pipeline assumes base + AdaptLLM-finetuned VLM checkpoints
exist on disk; see `DATA.md` for the download list. Once the
checkpoints are local, each experiment is a single script.

### Exp 01 — extract persistent trace per (layer, position)

```bash
python scripts/experiments/exp01_extract_persistent_trace.py \
    --model qwen25_VL_3B_Instruct --organism adaptllm_biomed
```

Equivalent for `food` / `remote_sensing` / other model families.

### Exp 03 — multimodal-condition stability

```bash
python scripts/experiments/exp03_multimodal_conditions.py \
    --model qwen25_VL_3B_Instruct \
    --organism adaptllm_biomed adaptllm_food adaptllm_remote_sensing
```

### Exp 06 — causal ablation on MMStar

```bash
# Single-layer
python scripts/experiments/exp06_causal_ablation.py \
    --variant single_layer --organism adaptllm_biomed \
    --alphas 0.0 0.2 0.4 0.6 0.8 1.0 1.2

# Multi-layer
python scripts/experiments/exp06_causal_ablation.py \
    --variant multi_layer --organism adaptllm_biomed \
    --alphas 0.0 0.2 0.4 0.6 0.8 1.0 1.2

# Multi-seed random control
for seed in 1 2; do
    python scripts/experiments/exp06_causal_ablation.py \
        --variant multi_layer --organism adaptllm_biomed \
        --arms remove_random --random-seed $seed \
        --output-suffix _s$seed
done
```

### Exp 11 — image-grounding sensitivity gap (3-seed)

```bash
for seed in 0 1 2; do
    python scripts/experiments/exp11_sensitivity_gap.py \
        --model qwen25_VL_3B_Instruct --seed $seed
done
```

Cross-family version used in the appendix:

```bash
python scripts/experiments/exp11_cross_family_probe.py --seeds 0 1 2
python scripts/experiments/exp11_aggregate_cross_family.py
```

### Exp 12 — formation dynamics

```bash
python scripts/experiments/exp12_formation_dynamics.py \
    --organism adaptllm_biomed --steps 10000 --save-every 250
```

### Exp 13a — generic-mixing baseline

```bash
python scripts/experiments/exp13a_generic_mixing.py \
    --organism adaptllm_biomed --budget 20000
```

### Exp 13b — method-aligned regularisers (B1, B2, B1+B2)

```bash
python scripts/experiments/exp13b_method_aligned.py --method b1 --lambda-mu 1.0
python scripts/experiments/exp13b_method_aligned.py --method b2 --lambda-kl 0.5
python scripts/experiments/exp13b_method_aligned.py --method b1_plus_b2 \
    --lambda-mu 1.0 --lambda-kl 0.5
```

The underlying trainer is `scripts/experiments/train_lora_method_aligned.py`
and takes the same flags directly for fine-grained control.

### Exp 13c — fiber localisation of trained adapters

```bash
python scripts/experiments/exp13c_fiber_localization.py \
    --adapters pure_domain generic_mixing_1_to_1 mu_shift cf_kl mu_shift_cf_kl
```

### Exp 13d — marginalised-KL variants

```bash
python scripts/experiments/exp13b_method_aligned.py --method b2_sameCF
python scripts/experiments/exp13b_method_aligned.py --method b1_plus_b2_multi
python scripts/experiments/exp13d_marginalised_kl_eval.py
python scripts/experiments/exp13cd_aggregate.py
```

### Exp 14 — cross-family causal recovery

```bash
python scripts/experiments/exp06_causal_ablation.py \
    --variant multi_layer --model llava_next_llama3_8B --organism biomed
python scripts/experiments/exp06_causal_ablation.py \
    --variant multi_layer --model llama32_11B_Vision_Instruct --organism biomed
python scripts/experiments/exp14_aggregate.py
```

## Environment

- Single A100-80GB for inference and eval (Exp 01/03/06/11/14).
- Single A100-80GB for LoRA training (Exp 12/13a/13b/13d): bf16 with
  gradient checkpointing, ~1.7 h per B1 run, ~3.4 h per B2-family run.

The conda env is pinned in `environment.yml`. MMStar scoring uses
VLMEvalKit; the harness loads released AdaptLLM checkpoints directly
and arbitrary LoRA adapters via the standard PEFT path.
