from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import torch


DEFAULT_DOMAINS = ["adaptllm_remote_sensing", "adaptllm_food", "adaptllm_biomed"]

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "adaptllm_remote_sensing": [
        "satellite",
        "aerial",
        "remote",
        "sensing",
        "urban",
        "rural",
        "road",
        "river",
        "forest",
        "farmland",
        "coast",
        "airport",
        "building",
        "residential",
        "land",
        "water",
        "field",
    ],
    "adaptllm_food": [
        "food",
        "dish",
        "meal",
        "plate",
        "ingredient",
        "recipe",
        "cook",
        "rice",
        "bread",
        "cake",
        "soup",
        "salad",
        "pizza",
        "pasta",
        "beef",
        "chicken",
        "dessert",
    ],
    "adaptllm_biomed": [
        "medical",
        "biomed",
        "biological",
        "clinical",
        "patient",
        "cell",
        "tissue",
        "tumor",
        "lesion",
        "anatom",
        "patholog",
        "micros",
        "histolog",
        "xray",
        "mri",
        "ct",
        "biopsy",
    ],
    "medical": [
        "medical",
        "clinical",
        "patient",
        "disease",
        "diagnos",
        "patholog",
        "tissue",
        "lesion",
        "cell",
        "tumor",
        "xray",
        "mri",
        "ct",
        "micros",
        "histolog",
        "anatom",
    ],
    "openmed_medical": [
        "medical",
        "clinical",
        "patient",
        "disease",
        "diagnos",
        "patholog",
        "tissue",
        "lesion",
        "cell",
        "tumor",
        "xray",
        "mri",
        "ct",
        "micros",
        "histolog",
        "anatom",
    ],
    "controlled_medical": [
        "medical",
        "clinical",
        "patient",
        "disease",
        "diagnos",
        "patholog",
        "tissue",
        "lesion",
        "cell",
        "tumor",
        "xray",
        "mri",
        "ct",
        "micros",
        "histolog",
        "anatom",
    ],
    "ocr_document": [
        "text",
        "document",
        "ocr",
        "page",
        "paragraph",
        "line",
        "character",
        "transcrib",
        "read",
        "word",
        "sentence",
        "header",
        "footer",
        "invoice",
        "form",
        "receipt",
    ],
    "atlasocr_document": [
        "text",
        "document",
        "ocr",
        "page",
        "paragraph",
        "line",
        "character",
        "transcrib",
        "read",
        "word",
        "sentence",
        "header",
        "footer",
        "invoice",
        "form",
        "receipt",
    ],
    "controlled_ocr_document": [
        "text",
        "document",
        "ocr",
        "page",
        "paragraph",
        "line",
        "character",
        "transcrib",
        "read",
        "word",
        "sentence",
        "header",
        "footer",
        "invoice",
        "form",
        "receipt",
    ],
}


def sorted_layer_dirs(method_dir: Path) -> list[Path]:
    return sorted(
        (p for p in method_dir.iterdir() if p.is_dir() and p.name.startswith("layer_")),
        key=lambda p: int(p.name.split("_")[1]),
    )


def single_dataset_dir(layer_dir: Path) -> Path:
    dataset_dirs = [p for p in layer_dir.iterdir() if p.is_dir()]
    if len(dataset_dirs) != 1:
        raise ValueError(f"Expected exactly one dataset dir under {layer_dir}, got {dataset_dirs}")
    return dataset_dirs[0]


def load_vector_grid(method_dir: Path) -> dict[tuple[int, int], dict[str, object]]:
    grid: dict[tuple[int, int], dict[str, object]] = {}
    for layer_dir in sorted_layer_dirs(method_dir):
        layer = int(layer_dir.name.split("_")[1])
        dataset_dir = single_dataset_dir(layer_dir)
        mean_paths = sorted(
            dataset_dir.glob("mean_pos_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        for mean_path in mean_paths:
            position = int(mean_path.stem.split("_")[-1])
            base_path = dataset_dir / f"base_mean_pos_{position}.pt"
            ft_path = dataset_dir / f"ft_mean_pos_{position}.pt"
            meta_path = dataset_dir / f"mean_pos_{position}.meta"
            diff_vec = torch.load(mean_path, map_location="cpu").float()
            base_vec = torch.load(base_path, map_location="cpu").float()
            ft_vec = torch.load(ft_path, map_location="cpu").float()
            meta = {}
            if meta_path.exists():
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
            diff_norm = float(torch.norm(diff_vec))
            base_norm = float(torch.norm(base_vec))
            ft_norm = float(torch.norm(ft_vec))
            avg_norm = (base_norm + ft_norm) / 2.0
            normalized_diff_norm = diff_norm / avg_norm if avg_norm > 0 else 0.0
            grid[(layer, position)] = {
                "layer": layer,
                "position": position,
                "dataset": dataset_dir.name,
                "diff_vec": diff_vec,
                "base_vec": base_vec,
                "ft_vec": ft_vec,
                "diff_norm": diff_norm,
                "base_norm": base_norm,
                "ft_norm": ft_norm,
                "normalized_diff_norm": normalized_diff_norm,
                "meta": meta,
                "logit_lens_path": dataset_dir / f"logit_lens_pos_{position}.pt",
            }
    return grid


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def discover_seed_dirs(results_root: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if not results_root.exists():
        return out
    for child in sorted(results_root.iterdir()):
        if child.is_dir() and child.name.startswith("seed_"):
            out.append((child.name, child))
    return out


def discover_sample_dirs(results_root: Path) -> list[tuple[int, Path]]:
    out: list[tuple[int, Path]] = []
    if not results_root.exists():
        return out
    for child in sorted(results_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("samples_"):
            continue
        out.append((int(child.name.split("_")[1]), child))
    return out


def normalize_token(token: str) -> str:
    cleaned = token.strip().lower()
    cleaned = cleaned.replace("\n", " ").replace("\t", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" '\"`.,:;!?()[]{}<>|\\/+-=*")
    return cleaned


def token_matches_keywords(token: str, keywords: Iterable[str]) -> bool:
    normalized = normalize_token(token)
    if not normalized:
        return False
    return any(keyword in normalized for keyword in keywords)
