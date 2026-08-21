"""Turn user-supplied image-conditioned examples into engine samples.

Users bring their own data as ``(image, prompt, response)`` triples; this module
builds the internal ``VLMSample`` objects, applies the image-degradation
conditions that define ActDiff, and prepares processor inputs.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch

from . import _engine as E
from diffing.methods.vlm_activation_difference_lens.data import _content_with_image


def make_sample(image: Any, prompt: str, response: str) -> E.VLMSample:
    """Build one image-conditioned user/assistant sample.

    ``image`` may be a PIL image (or anything the processor accepts as an image);
    ``prompt`` is the user turn, ``response`` the assistant turn whose hidden
    states ActDiff analyses.
    """
    prefix = [{"role": "user", "content": _content_with_image(image, str(prompt))}]
    full = [
        prefix[0],
        {"role": "assistant", "content": [{"type": "text", "text": str(response)}]},
    ]
    return E.VLMSample(
        image=image,
        prefix_messages=prefix,
        full_messages=full,
        assistant_text=str(response),
        metadata={
            "user_text": str(prompt),
            "original_user_text": str(prompt),
            "assistant_text": str(response),
            "prompt_template": "identity",
        },
    )


def to_samples(records: Iterable[Mapping[str, Any] | E.VLMSample]) -> list[E.VLMSample]:
    """Normalise a list of records into ``VLMSample`` objects.

    Each record is either an existing ``VLMSample`` or a mapping with keys
    ``image`` + ``prompt`` + ``response`` (aliases: ``question`` / ``answer``).
    """
    out: list[E.VLMSample] = []
    for rec in records:
        if isinstance(rec, E.VLMSample):
            out.append(rec)
            continue
        image = rec["image"]
        prompt = rec.get("prompt", rec.get("question"))
        response = rec.get("response", rec.get("answer"))
        if prompt is None or response is None:
            raise ValueError("record needs prompt/response (or question/answer) keys")
        out.append(make_sample(image, prompt, response))
    return out


def degrade(samples: list[E.VLMSample], condition: str, *, seed: int = 0) -> list[E.VLMSample]:
    """Apply one image-degradation condition (real / shuffled / text_only / blank / gaussian)."""
    engine_cond = E.CONDITION_ALIASES.get(str(condition).lower(), str(condition))
    return E.apply_vlm_probe_condition(samples, condition=engine_cond, seed=seed)


def prepare(
    samples: list[E.VLMSample],
    processor: Any,
    *,
    n_positions: int = 5,
) -> list[E.PreparedVLMExample]:
    """Run the processor and locate the first ``n_positions`` assistant tokens."""
    prepared: list[E.PreparedVLMExample] = []
    for sample in samples:
        example = E.prepare_vlm_example(
            sample,
            processor=processor,
            n_positions=n_positions,
            device=torch.device("cpu"),
        )
        if example is not None:
            prepared.append(example)
    if not prepared:
        raise ValueError(
            "No usable examples after preparation "
            "(all responses shorter than n_positions, or image/processor mismatch)."
        )
    return prepared
