"""actdiff — diagnose, repair, and prevent persistent domain priors in VLMs.

A model-first facade over the VLM Activation Difference Lens. Point it at a base
model and its narrowly finetuned counterpart and it gives you the full loop:

    from actdiff import ActDiff

    ad = ActDiff.from_pretrained(
        base="Qwen/Qwen2.5-VL-3B-Instruct",
        finetuned="AdaptLLM/biomed-Qwen2.5-VL-3B-Instruct",
    )
    trace = ad.extract_trace(samples)      # diagnose the persistent domain prior
    print(trace.summary())

See ``ActDiff.sensitivity_gap`` (measure the illusion), ``ActDiff.repair``
(inference-time fix), and ``actdiff.train`` (training-time prevention).
"""
from __future__ import annotations

from typing import Any

from .models import VLMPair, load_pair
from .diagnose import Trace, extract_trace, DEFAULT_CONDITIONS
from .measure import sensitivity_gap, dose_response
from .repair import repair as _repair, steer

__version__ = "0.1.0"

__all__ = [
    "ActDiff",
    "VLMPair",
    "Trace",
    "load_pair",
    "extract_trace",
    "sensitivity_gap",
    "dose_response",
    "steer",
    "DEFAULT_CONDITIONS",
]


class ActDiff:
    """Facade bundling a :class:`VLMPair` with the diagnostic / repair loop."""

    def __init__(self, pair: VLMPair):
        self.pair = pair

    @classmethod
    def from_pretrained(
        cls,
        base: str,
        finetuned: str,
        *,
        lora: bool = False,
        processor: Any | None = None,
        vlm_family: str | None = None,
        dtype: str = "bfloat16",
        device_map: str | None = "auto",
    ) -> "ActDiff":
        """Load a base + finetuned VLM pair from ids / paths / adapters."""
        return cls(
            load_pair(
                base,
                finetuned,
                lora=lora,
                processor=processor,
                vlm_family=vlm_family,
                dtype=dtype,
                device_map=device_map,
            )
        )

    @classmethod
    def from_pair(cls, pair: VLMPair) -> "ActDiff":
        return cls(pair)

    def extract_trace(self, samples: list, **kwargs) -> Trace:
        """Diagnose: extract the persistent domain-prior trace. See :func:`extract_trace`."""
        return extract_trace(self.pair, samples, **kwargs)

    def sensitivity_gap(self, samples: list, **kwargs) -> dict:
        """Measure the illusion: the image-grounding sensitivity gap (nats)."""
        return sensitivity_gap(self.pair, samples, **kwargs)

    def dose_response(self, samples: list, trace: Trace, **kwargs) -> dict:
        """Sweep repair strength on the finetuned model. See :func:`dose_response`."""
        return dose_response(self.pair, samples, trace, **kwargs)

    def repair(self, trace: Trace, *, alpha: float = 0.6, layers=None, condition=None, positions=None):
        """Context manager that subtracts ``alpha * direction`` from the finetuned model.

        ::

            with ad.repair(trace, alpha=0.6):
                text = ad.generate("What is shown?", image)
        """
        return _repair(
            self.pair.finetuned, trace, alpha=alpha, layers=layers, condition=condition, positions=positions
        )

    def generate(self, prompt: str, image=None, *, max_new_tokens: int = 128, temperature: float = 0.0) -> str:
        """Greedy/sampled generation from the finetuned model (honours an active ``repair``)."""
        from ._engine import generate_vlm_messages
        content = [{"type": "image", "image": image}] if image is not None else []
        content.append({"type": "text", "text": str(prompt)})
        messages = [[{"role": "user", "content": content}]]
        return generate_vlm_messages(
            self.pair.finetuned,
            self.pair.processor,
            messages,
            vlm_family=self.pair.family,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )[0]
