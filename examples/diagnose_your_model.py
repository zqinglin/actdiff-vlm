"""Diagnose the persistent domain prior in your own base + finetuned VLM pair.

    python examples/diagnose_your_model.py

Edit BASE / FINETUNED and the `samples` list for your own models and data.
Each sample is an image-conditioned example the finetuned model was trained to
produce: {"image": <PIL image or path>, "prompt": ..., "response": ...}.
"""
from actdiff import ActDiff

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
FINETUNED = "AdaptLLM/biomed-Qwen2.5-VL-3B-Instruct"   # id / local path / LoRA adapter (pass lora=True)


def main() -> None:
    from PIL import Image  # noqa: F401  (used when you load real images)

    # Replace with your own examples.
    samples = [
        # {"image": Image.open("img1.png").convert("RGB"),
        #  "prompt": "What abnormality is shown?", "response": "..."},
    ]
    if not samples:
        raise SystemExit("Add a few {image, prompt, response} examples to `samples` first.")

    ad = ActDiff.from_pretrained(base=BASE, finetuned=FINETUNED)

    trace = ad.extract_trace(samples)                 # diagnose the persistent prior
    print("trace summary  :", trace.summary())
    print("sensitivity gap:", ad.sensitivity_gap(samples))   # measure the illusion (nats)
    print("dose response  :", ad.dose_response(samples, trace))  # causal repair curve

    trace.save("trace.pt")
    with ad.repair(trace, alpha=0.6):                 # inference-time repair
        print("repaired generation:", ad.generate("What is shown in this image?", samples[0]["image"]))


if __name__ == "__main__":
    main()
