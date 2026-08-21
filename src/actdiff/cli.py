"""Command-line interface: ``actdiff diagnose | gap | dose``.

Data is a JSONL file with one ``{"image": <path>, "prompt": ..., "response": ...}``
record per line. Run ``actdiff <cmd> -h`` for options.
"""
from __future__ import annotations

import argparse
import json
import sys


def _load_data(path: str) -> list[dict]:
    from PIL import Image

    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            img = rec.get("image")
            if isinstance(img, str):
                rec = dict(rec)
                rec["image"] = Image.open(img).convert("RGB")
            records.append(rec)
    if not records:
        raise SystemExit(f"no records read from {path}")
    return records


def _add_pair_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base", required=True, help="base VLM id / path")
    p.add_argument("--finetuned", required=True, help="finetuned VLM id / path / LoRA adapter")
    p.add_argument("--data", required=True, help="JSONL of {image, prompt, response}")
    p.add_argument("--lora", action="store_true", help="treat --finetuned as a LoRA adapter on --base")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--n-positions", type=int, default=5)
    p.add_argument("--layers", type=int, nargs="*", default=None, help="decoder layers (default: all)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="actdiff", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("diagnose", help="extract the persistent domain-prior trace")
    _add_pair_args(d)
    d.add_argument("--out", default="trace.pt")

    g = sub.add_parser("gap", help="measure the image-grounding sensitivity gap")
    _add_pair_args(g)
    g.add_argument("--clean", default="real")
    g.add_argument("--corrupt", default="blank")

    ds = sub.add_parser("dose", help="repair dose-response sweep on the finetuned model")
    _add_pair_args(ds)
    ds.add_argument("--trace", default=None, help="a saved trace.pt (else one is extracted)")
    ds.add_argument("--alphas", type=float, nargs="*", default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])

    args = ap.parse_args(argv)

    import actdiff

    ad = actdiff.ActDiff.from_pretrained(
        base=args.base, finetuned=args.finetuned, lora=args.lora, dtype=args.dtype
    )
    data = _load_data(args.data)

    if args.cmd == "diagnose":
        trace = ad.extract_trace(data, layers=args.layers, n_positions=args.n_positions)
        trace.save(args.out)
        print(json.dumps(trace.summary(), indent=2, default=str))
        print(f"[saved trace -> {args.out}]", file=sys.stderr)
    elif args.cmd == "gap":
        print(json.dumps(
            ad.sensitivity_gap(data, clean=args.clean, corrupt=args.corrupt, n_positions=args.n_positions),
            indent=2,
        ))
    elif args.cmd == "dose":
        trace = (
            actdiff.Trace.load(args.trace)
            if args.trace
            else ad.extract_trace(data, layers=args.layers, n_positions=args.n_positions)
        )
        curve = ad.dose_response(
            data, trace, alphas=args.alphas, layers=args.layers, n_positions=args.n_positions
        )
        print(json.dumps(curve, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
