"""Benchmark CLI with paired ordering and resumable sample-level records."""
import argparse
import hashlib
import json
import platform
import random
import statistics
from pathlib import Path
from time import perf_counter

from .report import write_report
from .screenspot import DATASET_ID, DATASET_REVISION, hit, load_samples, parse_point


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid record in {path} at line {i}") from exc
    return rows


def run(args):
    import torch
    import transformers

    from .fastv import Policy
    from .showui import MODEL_ID, MODEL_REVISION, Runner

    if (args.limit is not None and args.limit < 1) or args.warmup < 1:
        raise SystemExit("Use positive --limit and --warmup")
    if args.max_new_tokens < 1 or args.max_image_tokens < 128 or not 0 < args.drop < 1:
        raise SystemExit("Use a positive generation limit, at least 128 image tokens and 0 < drop < 1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the selected GPU environment.")
    all_samples = load_samples()
    small_count = (len(all_samples) + 3) // 4
    smallest = {s.index for s in sorted(all_samples, key=lambda s: (s.area, s.index))[:small_count]}
    samples = list(all_samples)
    random.Random(args.seed).shuffle(samples)
    samples = samples[:args.limit]
    plan = [s.index for s in samples]
    metadata = {
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION, "dataset_size": len(all_samples),
        "model": MODEL_ID, "model_revision": MODEL_REVISION, "planned": len(samples),
        "plan_hash": hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
        "dtype": args.dtype, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
        "after": args.after, "drop": args.drop, "max_image_tokens": args.max_image_tokens,
        "max_new_tokens": args.max_new_tokens, "warmup": args.warmup, "seed": args.seed,
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != metadata:
        raise SystemExit("Run directory belongs to a different configuration")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log = out / "pairs.jsonl"
    rows = read_jsonl(log)
    ids = [r["id"] for r in rows]
    if ids != plan[:len(ids)]:
        raise SystemExit("Existing run records do not match the sample plan")
    if len(ids) == len(plan):
        write_report(out, rows, metadata)
        return

    runner = Runner(args.max_image_tokens, args.dtype)
    policies = {"baseline": Policy(args.after, 0), "fastv": Policy(args.after, args.drop)}
    policies["fastv"].validate(len(runner.decoder.decoder.layers))

    for sample in samples[:min(3, len(samples))]:
        image = sample.open_image()
        count = runner.check_reference(image, sample.instruction, args.max_new_tokens)
        print(f"R=0 match against native generate: sample {sample.index}, {count} tokens", flush=True)
    for index in range(args.warmup):
        sample = samples[index % len(samples)]
        image = sample.open_image()
        for policy in policies.values():
            runner.run(image, sample.instruction, policy, args.max_new_tokens)
    print(f"Starting measured pairs: {len(ids)}/{len(plan)} complete", flush=True)

    recent = []
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        for order, sample in enumerate(samples[len(ids):], start=len(ids)):
            start = perf_counter()
            image = sample.open_image()
            row = {
                "id": sample.index, "image": sample.name, "kind": sample.kind,
                "platform": sample.platform, "instruction": sample.instruction,
                "box": sample.box, "area": sample.area, "small": sample.index in smallest,
            }
            mode_order = ("fastv", "baseline") if order % 2 else ("baseline", "fastv")
            for mode in mode_order:
                record = runner.run(image, sample.instruction, policies[mode], args.max_new_tokens)
                point = parse_point(record["output"])
                row[mode] = {**record, "point": point, "hit": hit(point, sample.box)}
            if not row["fastv"]["kept_image_tokens"] < row["fastv"]["image_tokens"]:
                raise RuntimeError("Expected visual sequence shortening for this configuration")
            row["order"] = mode_order
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            recent = (recent + [perf_counter() - start])[-30:]
            done = order + 1
            if done <= 3 or done % 10 == 0 or done == len(plan):
                eta = (len(plan) - done) * statistics.mean(recent)
                print(f"{done}/{len(plan)} pairs | {statistics.mean(recent):.2f} s/pair | ETA {eta/60:.1f} min", flush=True)
    write_report(out, rows, metadata)
    print(f"Report: {out / 'report.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="Evaluate baseline and FastV on the same examples")
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--limit", type=int)
    compare.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    compare.add_argument("--after", type=int, default=2)
    compare.add_argument("--drop", type=float, default=0.50)
    compare.add_argument("--max-image-tokens", type=int, default=768)
    compare.add_argument("--max-new-tokens", type=int, default=32)
    compare.add_argument("--warmup", type=int, default=3)
    compare.add_argument("--seed", type=int, default=42)
    demo = commands.add_parser("demo", help="Replay one recorded V100 trace on CPU")
    demo.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report", help="Summarize an existing, possibly partial run")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        run(args)
    elif args.command == "demo":
        from .demo import replay

        replay(args.output)
    else:
        manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        write_report(args.output, read_jsonl(args.output / "pairs.jsonl"), manifest)


if __name__ == "__main__":
    main()

