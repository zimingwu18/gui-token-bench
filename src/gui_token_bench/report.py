"""Paired report with screenshot-cluster bootstrap confidence intervals."""
from collections import defaultdict
import json
import math
import random
from statistics import mean, median


def percentile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * p) - 1)]


def clustered_ci(rows, trials=2000):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["image"]].append(int(r["fastv"]["hit"]) - int(r["baseline"]["hit"]))
    totals = [(sum(ds), len(ds)) for ds in blocks.values()]
    if len(totals) < 2:
        return None
    rng = random.Random(42)
    means = []
    for _ in range(trials):
        picked = rng.choices(totals, k=len(totals))
        means.append(sum(v for v, _ in picked) / sum(n for _, n in picked))
    return [percentile(means, 0.025), percentile(means, 0.975)]


def summarize(rows):
    if not rows:
        raise ValueError("No completed pairs")
    totals = {}
    for label in ("baseline", "fastv"):
        xs = [r[label] for r in rows]
        totals[label] = {
            "hits": sum(r["hit"] for r in xs), "accuracy": mean(r["hit"] for r in xs),
            "invalid": sum(r["point"] is None for r in xs),
            "ttft_p50_ms": median(r["ttft_ms"] for r in xs),
            "ttft_p95_ms": percentile([r["ttft_ms"] for r in xs], .95),
            "total_p50_ms": median(r["total_ms"] for r in xs),
            "vision_p50_ms": median(r["vision_cuda_ms"] for r in xs),
            "decoder_prefill_p50_ms": median(r["decoder_prefill_cuda_ms"] for r in xs),
            "selection_p50_ms": median(r["selection_cuda_ms"] for r in xs),
            "peak_mib": max(r["peak_mib"] for r in xs),
            "kept_image_tokens_p50": median(r["kept_image_tokens"] for r in xs),
        }
    groups = {"all": rows, "smallest_quartile": [r for r in rows if r["small"]]}
    for key in ("kind", "platform"):
        for name in {r[key] for r in rows}:
            groups[f"{key}/{name}"] = [r for r in rows if r[key] == name]
    accuracy = {
        group: {"n": len(xs), "baseline": mean(r["baseline"]["hit"] for r in xs),
                "fastv": mean(r["fastv"]["hit"] for r in xs), "delta_ci": clustered_ci(xs)}
        for group, xs in sorted(groups.items()) if xs
    }
    lost = [r["id"] for r in rows if r["baseline"]["hit"] and not r["fastv"]["hit"]]
    gained = [r["id"] for r in rows if r["fastv"]["hit"] and not r["baseline"]["hit"]]
    return {"n": len(rows), "totals": totals, "groups": accuracy, "lost": lost, "gained": gained}


def write_report(directory, rows, metadata):
    result = summarize(rows)
    result["metadata"] = metadata
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (directory / "summary.json").write_text(text, encoding="utf-8")
    b, f = (result["totals"][k] for k in ("baseline", "fastv"))
    lines = [
        "# ScreenSpot benchmark", "",
        f"Completed pairs: **{result['n']} / {metadata['planned']}** "
        f"({metadata['dataset_size']} in pinned test split).", "",
        f"GPU: {metadata['gpu']}. Precision: {metadata['dtype']}. "
        f"Attention: eager. Image token cap: {metadata['max_image_tokens']}.", "",
        "| Metric | Baseline | FastV |",
        "| --- | ---: | ---: |",
        f"| Point-in-box hit rate | {b['accuracy']:.2%} | {f['accuracy']:.2%} |",
    ]
    for key, title, unit in (
        ("ttft_p50_ms", "TTFT P50", "ms"), ("ttft_p95_ms", "TTFT P95", "ms"),
        ("total_p50_ms", "Complete coordinate P50", "ms"),
        ("vision_p50_ms", "Vision stage P50", "ms"),
        ("decoder_prefill_p50_ms", "Decoder prefill P50", "ms"),
        ("peak_mib", "Maximum PyTorch allocated memory", "MiB"),
        ("kept_image_tokens_p50", "Visual tokens after the cut, P50", ""),
    ):
        lines.append(f"| {title} | {b[key]:.1f} {unit} | {f[key]:.1f} {unit} |")
    lines += ["", "## Accuracy by group", "",
              "| Group | N | Baseline | FastV | FastV − baseline (95% CI, pp) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, g in result["groups"].items():
        interval = g["delta_ci"]
        ci = "—" if interval is None else f"[{interval[0]*100:+.1f}, {interval[1]*100:+.1f}]"
        lines.append(f"| {name} | {g['n']} | {g['baseline']:.2%} | {g['fastv']:.2%} | {ci} |")
    lines += ["", f"Baseline-only hits: {len(result['lost'])}. FastV-only hits: {len(result['gained'])}.",
              "Sample IDs and per-layer traces are available in the JSON outputs.", "",
              "TTFT starts after image decode and includes input preprocessing and the first token selection. "
              "Accuracy intervals use a screenshot-cluster bootstrap. Peak allocated memory includes weights.", ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result

