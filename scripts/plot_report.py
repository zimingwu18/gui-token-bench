"""Render measured latency components and a layer trace."""
from pathlib import Path
import argparse
import json

from matplotlib.figure import Figure


def plot(run: Path, output: Path) -> None:
    result = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    with (run / "pairs.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    example = next((r for r in rows if r["baseline"]["hit"] and not r["fastv"]["hit"]), rows[0])
    modes = ("baseline", "fastv")
    colors = {"baseline": "#536880", "fastv": "#087E83"}
    names = {"baseline": "Unpruned", "fastv": "FastV"}
    metrics = [
        ("decoder_prefill_p50_ms", "Decoder prefill P50"),
        ("ttft_p95_ms", "First token P95"),
        ("total_p50_ms", "Full response P50"),
    ]
    fig = Figure(figsize=(11.7, 4.3), layout="constrained")
    axes = fig.subplots(1, 2)
    latency, layers = axes
    for index, mode in enumerate(modes):
        values = [result["totals"][mode][key] for key, _ in metrics]
        bar = latency.barh([i + (index - .5) * .32 for i in range(3)], values,
                           height=.30, color=colors[mode], label=names[mode])
        latency.bar_label(bar, fmt="%.0f", padding=4, fontsize=8)
        lengths = example[mode]["layer_input_lengths"]
        layers.step(range(1, len(lengths) + 1), lengths, where="post",
                    color=colors[mode], linewidth=2, label=names[mode])
    latency.set_yticks(range(3), [title for _, title in metrics])
    latency.invert_yaxis()
    latency.set_xlim(0, max(result["totals"][m][k] for m in modes for k, _ in metrics) * 1.17)
    latency.set(xlabel="Measured latency (ms)", title=f"Latency by scope ({result['n']:,} pairs)")
    layers.set(xlabel="Decoder layer", ylabel="Token rows at prefill input",
               title=f"Measured sequence trace (sample {example['id']})")
    for axis in axes:
        axis.grid(alpha=.22)
        axis.legend(frameon=False)
        axis.spines[['top', 'right']].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)

