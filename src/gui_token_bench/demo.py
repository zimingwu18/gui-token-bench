"""Render the shipped offline replay of one measured V100 sample."""
from importlib.resources import files
import json
from pathlib import Path


def draw_trace(trace, output: Path) -> None:
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise SystemExit('The demo requires matplotlib. Install with: python -m pip install ".[plots]"') from exc

    before = trace["baseline"]
    after = trace["fastv"]
    palette = {"baseline": "#475B76", "fastv": "#006C67"}
    figure = Figure(figsize=(11.4, 4.4), layout="constrained", facecolor="#F6F8FC")
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    figure.suptitle(f'A real V100 trace  /  ScreenSpot sample {trace["id"]}',
                    x=.023, ha="left", fontweight="bold", color="#182840", fontsize=17)
    for mode, name in (("baseline", "Unpruned"), ("fastv", "FastV, 50% visual drop")):
        values = trace[mode]["layer_input_lengths"]
        left.step(range(1, len(values) + 1), values, where="post", label=name,
                  linewidth=2.6, color=palette[mode])
    left.axvline(3, color="#9BAABA", linestyle=":", linewidth=1)
    left.set(xlabel="Decoder layer", ylabel="Input sequence rows",
             title="The decoder actually sees a shorter sequence")
    left.set_xticks([1, 3, 8, 16, 24, 28])
    left.legend(loc="center right", frameon=False)

    x0, y0, x1, y1 = trace["box"]
    from matplotlib.patches import Rectangle

    right.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.5,
                              edgecolor="#C17B23", facecolor="#F7E6BF", label="Target box"))
    points = [before["point"], after["point"]]
    for mode, label in (("baseline", "Unpruned point"), ("fastv", "FastV point")):
        if point := trace[mode]["point"]:
            right.scatter(*point, label=label, color=palette[mode], zorder=4, s=52)
    xs = [x0, x1, *(p[0] for p in points if p is not None)]
    ys = [y0, y1, *(p[1] for p in points if p is not None)]
    right.set_xlim(max(0, min(xs) - .10), min(1, max(xs) + .1))
    right.set_ylim(min(1, max(ys) + .12), max(0, min(ys) - .12))
    right.set(xlabel="Normalized x", ylabel="Normalized y",
              title="Where the two variants clicked")
    right.legend(loc="upper right", fontsize=8, frameon=False)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.18)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=160, facecolor=figure.get_facecolor())


def replay(output: Path) -> None:
    source = files("gui_token_bench").joinpath("v100_trace.json")
    data = source.read_text(encoding="utf-8")
    trace = json.loads(data)
    output.mkdir(parents=True, exist_ok=True)
    draw_trace(trace, output / "demo.png")
    (output / "trace.json").write_text(data, encoding="utf-8")
    base, pruned = trace["baseline"], trace["fastv"]
    print(f'Recorded V100 trace: ScreenSpot sample {trace["id"]}')
    print(f'Visual tokens: {base["image_tokens"]} -> {pruned["kept_image_tokens"]}')
    print(f'Layer 3 input rows: {base["layer_input_lengths"][2]} -> {pruned["layer_input_lengths"][2]}')
    print(f'Wrote {output / "trace.json"} and {output / "demo.png"}')
