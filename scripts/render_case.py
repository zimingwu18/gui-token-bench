"""Render a benchmark screenshot with its annotated target and model clicks."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from gui_token_bench.screenspot import load_samples


def render(run: Path, sample_id: int, output: Path) -> None:
    with (run / "pairs.jsonl").open(encoding="utf-8") as file:
        row = next((row for line in file if (row := json.loads(line))["id"] == sample_id), None)
    if row is None:
        raise ValueError(f"Sample {sample_id} is absent from the run")
    sample = load_samples()[sample_id]
    if sample.name != row["image"]:
        raise ValueError("Dataset example does not match the saved prediction")
    image = sample.open_image()
    image.thumbnail((820, 640))
    panel_width, top = image.width, 54
    canvas = Image.new("RGB", (2 * panel_width + 12, image.height + top), "#F7F9FC")
    draw = ImageDraw.Draw(canvas)
    scale = max(2, min(image.width, image.height) // 160)
    for i, (mode, title) in enumerate((("baseline", "Unpruned"), ("fastv", "FastV"))):
        offset = i * (panel_width + 12)
        canvas.paste(image, (offset, top))
        def px(x, y):
            return offset + x * image.width, top + y * image.height
        prediction = row[mode]
        x0, y0, x1, y1 = row["box"]
        draw.rectangle((*px(x0, y0), *px(x1, y1)), outline="#FFB429", width=2 * scale)
        if point := prediction["point"]:
            x, y = px(*point)
            radius = 4 * scale
            draw.line((x - radius, y, x + radius, y), fill="#14B4DA", width=scale)
            draw.line((x, y - radius, x, y + radius), fill="#14B4DA", width=scale)
        outcome = "hit" if prediction["hit"] else "miss"
        draw.text((offset + 12, 12), f"{title}: {outcome}  |  yellow: target  cyan: prediction",
                  fill="#183149")
        draw.text((offset + 12, 29), sample.instruction[:100], fill="#183149")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sample_id", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.sample_id, args.output)

