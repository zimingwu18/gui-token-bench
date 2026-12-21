"""ScreenSpot examples and normalized click scoring."""
import ast
import io
import os
from pathlib import Path
from dataclasses import dataclass

DATASET_ID = "bevaya/ScreenSpot"
DATASET_REVISION = "0be08781e2e188582f6131625ae1598d443b4d5d"


def parse_point(text):
    try:
        pair = ast.literal_eval(text.strip())
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in pair):
        return None
    return tuple(map(float, pair))


def target_box(values):
    x0, y0, x1, y1 = map(float, values)
    if not (0 <= x0 <= x1 <= 1 and 0 <= y0 <= y1 <= 1):
        raise ValueError(f"Expected normalized xyxy, got {values!r}")
    return x0, y0, x1, y1


def hit(point, box):
    x0, y0, x1, y1 = box
    return point is not None and x0 <= point[0] <= x1 and y0 <= point[1] <= y1


@dataclass(frozen=True)
class Sample:
    index: int
    name: str
    instruction: str
    kind: str
    platform: str
    box: tuple[float, float, float, float]
    image: dict

    @property
    def area(self):
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * (y1 - y0)

    def open_image(self):
        from PIL import Image

        payload = self.image.get("bytes")
        source = io.BytesIO(payload) if payload is not None else self.image["path"]
        with Image.open(source) as image:
            return image.convert("RGB")


def load_samples():
    from datasets import Image, load_dataset

    if local := os.environ.get("GUI_BENCH_PARQUET_DIR"):
        shards = sorted(Path(local).rglob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No parquet shards in {local}")
        dataset = load_dataset("parquet", data_files=[str(p) for p in shards], split="train")
    else:
        dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="test")
    if len(dataset) != 1272:
        raise ValueError(f"Expected 1272 ScreenSpot rows, found {len(dataset)}")
    dataset = dataset.cast_column("image", Image(decode=False))
    return [
        Sample(i, row["file_name"], row["instruction"], row["data_type"], row["data_source"],
               target_box(row["bbox"]), row["image"])
        for i, row in enumerate(dataset)
    ]

