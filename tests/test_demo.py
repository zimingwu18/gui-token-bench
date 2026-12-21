import json
from pathlib import Path
import subprocess
import sys
from importlib.resources import files

from gui_token_bench.demo import replay


def test_recorded_demo(tmp_path, capsys):
    from PIL import Image

    replay(tmp_path)
    captured = capsys.readouterr().out
    assert "Visual tokens: 754 -> 377" in captured
    assert "Layer 3 input rows: 820 -> 443" in captured
    trace = json.loads((tmp_path / "trace.json").read_text())
    expected = json.loads(files("gui_token_bench").joinpath("v100_trace.json").read_text())
    assert trace == expected
    assert trace["baseline"]["hit"] and not trace["fastv"]["hit"]
    with Image.open(tmp_path / "demo.png") as image:
        image.verify()


def test_saved_report_plot_headless(tmp_path):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    recorded = (root / "results/v100/summary.json").read_text(encoding="utf-8")
    (tmp_path / "summary.json").write_text(recorded, encoding="utf-8")
    example = (root / "results/v100/example-trace.json").read_text(encoding="utf-8")
    (tmp_path / "pairs.jsonl").write_text(json.dumps(json.loads(example)) + "\n", encoding="utf-8")
    output = tmp_path / "tradeoff.png"
    subprocess.run(
        [sys.executable, str(root / "scripts/plot_report.py"), str(tmp_path), str(output)],
        check=True,
    )
    with Image.open(output) as image:
        image.verify()
