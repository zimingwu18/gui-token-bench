from gui_token_bench.report import clustered_ci, percentile
from gui_token_bench.screenspot import hit, parse_point, target_box
import pytest


@pytest.mark.parametrize("value", ["[]", "([0.2, 0.3],)", "[True, 0.3]", "[0.3, -0.1]", "[1e999, 0.9]", "[0, 0] x"])
def test_invalid_points(value):
    assert parse_point(value) is None


def test_inclusive_box():
    box = target_box([0.1, 0.2, 0.4, 0.7])
    assert hit(parse_point("[0.4, 0.7]"), box)
    assert not hit(parse_point("[0.41, 0.7]"), box)
    assert not hit(None, box)
    with pytest.raises(ValueError):
        target_box([1, 0, 0, 1])


def test_quantile_and_paired_interval():
    assert percentile([4, 1, 3, 2], .95) == 4
    rows = [{"image": name, "baseline": {"hit": True}, "fastv": {"hit": True}} for name in ("a", "b")]
    assert clustered_ci(rows, trials=20) == [0, 0]

