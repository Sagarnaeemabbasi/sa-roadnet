from types import SimpleNamespace

from sa_roadnet.config import load_config
from sa_roadnet.selfmonitor.coverage import coverage_gaps, frame_check

CFG = load_config()
SM = SimpleNamespace(threshold=10.0)
GOOD = {"brightness": 120.0, "blur": 500.0}


def test_frame_check_reasons():
    f = CFG["coverage"]["surprise_factor"]
    assert frame_check(GOOD, 10.0 * f * 0.9, SM, CFG) == []
    assert frame_check(GOOD, 10.0 * f * 1.1, SM, CFG) == ["unfamiliar"]
    assert frame_check({"brightness": 20.0, "blur": 500.0}, None, SM, CFG) == ["lighting"]
    assert frame_check({"brightness": 120.0, "blur": 1.0}, None, None, CFG) == ["blur"]


def test_coverage_gaps_grouping():
    r = [[], ["lighting"], ["lighting"], [], ["lighting", "unfamiliar"], [], [], ["blur"], [], []]
    t = [float(i) for i in range(len(r))]
    gaps = coverage_gaps(t, r, {"coverage": {"min_frames": 2, "max_gap": 1}})
    assert len(gaps) == 1                                  # frames 1-4 merge (one-frame hole); frame 7 alone is dropped
    g = gaps[0]
    assert (g["start_s"], g["end_s"], g["unreliable_frames"]) == (1.0, 4.0, 3)
    assert list(g["reasons"]) == ["lighting", "unfamiliar"]
    assert coverage_gaps(t, [[]] * len(t), CFG) == []
