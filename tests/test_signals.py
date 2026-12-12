import cv2
import numpy as np
import torch

from sa_roadnet.aggregation import build_tracks
from sa_roadnet.metrics import expected_calibration_error, priority_agreement, risk_coverage
from sa_roadnet.perception.detector import Detection
from sa_roadnet.selfmonitor import analyzers, proto_self
from sa_roadnet.selfmonitor.surprise import SurpriseModel


def test_proto_self_detects_dark_and_blur():
    rng = np.random.default_rng(0)
    sharp = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    dark = (sharp * 0.1).astype(np.uint8)
    blurry = cv2.GaussianBlur(sharp, (31, 31), 10)
    cfg = {"proto_self": {"brightness_low": 60, "brightness_high": 210, "blur_threshold": 100, "motion_threshold": 6}}
    assert proto_self.discretise(proto_self.measure(sharp), cfg) == {"Lighting": "Good", "Blur": "Sharp"}
    assert proto_self.discretise(proto_self.measure(dark), cfg)["Lighting"] == "Poor"
    assert proto_self.discretise(proto_self.measure(blurry), cfg)["Blur"] == "Blurry"
    shifted = np.roll(sharp, 20, axis=1)
    assert proto_self.measure(shifted, sharp).motion > 1.0


def test_eigencam_and_relevance():
    act = torch.zeros(16, 20, 20)
    act[:, 12:16, 8:12] = torch.rand(16, 1, 1) + 1          # one strong blob, lower half
    cam = analyzers.eigen_cam(act)
    assert cam.shape == (20, 20) and cam.max() == 1.0
    heat = analyzers.to_frame(cam, (640, 640), (480, 640))   # letterboxed 640x640 input
    assert heat.shape == (480, 640)
    box = [256, 304, 384, 432]       # blob cells 8-12 x 12-16 of 20, minus 80 px letterbox pad
    assert analyzers.on_road_relevance(heat, box, 0.35) > 0.4
    assert analyzers.on_road_relevance(heat, [10, 10, 60, 60], 0.35) < 0.1


def test_surprise_flags_outliers():
    rng = np.random.default_rng(0)
    m = SurpriseModel.fit(rng.normal(size=(500, 8)))
    assert m.score(np.zeros(8)) < m.threshold < m.score(np.full(8, 6.0))


def test_tracking_merges_consecutive_detections():
    def d(x):
        return Detection(box=[x, 300, x + 60, 340], cls=3, cls_name="D40", conf=0.6)
    frames = [[d(100)], [d(105)], [], [d(112)], [Detection([500, 50, 520, 60], 0, "D00", 0.3)]]
    tracks = build_tracks(frames, (480, 640), iou_thr=0.2, max_gap=2)
    assert len(tracks) == 2 and tracks[0].frames_seen == 3


def test_metrics():
    conf = np.array([0.9, 0.8, 0.3, 0.2])
    correct = np.array([1, 1, 0, 0])
    assert expected_calibration_error(conf, correct)[0] < 0.3
    rc = risk_coverage(conf, correct)
    assert rc["risk"][1] == 0 and rc["aurc"] < 0.5
    assert priority_agreement(["Low", "High", "Medium"], ["Low", "High", "Medium"]) == 1.0


def test_privacy_blurs_heads_and_plate_band():
    import torch as _t
    from types import SimpleNamespace
    from sa_roadnet.privacy import PrivacyFilter

    pf = PrivacyFilter.__new__(PrivacyFilter)
    pf.cfg = {"mode": "regions", "head_fraction": 0.35, "conf": 0.25}
    pf.device = "cpu"
    boxes = SimpleNamespace(xyxy=_t.tensor([[100., 100., 200., 400.], [300., 200., 600., 400.]]),
                            cls=_t.tensor([0., 2.]))                     # person, car
    pf.model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
    frame = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    regs = pf.regions(frame)
    assert regs[0][1] <= 100 and regs[0][3] <= 210                       # head band only
    assert regs[1][1] >= 300 and regs[1][0] > 300                        # lower-centre of car
    out, n = pf.apply(frame)
    assert n == 2 and not np.array_equal(out[100:200, 100:200], frame[100:200, 100:200])
    assert np.array_equal(out[300:400, 100:200], frame[300:400, 100:200])  # legs untouched
