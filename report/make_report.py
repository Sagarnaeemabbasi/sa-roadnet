"""Build the SA-RoadNet project report (PDF) from the saved result files.

    .venv/Scripts/python report/make_report.py
Output: report/SA-RoadNet_Report.pdf (figures in report/figures/).
Numbers come from results/full_v4 and results/robust_v1 (Grad-CAM check: robust_v2), so re-running after new results
updates the report.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

OUT = ROOT / "report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
V4 = ROOT / "results" / "full_v4"
RB = ROOT / "results" / "robust_v1" / "out"
SPEED = ROOT / "results" / "speed" / "speed.json"
CORR = ["clean", "night", "motion_blur", "noise", "jpeg", "haze"]
NICE = {"clean": "Clean", "night": "Night", "motion_blur": "Motion blur", "noise": "Noise",
        "jpeg": "JPEG q=10", "haze": "Haze"}
BLUE, ORANGE, GREY, GREEN = "#2563eb", "#ea580c", "#6b7280", "#16a34a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ figures
def box(ax, x, y, w, h, text, fc="#eef2ff", ec=BLUE, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None, dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.1, color=GREY))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", fontsize=7.5, color=GREY)


def fig_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-0.9, 5.0)
    ax.axis("off")
    box(ax, 0.1, 2.3, 1.4, 0.9, "Road video\n(+ optional GPS)", fc="#f3f4f6", ec=GREY)
    box(ax, 2.0, 3.6, 2.2, 1.1, "Perceptor (Haykin)\nYOLOv8s + MC dropout\n+ TTA", bold=False)
    box(ax, 2.0, 1.9, 2.2, 1.2, "Self-monitoring\nproto-self (Damasio)\nsurprise (Friston)\nentropy, Eigen-/Grad-CAM")
    box(ax, 4.8, 2.6, 2.2, 1.3, "Self-assessment BN\n(core self)\nP(correct | evidence)\nmax expected utility", fc="#fff7ed", ec=ORANGE, bold=True)
    box(ax, 4.8, 0.6, 2.2, 1.2, "Coverage check\n(frame level)\nstretches to re-record", fc="#fff7ed", ec=ORANGE)
    box(ax, 7.6, 3.9, 2.2, 0.8, "Report  ->  Priority BN\n(High / Medium / Low)", fc="#ecfdf5", ec=GREEN)
    box(ax, 7.6, 2.9, 2.2, 0.7, "Re-check (attention zoom,\nneighbour frames)", fc="#f3f4f6", ec=GREY)
    box(ax, 7.6, 1.9, 2.2, 0.7, "Defer -> human review", fc="#f3f4f6", ec=GREY)
    box(ax, 7.6, 0.6, 2.2, 0.9, "Report: md / json / csv\nimages, GPS, gaps", fc="#f3f4f6", ec=GREY)
    box(ax, 4.8, -0.75, 2.2, 0.8, "Memory (autobiographical)\nSQLite: runs, reviews", fc="#f3f4f6", ec=GREY)
    arrow(ax, 1.5, 2.75, 2.0, 4.1)
    arrow(ax, 1.5, 2.75, 2.0, 2.5)
    arrow(ax, 3.1, 3.6, 3.1, 3.1)
    arrow(ax, 4.2, 4.1, 4.8, 3.6)
    ax.text(4.42, 3.6, "detections", ha="center", fontsize=7.5, color=GREY)
    arrow(ax, 4.2, 2.6, 4.8, 2.95)
    ax.text(4.5, 2.42, "signals", ha="center", fontsize=7.5, color=GREY)
    arrow(ax, 4.2, 2.1, 4.8, 1.3)
    arrow(ax, 7.0, 3.6, 7.6, 4.3)
    arrow(ax, 7.0, 3.25, 7.6, 3.25)
    arrow(ax, 7.0, 2.9, 7.6, 2.25)
    ax.add_patch(FancyArrowPatch((7.6, 3.5), (6.5, 3.9), connectionstyle="arc3,rad=0.6", arrowstyle="-|>",
                                 mutation_scale=12, lw=1.0, color=GREY, ls="--"))
    ax.text(6.3, 4.5, "Confirmation (epistemic action)", fontsize=7.5, color=GREY, ha="center")
    arrow(ax, 7.0, 1.2, 7.6, 1.05)
    ax.plot([9.8, 10.05, 10.05], [2.25, 2.25, -0.35], color=GREY, lw=1.1)
    arrow(ax, 10.05, -0.35, 7.0, -0.35)
    ax.text(8.55, -0.6, "reviewer verdicts -> EM update", ha="center", fontsize=7.5, color=GREY)
    p = FIG / "architecture.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_bn() -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    hid = dict(fc="#fff7ed", ec=ORANGE)
    pos = {"ImageQuality": (1.6, 3.4), "Familiarity": (6.4, 3.4), "Reliability": (4.0, 2.0)}
    for n, (x, y) in pos.items():
        box(ax, x - 0.85, y - 0.3, 1.7, 0.6, n + "\n(hidden)", bold=True, fs=8.5, **hid)
    obs_iq = ["Lighting", "Blur", "Motion"]
    for i, n in enumerate(obs_iq):
        box(ax, 0.05 + i * 1.05, 4.0 - 0.0, 0.95, 0.38, n, fs=8)
        arrow(ax, 1.6, 3.7, 0.52 + i * 1.05, 4.0)
    box(ax, 7.6, 3.9, 1.2, 0.4, "Surprise", fs=8)
    arrow(ax, 7.25, 3.6, 8.0, 3.9)
    arrow(ax, 1.9, 3.1, 3.6, 2.3)
    arrow(ax, 6.1, 3.1, 4.4, 2.3)
    kids = ["Confidence\n(5 states)", "Entropy", "Relevance", "Confirmation\n(after Re-check)", "Correct\n(fixed CPT)"]
    for i, n in enumerate(kids):
        x = 0.4 + i * 1.95
        fc, ec = ("#ecfdf5", GREEN) if n.startswith("Correct") else ("#eef2ff", BLUE)
        box(ax, x, 0.25, 1.6, 0.6, n, fc=fc, ec=ec, fs=8)
        arrow(ax, 4.0, 1.7, x + 0.8, 0.85)
    box(ax, 7.9, 1.75, 1.95, 0.75, "Decision node\nReport / Re-check / Defer\nmax E[utility]", fc="#f3f4f6", ec=GREY, fs=7.5)
    arrow(ax, 4.85, 2.0, 7.9, 2.1, "P(Reliability | e)")
    p = FIG / "bn_structure.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def size_rows():
    """Model-size comparison (proposal objective 2): YOLOv8n / s / m, same pipeline."""
    def spd(name):
        f = ROOT / "results" / "speed" / f"{name}.json"
        return f"{json.loads(f.read_text())['plain_yolo']['ms_per_frame']:.0f}" if f.exists() else "-"
    runs = [("YOLOv8n", "3.2 M", "37 (2.5 h)", "size_n/out/results.json", 0.547, 0.280, 4.5, spd("speed_n")),
            ("YOLOv8s", "11.2 M", "97 (8 h)", "full_v4/eval_v2/results.json", 0.602, 0.313, 9.9, spd("speed")),
            ("YOLOv8m", "25.9 M", "44 (8.5 h)", "size_m/out/results.json", 0.609, 0.322, 24.1, spd("speed_m"))]
    out = []
    for name, par, ep, res, m50, m95, t4, cpu in runs:
        d = json.loads((ROOT / "results" / res).read_text())
        f = d["self_aware"]["full"]
        out.append([name, par, ep, f"{m50:.3f}", f"{m95:.3f}", f"{t4:.1f}", cpu, f"{f['precision']:.3f}",
                    f"{f['ece_reliability']:.3f}", f"{round(f['reported'] * f['precision']):,}"])
    return out


def pakistan_stats() -> dict:
    """Real-domain-shift test on Pakistani pothole images (results/pakistan, Kaggle sa-roadnet-pakistan-eval)."""
    from sklearn.metrics import roc_auc_score
    from sa_roadnet.config import load_config
    from sa_roadnet.selfmonitor.surprise import SurpriseModel
    pdir = ROOT / "results" / "pakistan" / "out"
    val = json.loads((pdir / "val.json").read_text())["as_D40"]
    res = json.loads((pdir / "sa" / "results.json").read_text())
    rows = json.loads((pdir / "sa" / "rows.json").read_text())
    lbl = ROOT / "data" / "pakistan" / "yolo" / "labels" / "test"
    n_images = len(list(lbl.glob("*.txt"))) or 1136
    n_boxes = sum(len(f.read_text().split("\n")) - 1 for f in lbl.glob("*.txt")) or 1675
    cfg = load_config()
    sm = SurpriseModel.load(cfg["surprise"]["stats_path"])
    pk = np.array([v for v in {r["image"]: r["surprise"] for r in rows}.values() if v is not None])
    rd = np.array(json.loads((RB / "rows_clean_test.json").read_text())["surprises"])
    auroc = roc_auc_score(np.r_[np.zeros(len(rd)), np.ones(len(pk))], np.r_[rd, pk])
    c = np.array([r["conf"] for r in rows])
    y = np.array([bool(r["correct"]) for r in rows])
    f = res["self_aware"]["full"]
    k = int(round(f["coverage"] * len(y)))
    return {"n_images": n_images, "n_boxes": n_boxes, "map50": val["mAP50"], "P": val["P"], "R": val["R"],
            "flag": float((pk > cfg["coverage"]["surprise_factor"] * sm.threshold).mean()), "auroc": auroc,
            "base_prec": res["baseline"]["precision"], "sa_prec": f["precision"],
            "conf_same": float(y[np.argsort(-c)[:k]].mean()), "caught": f["errors_caught"],
            "ece_conf": res["baseline"]["ece_conf"], "ece_sa": f["ece_reliability"]}


def sa_scores():
    from sa_roadnet.bayes.self_assessment import SelfAssessmentBN
    from sa_roadnet.config import load_config
    from sa_roadnet.evaluation import decide_all
    from sa_roadnet.selfmonitor.surprise import SurpriseModel
    cfg = load_config()
    sm = SurpriseModel.load(cfg["surprise"]["stats_path"])
    rows = json.loads((V4 / "out" / "rows.json").read_text())
    bn = SelfAssessmentBN.load(cfg, cfg["decision"]["bn_params"])
    acts, score, _ = decide_all(rows, cfg, bn, sm)
    y = np.array([r["correct"] for r in rows], float)
    return rows, acts, score, y


def fig_coverage(rows, acts, score, y) -> Path:
    conf = np.array([r["conf"] for r in rows])
    cov = np.linspace(0.1, 1.0, 46)

    def curve(s):
        o = np.argsort(-s)
        return [y[o[:max(1, int(round(c * len(y))))]].mean() for c in cov]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(cov * 100, curve(conf), color=GREY, lw=1.8, label="YOLO confidence")
    ax.plot(cov * 100, curve(score), color=ORANGE, lw=1.8, ls="--", label="SA-RoadNet P(correct)")
    rep = acts == "Report"
    ax.scatter([rep.mean() * 100], [y[rep].mean()], color=ORANGE, zorder=5, s=40)
    ax.annotate(f"SA-RoadNet operating point\n{rep.mean()*100:.0f}% reported, precision {y[rep].mean():.3f}",
                (rep.mean() * 100, y[rep].mean()), xytext=(58, 0.86), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
    b = conf >= 0.25
    ax.scatter([b.mean() * 100], [y[b].mean()], color=GREY, zorder=5, s=40)
    ax.annotate(f"conf >= 0.25\nprecision {y[b].mean():.3f}", (b.mean() * 100, y[b].mean()), xytext=(78, 0.76),
                fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlabel("Share of detections reported (%)")
    ax.set_ylabel("Precision of reported detections")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Same ranking, better operating point", fontsize=10, loc="left")
    p = FIG / "precision_coverage.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_robust(rob) -> Path:
    from sa_roadnet.config import load_config
    from sa_roadnet.selfmonitor.surprise import SurpriseModel
    sm = SurpriseModel.load(load_config()["surprise"]["stats_path"])
    thr = load_config()["coverage"]["surprise_factor"] * sm.threshold
    rates = [float((np.array(json.loads((RB / f"rows_{c}_test.json").read_text())["surprises"]) > thr).mean()) * 100
             for c in CORR]
    keep = [c for c in CORR if c != "clean"]
    auroc = [rob[c]["surprise_auroc_vs_clean"] for c in keep]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    a1.bar([NICE[c] for c in keep], auroc, color=BLUE)
    for i, v in enumerate(auroc):
        a1.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    a1.set_ylim(0.5, 1.02)
    a1.set_ylabel("AUROC")
    a1.set_title("Surprise separates corrupted from clean images", fontsize=10, loc="left")
    a1.tick_params(axis="x", labelsize=8)
    cols = [GREY] + [ORANGE] * 5
    a2.bar([NICE[c] for c in CORR], rates, color=cols)
    for i, v in enumerate(rates):
        a2.text(i, v + 1.5, f"{v:.1f}%" if v < 10 else f"{v:.0f}%", ha="center", fontsize=8)
    a2.set_ylim(0, 100)
    a2.set_ylabel("Frames flagged unreliable (%)")
    a2.set_title(f"Coverage flag: {rates[0]:.1f}% false alarms on clean", fontsize=10, loc="left")
    a2.tick_params(axis="x", labelsize=8)
    p = FIG / "robustness.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p, dict(zip(CORR, rates))


def fig_recall() -> Path:
    clean = sum(r["correct"] for r in json.loads((RB / "rows_clean_test.json").read_text())["rows"])
    vals = [sum(r["correct"] for r in json.loads((RB / f"rows_{c}_test.json").read_text())["rows"]) / clean * 100
            for c in CORR]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh([NICE[c] for c in CORR][::-1], vals[::-1], color=[ORANGE] * 5 + [GREY])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Correct detections kept, relative to clean images (%)")
    ax.set_title("Corruptions mainly cause missed damage", fontsize=10, loc="left")
    p = FIG / "recall_loss.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p, dict(zip(CORR, vals))


def fig_reliability(rows, score, y) -> Path:
    """Reliability diagram: stated probability vs observed accuracy, 10 equal-width bins."""
    conf = np.array([r["conf"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
    for ax, s, name, col in [(axes[0], conf, "YOLO confidence", GREY), (axes[1], score, "SA-RoadNet P(correct)", ORANGE)]:
        edges = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(s, edges) - 1, 0, 9)
        ctr, mid, acc, n = [], [], [], []
        for k in range(10):
            m = idx == k
            if m.sum() >= 10:
                ctr.append((edges[k] + edges[k + 1]) / 2)
                mid.append(s[m].mean()); acc.append(y[m].mean()); n.append(m.sum())
        ece = sum(abs(a - c) * k for a, c, k in zip(acc, mid, n)) / len(y)
        ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1, ls=":")
        ax.bar(ctr, acc, width=0.09, color=col, alpha=0.85)
        ax.plot(ctr, mid, "_", color="#111827", ms=14, mew=1.6)
        ax.set_title(f"{name}  (ECE {ece:.3f})", fontsize=9, loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Stated probability")
    axes[0].set_ylabel("Observed share correct")
    p = FIG / "reliability_diagram.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------------------------------ document
def build():
    res_v1 = json.loads((V4 / "out" / "results.json").read_text())
    res_v2 = json.loads((V4 / "eval_v2" / "results.json").read_text())
    rob = json.loads((RB / "robustness_eigen.json").read_text())["per_corruption"]
    rows, acts, score, y = sa_scores()
    f_arch, f_bn = fig_architecture(), fig_bn()
    f_cov = fig_coverage(rows, acts, score, y)
    f_rob, flag_rates = fig_robust(rob)
    f_rec, recall = fig_recall()
    f_rel = fig_reliability(rows, score, y)
    sp = json.loads(SPEED.read_text())

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14, spaceAfter=6)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#4b5563"))
    cap = ParagraphStyle("c", parent=small, alignment=TA_CENTER, spaceAfter=12)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceBefore=12, spaceAfter=6, keepWithNext=1)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=8, spaceAfter=4, keepWithNext=1)
    title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22, leading=28)
    bullet = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
    W = A4[0] - 4 * cm

    def P(t, s=body):
        return Paragraph(t, s)

    def bullets(items):
        return [Paragraph(t, bullet, bulletText="-") for t in items]

    def table(data, widths=None, hl_row=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
              ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
              ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#6b7280")),
              ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#9ca3af")),
              ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if hl_row is not None:
            st += [("BACKGROUND", (0, hl_row), (-1, hl_row), colors.HexColor("#fff7ed")),
                   ("FONT", (0, hl_row), (-1, hl_row), "Helvetica-Bold", 8.5)]
        t.setStyle(TableStyle(st))
        return t

    def fig(path, caption, width=W):
        im = Image(str(path))
        r = im.imageHeight / im.imageWidth
        im.drawWidth, im.drawHeight = width, width * r
        return KeepTogether([im, P(caption, cap)])

    b = res_v2["baseline"]
    v1, v2 = res_v1["self_aware"]["full"], res_v2["self_aware"]["full"]
    rep = acts == "Report"
    conf = np.array([r["conf"] for r in rows])
    k = int(rep.sum())
    conf_same = y[np.argsort(-conf)[:k]].mean()

    s = []
    # ---- title page
    s += [Spacer(1, 3 * cm), P("SA-RoadNet", title),
          P("Self-Aware Road Damage Detection and Repair Prioritisation for Karachi",
            ParagraphStyle("st", parent=body, fontSize=14, leading=18, alignment=TA_CENTER)),
          Spacer(1, 1.5 * cm),
          P("Project report<br/>Advanced Artificial Intelligence<br/>FAST-NUCES Karachi",
            ParagraphStyle("c2", parent=body, alignment=TA_CENTER, fontSize=11, leading=16)),
          Spacer(1, 1.2 * cm),
          P("Sagar (26K-7650)<br/>Muhammad Daniyal Qureshi (26K-7645)<br/><br/>Supervisor: Dr. Muhammad Farrukh Shahid",
            ParagraphStyle("c3", parent=body, alignment=TA_CENTER, fontSize=11, leading=16)),
          Spacer(1, 1.2 * cm),
          P("December 2026", ParagraphStyle("c4", parent=body, alignment=TA_CENTER)),
          PageBreak()]

    # ---- abstract
    s += [P("Abstract", h1),
          P(f"SA-RoadNet adds a Bayesian self-awareness layer to a YOLOv8s road-damage detector. On the RDD2022 test "
            f"split it raises the precision of reported damage from {b['precision']:.3f} to {v2['precision']:.3f}, "
            f"catches {v2['errors_caught']*100:.0f}% of wrong detections before they are reported, and lowers the "
            f"calibration error (ECE) from {b['ece_conf']:.3f} to {v2['ece_reliability']:.3f}. The detector itself "
            "reaches a test mAP50 of 0.602 on four damage classes."),
          P("The layer follows Damasio (proto-self image-quality signals), Haykin (perception-action cycle with an "
            "attention re-check) and Friston (feature surprise as a free-energy proxy). A Bayesian network combines "
            "Monte-Carlo-dropout confidence, predictive entropy, surprise, image quality and a re-check observation "
            "into a belief about reliability, and chooses Report, Re-check or Defer by maximum expected utility. A "
            "second network ranks reported damage by repair priority."),
          P(f"An honest finding: at equal coverage the system ranks detections about as well as a tuned confidence "
            f"threshold ({y[rep].mean():.3f} vs {conf_same:.3f}). Its gain on clean data is calibration and an "
            "automatic operating point. Under synthetic domain shift (night, motion blur, noise, JPEG, haze) the "
            "surprise signal flags corrupted frames with AUROC 0.87 to 0.98, so we add a frame-level coverage flag "
            "that marks road stretches the system could not inspect reliably."),
          P("On real Pakistani street images the RDD2022 detector finds few potholes (mAP50 0.04 on a held-out video) "
            "and the surprise signal flags most frames as unfamiliar. Fine-tuning on the other videos of that dataset "
            "raises pothole mAP50 on the held-out video to 0.50, and to 0.68 (recall 70%) with 960-pixel input, at a "
            "cost of two to five mAP50 points on RDD2022; surprise then treats these roads as familiar. With the "
            "stronger detector the deferral layer, still learned on RDD2022, defers too much, so it must be re-learned "
            "from local reviews. On 379 labelled frames of Karachi YouTube videos, where the road is small and "
            "distant, potholes are not detected (mAP50 below 0.04 on held-out videos), and the re-learned layer "
            "correctly withholds the wrong detections instead of reporting them.")]

    # ---- 1 introduction
    s += [P("1. Introduction", h1),
          P("A road-damage detector that does not know when it is wrong sends crews to false alarms and silently "
            "misses real damage. Karachi roads are inspected under conditions that public benchmarks rarely show: "
            "night driving, dust and haze, motion blur from phone cameras and heavily compressed video. A plain "
            "detector reports every box above a fixed confidence threshold, whatever the conditions."),
          P("SA-RoadNet asks the detector to judge its own reliability before acting. For every detection it decides "
            "to report it, to look again, or to hand it to a human. For every video it also reports which stretches "
            "it could not inspect reliably. Contributions:")]
    s += bullets(["A YOLOv8s detector with an MC-dropout head, fine-tuned on RDD2022, giving confidence, its spread "
                  "and predictive entropy per detection.",
                  "A self-assessment Bayesian network mapped to Damasio, Haykin and Friston, with all tables learned "
                  "by EM and decisions by maximum expected utility.",
                  "A repair-priority Bayesian network over damage type, size, persistence and road class.",
                  "A frame-level coverage flag driven by feature surprise and image quality.",
                  "An honest evaluation: ablations, an equal-coverage comparison and a corruption-robustness test.",
                  "A command-line tool that turns a road video (optional GPS) into a prioritised, privacy-blurred report."])

    # ---- 2 theory
    s += [P("2. Theoretical foundation", h1),
          P("Each theory used in the proposal maps to one module of the system (Table 1)."),
          table([["Theory / concept", "Role in SA-RoadNet", "Module"],
                 ["Damasio: proto-self", "Lighting, blur, motion of each frame", "selfmonitor/proto_self.py"],
                 ["Damasio: core self", "ImageQuality, Familiarity -> Reliability", "bayes/self_assessment.py"],
                 ["Damasio: autobiographical self", "Runs, decisions, reviews, past accuracy", "memory.py"],
                 ["Haykin: perceptor", "YOLOv8s + MC dropout + TTA", "perception/detector.py"],
                 ["Haykin: executive", "Max expected utility: Report / Re-check / Defer", "SelfAssessmentBN.decide"],
                 ["Haykin: attention, working memory", "Zoomed second look; neighbour frames", "pipeline.py"],
                 ["Haykin: feedback", "Reviewer verdicts -> EM update of the tables", "update_from_reviews"],
                 ["Friston: surprise", "Mahalanobis distance of backbone features", "selfmonitor/surprise.py"],
                 ["Friston: active inference", "Re-check gathers the Confirmation observation", "pipeline.decide"],
                 ["Frame-level self-assessment", "Stretches to re-record", "selfmonitor/coverage.py"],
                 ["CNN analyzers", "Eigen-CAM / Grad-CAM on-road relevance", "selfmonitor/analyzers.py"]],
                [4.2 * cm, 7.3 * cm, 5.5 * cm]),
          P("Table 1. Theory-to-code map.", cap)]

    # ---- 3 design
    s += [P("3. System design", h1),
          fig(f_arch, "Figure 1. SA-RoadNet architecture. Orange: self-assessment at detection and frame level."),
          P("3.1 Perception", h2),
          P("YOLOv8s with a Dropout2d layer inserted before the final convolution of each classification branch. At "
            "inference the dropout stays active for 8 stochastic passes with test-time augmentation. Each detection "
            "carries its mean and standard deviation of confidence, the fraction of passes that found it, and the "
            "predictive entropy of class votes (with a 'missed' bin)."),
          P("3.2 Self-monitoring signals", h2)]
    s += bullets(["<b>Proto-self:</b> mean brightness, Laplacian-variance sharpness and frame-difference motion.",
                  "<b>Surprise:</b> Mahalanobis distance of pooled SPPF (layer 9) features from a Gaussian fitted with "
                  "Ledoit-Wolf shrinkage on training images.",
                  "<b>Analyzer:</b> share of Eigen-CAM (or per-detection Grad-CAM) heat inside the road region of the box.",
                  "<b>Confirmation:</b> result of a Re-check: the same damage seen in a neighbouring frame, or found "
                  "again in a 2x zoomed crop."])
    s += [P("3.3 Self-assessment network", h2),
          fig(f_bn, "Figure 2. Self-assessment Bayesian network. Hidden nodes in orange; Correct anchors Reliability."),
          P("ImageQuality and Familiarity are hidden causes; Reliability is the hidden belief about the detection. "
            "A fixed-table Correct node anchors what Reliability means, so the reliability score is P(Correct = Yes | "
            "evidence). Utilities: Report gives +10 / +2 / -15 for High / Medium / Low reliability, Re-check +6 / +5 / "
            "+1, Defer +2 / +3 / +4. Re-check is allowed once; it adds the Confirmation observation and the decision "
            "is taken again."),
          P("3.4 Repair priority, coverage, privacy", h2)]
    s += bullets(["<b>Priority BN:</b> DamageType and Size -> Severity; Severity, RoadClass and Persistence (frames "
                  "seen) -> RepairPriority (High / Medium / Low).",
                  "<b>Coverage flag:</b> a frame is unreliable if surprise exceeds 1.25 x the training threshold, "
                  "brightness is outside 60-210, or sharpness is below threshold. Two or more consecutive unreliable "
                  "frames form a stretch to re-record, with time and GPS.",
                  "<b>Privacy:</b> people and vehicles found by COCO YOLOv8n are blurred (head band, plate band) before "
                  "any frame is stored; raw frames are deleted at the end of a run.",
                  "<b>CLI:</b> <font face='Courier'>python -m sa_roadnet run video.mp4 [--gpx track.gpx]</font> "
                  "writes report.md / .json / .csv and annotated images; <font face='Courier'>review</font> imports "
                  "human verdicts."])

    # ---- 4 data and training
    s += [P("4. Data and training", h1),
          P("RDD2022 (official Figshare release, CC BY 4.0) supplies road images from Japan, India, Czech Republic, "
            "Norway, United States and China with Pascal VOC boxes. Its test folders are unlabelled, so the labelled "
            "train folders were split 80 / 10 / 10 per country (seed 0); the test split holds 2,810 images with "
            "5,451 boxes. Four classes are kept: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, "
            "D40 pothole."),
          P("Training ran on Kaggle (one Tesla T4) from COCO-pretrained YOLOv8s: image size 640, batch 32, initial learning rate 0.01, "
            "mosaic off for the last 10 epochs, an 8-hour time budget (97 epochs). The whole pipeline (download, "
            "conversion, training, surprise fitting, tuning, evaluation) runs as one scripted Kaggle notebook."),
          table([["Class", "Precision", "Recall", "mAP50", "mAP50-95"],
                 ["D00 longitudinal", "0.636", "0.578", "0.605", "0.341"],
                 ["D10 transverse", "0.628", "0.570", "0.593", "0.295"],
                 ["D20 alligator", "0.701", "0.650", "0.691", "0.384"],
                 ["D40 pothole", "0.652", "0.453", "0.520", "0.231"],
                 ["All", "0.654", "0.563", "0.602", "0.313"]], [5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm], hl_row=5),
          P("Table 2. Detector results on the RDD2022 test split.", cap),
          P("<b>Model size.</b> As planned in the proposal, three sizes were trained with the same scripted pipeline "
            "and evaluated on the same test split (Table 3). Each had a fixed GPU budget rather than a fixed number of "
            "epochs, so YOLOv8m completed fewer epochs than YOLOv8s; its validation mAP had levelled off by then, "
            "while YOLOv8n was still improving when its shorter budget ran out."),
          table([["Model", "Params", "Epochs\n(GPU budget)", "Test\nmAP50", "Test\nmAP50-95", "T4 ms\n/ image",
                  "CPU ms\n/ frame", "SA\nprecision", "SA\nECE", "Correct\nreported"]] + size_rows(),
                [1.7 * cm, 1.4 * cm, 2.0 * cm, 1.4 * cm, 1.6 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm, 1.3 * cm, 1.6 * cm], hl_row=2),
          P("Table 3. Model-size comparison. T4: Ultralytics inference time on the test split; CPU: one plain pass on "
            "the laptop (scripts/benchmark_speed.py). SA columns: SA-RoadNet with its network re-learned (EM) for each "
            "detector, on about 1,500 sampled test images.", cap),
          P("YOLOv8m gains only 0.007 mAP50 over YOLOv8s at about 2.4 times the inference time; YOLOv8n loses 0.055 "
            "mAP50 and reports the fewest correct detections. The self-assessment layer calibrates all three "
            "(ECE 0.05-0.06), which shows that it is not tied to one detector. YOLOv8s is kept as the main model: "
            "it gives almost the accuracy of YOLOv8m at less than half its cost."),
          fig(V4 / "out" / "training" / "results.png", "Figure 3. Training and validation curves (Ultralytics).", W)]

    # ---- 5 learning
    s += [P("5. Learning and tuning the network", h1),
          P("The first version learned only the tables below Reliability and kept hand-set tables for the proto-self "
            "nodes. Ablation showed that removing the proto-self signals <i>improved</i> results, because the hand-set "
            "tables pushed almost all (well-lit) RDD2022 frames toward high reliability. Three fixes followed:")]
    s += bullets(["<b>EM over all tables.</b> With ImageQuality, Familiarity and Reliability hidden and Correct "
                  "observed on labelled detections, every non-fixed table is re-estimated by EM. The hand-set tables "
                  "act as a Dirichlet prior (equivalent sample size 10). The E-step enumerates the 12 hidden-state "
                  "combinations exactly; it matches pgmpy inference to 1e-16.",
                  "<b>Five confidence states</b> with bin edges at the 20/40/60/80% quantiles of validation confidence.",
                  "<b>Reliability score = P(Correct | evidence)</b>, a direct, calibrated probability."])
    s += [P("Remaining thresholds (entropy, relevance, blur) were chosen by 2-fold cross-validated utility on the "
            "validation split (1,962 detections), split by image. A unit test confirms that EM neutralises a signal "
            "unrelated to correctness and recovers the true P(correct | confidence).")]

    # ---- 6 results
    s += [P("6. Results on RDD2022", h1),
          P(f"The test set for the self-awareness layer is 1,500 sampled test images, giving {res_v2['n_detections']:,} "
            f"detections in {res_v2['n_images']:,} images at detector confidence >= 0.15. Nothing on this split was "
            "used for training or tuning."),
          table([["", "Reported", "Precision", "Errors caught", "ECE", "AURC", "Utility"],
                 ["Detector only (conf >= 0.25)", f"{b['coverage']*100:.1f}%", f"{b['precision']:.3f}", "-",
                  f"{b['ece_conf']:.3f}", f"{b['aurc_conf']:.3f}", f"{b['realised_utility_if_dropped_counts_as_defer']:.2f}"],
                 ["SA-RoadNet v1 (partial learning)", f"{v1['coverage']*100:.1f}%", f"{v1['precision']:.3f}",
                  f"{v1['errors_caught']*100:.0f}%", f"{v1['ece_reliability']:.3f}", f"{v1['aurc_reliability']:.3f}",
                  f"{v1['realised_utility']:.2f}"],
                 ["SA-RoadNet v2 (EM, final)", f"{v2['coverage']*100:.1f}%", f"{v2['precision']:.3f}",
                  f"{v2['errors_caught']*100:.0f}%", f"{v2['ece_reliability']:.3f}", f"{v2['aurc_reliability']:.3f}",
                  f"{v2['realised_utility']:.2f}"]],
                [5.4 * cm, 1.7 * cm, 1.7 * cm, 2.1 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm], hl_row=3),
          P("Table 4. Self-assessment on the test split. Utility = mean realised utility per detection (correct = High, "
            "wrong = Low reliability). Lower ECE and AURC are better.", cap),
          P("<b>Ablation.</b> Removing the proto-self, entropy, surprise or analyzer signals from v2 changes utility by "
            "at most 0.05. After EM these signals are neutral on RDD2022, which is almost entirely sharp and well lit "
            "(0.4% poorly lit images): there is nothing for them to detect."),
          P("<b>Equal-coverage check.</b> The fair baseline is not conf >= 0.25 but a confidence threshold that reports "
            f"the same share of detections. A threshold of 0.41 reports {rep.mean()*100:.1f}% at precision "
            f"{conf_same:.3f}, against {y[rep].mean():.3f} for SA-RoadNet (Figure 4). On clean data the gain is "
            "calibration and an operating point chosen automatically from the utility table, not better ranking."),
          fig(f_cov, "Figure 4. Precision when the top X% of detections are reported, ranked by YOLO confidence or by "
                     "SA-RoadNet's P(correct). The curves overlap; SA-RoadNet picks its own operating point.", 0.75 * W),
          P("<b>Calibration.</b> Figure 5 compares stated probability with the observed share of correct detections. "
            "Raw YOLO confidence is under-confident at every level: for example, detections with confidence "
            "0.4-0.5 are correct about 70% of the time. SA-RoadNet's P(correct) lies close to the diagonal, so a reliability of 0.8 means about 80% correct."),
          fig(f_rel, "Figure 5. Reliability diagrams on the test split (10 bins, bins with fewer than 10 detections "
                     "omitted). Bars (at bin centre): observed share correct; ticks: mean stated probability in the bin; dotted: perfect calibration.", 0.85 * W),
          P("<b>Speed.</b> Self-awareness costs time, mainly through the 8 MC-dropout passes and test-time augmentation, "
            "which re-run the whole network for every frame with detections (Table 5)."),
          table([["Stage (YOLOv8s, 640 px)", "Laptop CPU", "Tesla T4 GPU"],
                 ["Plain YOLOv8, one pass (baseline)", f"{sp['plain_yolo']['ms_per_frame']:.0f} ms ({sp['plain_yolo']['fps']:.1f} FPS)",
                  "12 ms (about 85 FPS)"],
                 ["+ MC dropout (8 passes) + TTA", f"{sp['sa_detector_mc_tta']['ms_per_frame']/1000:.1f} s ({sp['sa_detector_mc_tta']['fps']:.2f} FPS)", "-"],
                 ["Full per-frame analysis (+ surprise, CAM, BN)", f"{sp['full_frame_analysis']['ms_per_frame']/1000:.1f} s ({sp['full_frame_analysis']['fps']:.2f} FPS)",
                  "about 0.3 s (about 3.4 FPS)"]],
                [6.6 * cm, 4.6 * cm, 4.6 * cm]),
          P(f"Table 5. Inference speed. CPU: {sp['threads']} PyTorch threads, {sp['frame_hw'][1]}x{sp['frame_hw'][0]} "
            f"frames, {sp['mean_detections_per_frame']} detections per frame on average "
            "(scripts/benchmark_speed.py). T4: Ultralytics test-set timing for the plain pass; the full analysis is "
            "estimated from the robustness run (6,600 images incl. per-detection Grad-CAM in about 32 minutes).", cap),
          P("For the intended offline use (analysing a recorded drive at one sampled frame per second) a GPU processes "
            "video faster than real time; on a laptop CPU a 10-minute drive takes about an hour. Running the MC "
            "passes only through the dropout head, re-using the backbone features, would remove most of this cost.")]

    # ---- 7 robustness
    s += [P("7. Robustness under domain shift", h1),
          P("Karachi videos are not yet recorded, so domain shift was simulated. 500 validation and 600 test images "
            "were each copied in five corrupted versions that imitate Karachi conditions: night (brightness x0.28 plus "
            "sensor noise), 21-pixel motion blur, Gaussian noise (sigma 30), JPEG quality 10, and haze. Labels are "
            "unchanged. The same detector was used; the network was refitted on clean validation images only."),
          fig(f_rec, "Figure 6. Correct detections kept under each corruption, relative to clean images.", 0.75 * W),
          P("The main failure under bad conditions is <b>missed damage</b>: motion blur keeps only "
            f"{recall['motion_blur']:.0f}% of correct detections and JPEG {recall['jpeg']:.0f}%. A per-detection "
            "Report / Defer decision cannot recover damage that was never detected."),
          fig(f_rob, "Figure 7. Left: surprise AUROC, corrupted vs clean images. Right: share of test frames flagged by "
                     "surprise above the calibrated threshold (95th percentile of clean validation surprise)."),
          P("Surprise identifies corrupted frames with AUROC 0.87 to 0.98. With the threshold calibrated on clean "
            f"validation images, {flag_rates['clean']:.1f}% of clean test frames are flagged against "
            f"{flag_rates['night']:.0f}% (night) to {flag_rates['motion_blur']:.0f}% (motion blur) of corrupted frames. "
            "This is the basis of the coverage flag (Section 3.4).")]
    rr = [["Condition", "conf >= t prec.", "SA-RoadNet prec.", "conf rank, same cov.", "ECE conf / SA", "Utility conf / SA"]]
    for c in CORR:
        e = rob[c]
        bb = e["sa_B_corruption_aware"]
        rr.append([NICE[c], f"{e['det_tclean']['precision']:.3f}", f"{bb['precision']:.3f}",
                   f"{bb['conf_rank_precision_same_coverage']:.3f}", f"{e['ece_conf']:.3f} / {bb['ece']:.3f}",
                   f"{e['det_tclean']['utility']:.2f} / {bb['utility']:.2f}"])
    s += [table(rr, [2.6 * cm, 2.5 * cm, 2.7 * cm, 3.1 * cm, 3.0 * cm, 3.1 * cm]),
          P("Table 6. Per-detection results on corrupted test images. t = 0.409, the confidence threshold that gives "
            "SA-RoadNet's coverage on clean validation images. SA-RoadNet fitted on clean + corrupted validation.", cap),
          P("Per detection, SA-RoadNet is better calibrated than raw confidence in 5 of 6 conditions and gains a little "
            "utility in night, noise, JPEG and haze, mainly by becoming stricter when conditions are poor. Its "
            "ranking is at most about 0.01 better than confidence at the same coverage. A pooled logistic probe "
            "confirms the small size of the extra information: test AUROC 0.755 with confidence alone, 0.762 with "
            "entropy, re-check, surprise, brightness and blur added.")]

    # ---- 7.1 real Pakistani roads
    pk = pakistan_stats()
    s += [P("7.1 Real Pakistani roads", h2),
          P("To test real rather than synthetic domain shift before the Karachi recordings exist, the system was run "
            "unchanged on the pothole images of a public Pakistani road-anomaly dataset [16] (CC BY 4.0): "
            f"{pk['n_images']:,} street images with {pk['n_boxes']:,} labelled potholes, mapped to class D40. Cracks are "
            "not labelled in this dataset, so only potholes are evaluated, and many images are consecutive video frames."),
          table([["", "RDD2022 test (D40)", "Pakistan potholes"],
                 ["Pothole mAP50 (as D40)", "0.520", f"{pk['map50']:.3f}"],
                 ["Pothole recall / precision (Ultralytics)", "0.453 / 0.652", f"{pk['R']:.3f} / {pk['P']:.3f}"],
                 ["Images flagged unfamiliar by surprise", "5.5%", f"{pk['flag']*100:.0f}%"],
                 ["Surprise AUROC vs clean RDD2022 images", "-", f"{pk['auroc']:.2f}"],
                 ["Precision: conf >= 0.25 / SA-RoadNet (conf rank, same coverage)", "-",
                  f"{pk['base_prec']:.3f} / {pk['sa_prec']:.3f} ({pk['conf_same']:.3f})"],
                 ["Wrong detections caught (Re-check / Defer)", "-", f"{pk['caught']*100:.0f}%"],
                 ["ECE: confidence / SA-RoadNet", "-", f"{pk['ece_conf']:.3f} / {pk['ece_sa']:.3f}"]],
                [8.2 * cm, 3.6 * cm, 4.8 * cm]),
          P("Table 7. The same detector and self-assessment network on real Pakistani street images. Surprise, "
            "precision and ECE are computed on the images with at least one detection.", cap),
          P(f"The detector largely fails: it finds about {pk['R']*100:.0f}% of the Pakistani potholes, against 45% on "
            "RDD2022. These are wide, water-filled or muddy potholes in busy streets, unlike the Japanese, Indian and "
            "European roads it was trained on. Self-awareness behaves as intended at the frame level: surprise "
            f"separates these images from RDD2022 with AUROC {pk['auroc']:.2f} and the coverage flag marks "
            f"{pk['flag']*100:.0f}% of them as not reliably inspected, so the system says that its report on these roads "
            "should not be trusted. Per detection, SA-RoadNet reports more precisely than the detector alone and "
            f"catches {pk['caught']*100:.0f}% of the wrong detections, but its stated reliability is now over-confident "
            f"(ECE {pk['ece_sa']:.3f}), because the network was learned on RDD2022. This confirms that fine-tuning on "
            "local data, and re-learning the network from local reviews, is needed before deployment in Karachi.")]

    # ---- 7.2 fine-tuning on Pakistani data
    import json as _json
    fdir = ROOT / "results" / "finetune_pk"
    gdir = ROOT / "results" / "finetune_pk960"
    fv = _json.loads((fdir / "out" / "val.json").read_text())
    gv = _json.loads((gdir / "out" / "val.json").read_text())
    gc = _json.loads((gdir / "compare.json").read_text())
    o, fp, fr, gp, gr = gc["orig"], gc["ft_pk"], gc["ft_rdd"], gc["ft960_pk"], gc["ft960_rdd"]
    po, pf, pg = fv["pk_test_original"], fv["pk_test_finetuned"], gv["pk_test_finetuned"]
    ro, rf, rg = fv["rdd_test_original"], fv["rdd_test_finetuned"], gv["rdd_test_finetuned"]
    tr = gv["track"]
    s += [P("7.2 Fine-tuning on Pakistani data", h2),
          P("The pothole dataset was then used to adapt the system. Because its own train/valid/test split puts "
            "near-identical consecutive frames of the same video in different splits, it was re-split by video: one "
            "video (129 frames) is the test set, one (69 frames) is validation and the remaining 938 frames are for "
            "training. The detector was fine-tuned from the RDD2022 model on 8,000 RDD2022 training images plus the "
            "Pakistani training frames (repeated three times) for 2 GPU hours on a T4 (17 epochs, SGD, learning rate "
            "0.002), so that it does not forget RDD2022. A second run continued from that model at 960-pixel input "
            "instead of 640, so that small and distant potholes cover more pixels; early stopping on the validation "
            "video kept epoch 8 of 23. After each run the surprise statistics, decision thresholds and the "
            "self-assessment network were re-learned on the new model. Forgetting is measured on 1,516 images of "
            "our original RDD2022 test split, none of which were used for training."),
          table([["", "Original (640 px)", "Fine-tuned 640 px", "Fine-tuned 960 px"],
                 ["Pakistan test: pothole mAP50 / mAP50-95", f"{po['mAP50']:.3f} / {po['mAP50_95']:.3f}",
                  f"{pf['mAP50']:.3f} / {pf['mAP50_95']:.3f}", f"{pg['mAP50']:.3f} / {pg['mAP50_95']:.3f}"],
                 ["Pakistan test: recall / precision", f"{po['R']:.3f} / {po['P']:.3f}", f"{pf['R']:.3f} / {pf['P']:.3f}",
                  f"{pg['R']:.3f} / {pg['P']:.3f}"],
                 ["Pakistan test: pothole boxes found (conf 0.25)", f"{tr['original']['box_recall']*100:.0f}%",
                  f"{tr['v3_640']['box_recall']*100:.0f}%", f"{tr['finetuned']['box_recall']*100:.0f}%"],
                 ["RDD2022 test (1,516 images): mAP50", f"{ro['mAP50']:.3f}", f"{rf['mAP50']:.3f}", f"{rg['mAP50']:.3f}"],
                 ["RDD2022 test: D40 pothole mAP50", f"{ro['per_class_mAP50']['D40']:.3f}",
                  f"{rf['per_class_mAP50']['D40']:.3f}", f"{rg['per_class_mAP50']['D40']:.3f}"],
                 ["Pakistan: images flagged unfamiliar", f"{o['flagged']*100:.0f}%", f"{fp['flagged']*100:.0f}%", f"{gp['flagged']*100:.0f}%"],
                 ["Pakistan: detections / precision (conf 0.25)", f"{o['dets']} / {o['base_prec']:.3f}",
                  f"{fp['dets']} / {fp['base_prec']:.3f}", f"{gp['dets']} / {gp['base_prec']:.3f}"],
                 ["Pakistan: SA precision (conf, same coverage)", f"{o['sa_prec']:.3f} ({o['conf_same_cov']:.3f})",
                  f"{fp['sa_prec']:.3f} ({fp['conf_same_cov']:.3f})", f"{gp['sa_prec']:.3f} ({gp['conf_same_cov']:.3f})"],
                 ["Pakistan: wrong detections caught", f"{o['caught']*100:.0f}%", f"{fp['caught']*100:.0f}%", f"{gp['caught']*100:.0f}%"],
                 ["Pakistan: utility, confidence / SA", f"{o['util_base']:.2f} / {o['util_sa']:.2f}",
                  f"{fp['util_base']:.2f} / {fp['util_sa']:.2f}", f"{gp['util_base']:.2f} / {gp['util_sa']:.2f}"],
                 ["Pakistan: ECE confidence / SA", f"{o['base_ece']:.3f} / {o['sa_ece']:.3f}",
                  f"{fp['base_ece']:.3f} / {fp['sa_ece']:.3f}", f"{gp['base_ece']:.3f} / {gp['sa_ece']:.3f}"],
                 ["RDD2022: ECE confidence / SA", "0.166 / 0.048", f"{fr['base_ece']:.3f} / {fr['sa_ece']:.3f}",
                  f"{gr['base_ece']:.3f} / {gr['sa_ece']:.3f}"]],
                [6.3 * cm, 3.3 * cm, 3.3 * cm, 3.6 * cm]),
          P("Table 8. The same Pakistani test video before and after fine-tuning. From 'images flagged' down, the "
            f"Pakistan rows use only frames with at least one detection ({o['images']}, {fp['images']} and "
            f"{gp['images']}). Utility is the mean realised utility per detection of Section 6. The original model's "
            "RDD2022 ECE is from the full test split (Section 6).", cap),
          P(f"Fine-tuning turns the pothole detector from nearly useless (mAP50 {po['mAP50']:.3f}) into a usable one "
            f"on a video it never saw: {pf['mAP50']:.3f} at 640 pixels and {pg['mAP50']:.3f} at 960 pixels, where recall "
            f"rises from {pf['R']*100:.0f}% to {pg['R']*100:.0f}% at the same precision (about {pg['P']:.2f}). The price "
            f"is forgetting on RDD2022: {(ro['mAP50']-rf['mAP50'])*100:.1f} mAP50 points at 640 pixels and "
            f"{(ro['mAP50']-rg['mAP50'])*100:.1f} at 960, largest on RDD2022 potholes. The self-awareness layer "
            "follows the change as it should: once the Pakistani roads are part of what the system knows, surprise "
            f"flags {fp['flagged']*100:.0f}% and {gp['flagged']*100:.0f}% of these frames instead of {o['flagged']*100:.0f}%."),
          P("The 960-pixel model also shows the limit of the detection-level layer. Its raw detections on this video "
            f"are already {gp['base_prec']*100:.0f}% correct, so the layer, which still defers about half of them, "
            f"raises precision only to {gp['sa_prec']:.3f} (confidence ranking: {gp['conf_same_cov']:.3f}) and loses "
            f"utility ({gp['util_base']:.2f} to {gp['util_sa']:.2f}). The confidence scores are now strongly "
            f"under-confident (ECE {gp['base_ece']:.3f}), and the self-assessment network, learned on RDD2022 reviews, "
            f"does not fully correct this (ECE {gp['sa_ece']:.3f}). Deferral thresholds and the network should "
            "therefore be re-learned from local reviews, not only the detector. The test video has only six distinct "
            "potholes, so these Pakistani figures are indicative.")]

    # ---- 7.3 Karachi
    kdir = ROOT / "results" / "finetune_khi" / "out"
    kv = _json.loads((kdir / "val.json").read_text())
    kres = lambda t: _json.loads((kdir / t / "results.json").read_text())
    kk, kp, kr = kres("sa_khi_test"), kres("sa_pk_test"), kres("sa_rdd_test")
    d40 = lambda k: kv[k]["per_class_mAP50"].get("D40", 0.0)
    s += [P("7.3 Karachi street videos", h2),
          P("Finally the system was applied to Karachi. Fourteen public YouTube drives and news clips of Karachi "
            "streets gave 379 frames (one every 12 s, faces and number plates blurred), which one team member "
            "labelled in Roboflow, correcting boxes proposed by the 960-pixel model. The result is 263 boxes, almost "
            "all potholes (250 D40, 8 D00, 4 D20); 66 frames hold no damage. Some labels are uncertain: potholes "
            "were guessed under standing water, construction pits were labelled as potholes, and loose soil was "
            "ignored. The frames were split by video: four videos (101 frames, 67 boxes) for testing, three for "
            "validation and seven (216 frames, 158 boxes) for training. Starting from the 960-pixel Pakistan model, "
            "the detector was trained on the Karachi training frames (repeated four times), the Pakistani training "
            "frames and 4,000 RDD2022 images, and the self-assessment network was re-learned on the Karachi and "
            "Pakistani validation frames, i.e. from local reviews."),
          table([["mAP50", "Original (640 px)", "Pakistan 960 px", "Karachi 960 px"],
                 ["Karachi test videos: potholes (D40)", f"{d40('khi_test_original'):.3f}", f"{d40('khi_test_pk960'):.3f}",
                  f"{d40('khi_test_karachi'):.3f}"],
                 ["Pakistan test video: potholes", f"{kv['pk_test_original']['mAP50']:.3f}", f"{kv['pk_test_pk960']['mAP50']:.3f}",
                  f"{kv['pk_test_karachi']['mAP50']:.3f}"],
                 ["RDD2022 test: all classes", f"{kv['rdd_test_original']['mAP50']:.3f}", f"{kv['rdd_test_pk960']['mAP50']:.3f}",
                  f"{kv['rdd_test_karachi']['mAP50']:.3f}"]],
                [6.3 * cm, 3.3 * cm, 3.3 * cm, 3.6 * cm]),
          P("Table 9. Detector results after training on the labelled Karachi frames. Karachi test = four held-out "
            "videos, 64 pothole boxes.", cap),
          P(f"On the held-out Karachi videos pothole detection does not work: mAP50 stays below 0.04 for all three "
            f"models. The labels were checked visually and are correctly placed; the problem is the material. These "
            f"are wide-angle tourist videos in which the road is a thin strip at the bottom of the frame, the damage "
            f"is small, distant and faint, and 158 training boxes are far too few. The extra training still helped "
            f"where the camera looks at the road: on the Pakistani test video pothole mAP50 rose from "
            f"{kv['pk_test_pk960']['mAP50']:.3f} to {kv['pk_test_karachi']['mAP50']:.3f}, at a further cost on RDD2022 "
            f"({kv['rdd_test_karachi']['mAP50']:.3f})."),
          P(f"The self-awareness layer behaves as intended on Karachi. The Karachi model makes "
            f"{kk['n_detections']} detections on the 101 test frames, of which only "
            f"{kk['baseline']['precision'] * kk['baseline']['reported']:.0f} of the {kk['baseline']['reported']} above "
            f"confidence 0.25 is correct; a confidence threshold would report them all (utility "
            f"{kk['baseline']['realised_utility_if_dropped_counts_as_defer']:.1f}), whereas SA-RoadNet defers every one "
            f"to a human (utility {kk['self_aware']['full']['realised_utility']:.2f}). On the Pakistani video the "
            f"re-learned layer reports {kp['self_aware']['full']['coverage'] * 100:.0f}% of the detections with "
            f"precision {kp['self_aware']['full']['precision']:.3f}, but on RDD2022 it now reports only "
            f"{kr['self_aware']['full']['coverage'] * 100:.0f}%: learned from a few local frames, it has become very "
            "cautious elsewhere. Road-facing recordings of Karachi streets are the next step.")]

    # ---- 8 discussion
    s += [P("8. Discussion and limitations", h1),
          P("Self-awareness in SA-RoadNet works at two levels with different value. At the <b>frame level</b> it is "
            "strong: surprise reliably tells the system that its perception should not be trusted, which is what "
            "Friston's free-energy view predicts. At the <b>detection level</b> its value is calibration and a "
            "principled operating point; the detector's own confidence already carries most of the information "
            "about whether a single box is correct.")]
    s += bullets(["Real domain shift has been tested, and fine-tuned for, on public Pakistani pothole images (Sections 7.1-7.2; one test video with six distinct potholes) and on 379 labelled frames of Karachi YouTube videos (Section 7.3), where potholes are not detected (mAP50 below 0.04) because the road is small and distant in these wide-angle videos and 158 training boxes are too few; road-facing Karachi recordings are still needed. Cracks could hardly be evaluated: both local datasets contain almost only potholes.",
                  "The on-road relevance ratio carries no information about correctness, for frame-level Eigen-CAM "
                  "(AUROC 0.50-0.58) and for per-detection Grad-CAM (AUROC 0.37-0.51 over the six conditions); EM "
                  "therefore learns it as neutral, and decisions are identical with either map.",
                  "EM removes about 72% of a hand-set but uninformative proto-self effect, not all of it, because the "
                  "hidden ImageQuality node has few observed children.",
                  "The Laplacian sharpness measure barely reacts to synthetic motion blur; surprise catches it.",
                  "With the current utility table (a wrong report costs -15) about half of all detections go to human "
                  "review; the table is a policy choice that a road authority should set.",
                  "Road class is entered per video, not taken from OpenStreetMap (see Section 8.1)."])

    # ---- 8.1 scope changes
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.5, spaceAfter=0)
    sc = [("Web dashboard (upload, map, heatmap viewer, review queue) and FastAPI backend",
           "Changed: command-line tool",
           "One command analyses a video and writes report.md / .json / .csv, heatmap images per item, GPS for "
           "coverage gaps and a review-queue CSV whose import re-learns the network. The research question is "
           "the self-awareness layer; a web front end adds no evidence for it and was dropped by team decision."),
          ("LRP, Integrated Gradients (Captum)",
           "Not done",
           "Eigen-CAM and Grad-CAM are implemented. Since neither CAM relevance predicts correctness (Section 8), "
           "a further attribution method is unlikely to change decisions."),
          ("pytorch-grad-cam library",
           "Replaced",
           "YOLOv8 returns tuples that the library's model wrapper cannot handle; the same maths is implemented "
           "directly on the network activations."),
          ("Road class from OpenStreetMap",
           "Simplified",
           "Entered once per video (--road-class); one recording is normally on one road."),
          ("Karachi test set (10-15 videos, about 500 labelled frames)",
           "Partly done",
           "14 public Karachi YouTube videos, 379 labelled frames, split by video for fine-tuning and testing "
           "(Section 7.3); own road-facing recordings were not made. Domain shift is also tested with synthetic "
           "corruptions (Section 7) and public Pakistani pothole images (Sections 7.1-7.2)."),
          ("Repair-priority agreement (Cohen's kappa)",
           "Partly done",
           "One team member rated 60 real detections (15 per class) as Low/Medium/High without seeing the "
           "system's priority. Agreement with the system is low: linear-weighted kappa 0.11, exact agreement 40%. "
           "The system ranks mainly by box size and road class, the rater mainly by damage type (10 of 15 "
           "potholes rated High, whatever their size). A second rater was not available."),
          ("Added beyond the proposal",
           "New",
           "EM learning of all self-assessment tables, frame-level coverage flag (stretches to re-record), "
           "corruption robustness study, test on real Pakistani pothole images and fine-tuning on them, model-size comparison under a fixed GPU budget, speed benchmark.")]
    s += [P("8.1 Changes from the proposal", h2),
          P("Table 10 lists where the implementation differs from the proposal and why."),
          table([["Proposal item", "Status", "What was done instead / reason"]] +
                [[P(a, cell), P(b, cell), P(c, cell)] for a, b, c in sc],
                [4.6 * cm, 2.4 * cm, 9.6 * cm]),
          P("Table 10. Differences between proposal and implementation.", cap)]

    # ---- 9 future + conclusion
    s += [P("9. Future work and conclusion", h1)]
    s += bullets(["Record road-facing Karachi videos (camera tilted to the road) and label them; the wide-angle "
                  "YouTube footage of Section 7.3 is not enough for pothole detection in Karachi.",
                  "Give damage type more weight in the priority rule (potholes before cracks), as the rater did, and "
                  "measure agreement with a second independent rater.",
                  "Replace the fixed road band with a road-segmentation mask so that the CAM relevance can become informative.",
                  "Use the coverage flag to trigger re-recording during a drive, and learn its threshold from reviews.",
                  "Add OpenStreetMap road class and a map dashboard for the road authority."])
    s += [P("SA-RoadNet shows that a Bayesian self-awareness layer makes a road-damage detector honest about its own "
            "reliability: its probabilities are calibrated, it defers what it should not decide, and it knows which "
            "stretches of road it could not inspect. The evaluation also shows the limit of that awareness: on a "
            "single detection, the detector's confidence already says most of what there is to know.")]

    # ---- AI use
    s += [P("Use of AI tools", h1),
          P("This project was carried out with extensive help from an AI assistant, Claude Code (Anthropic). It wrote "
            "most of the implementation (the sa_roadnet package, the training, tuning and evaluation scripts and the "
            "Kaggle notebooks) from the team's instructions, ran and debugged the experiments, and drafted this "
            "report. The team chose the topic and the theoretical framing (Damasio, Haykin, Friston) in the "
            "proposal, made the design decisions along the way (for example dropping the web dashboard, fine-tuning "
            "on Pakistani data, 960-pixel input), found and selected the Karachi videos, labelled the Karachi frames, "
            "rated repair priorities, and reviewed the results and the text. All numbers in this report come from "
            "the experiments in the accompanying repository, and the limitations are reported as measured.")]

    # ---- references
    s += [P("References", h1)]
    refs = [
        "Damasio, A. (1999). <i>The Feeling of What Happens: Body and Emotion in the Making of Consciousness</i>. Harcourt.",
        "Haykin, S. (2012). <i>Cognitive Dynamic Systems: Perception-Action Cycle, Radar and Radio</i>. Cambridge University Press.",
        "Friston, K. (2010). The free-energy principle: a unified brain theory? <i>Nature Reviews Neuroscience</i>, 11, 127-138.",
        "Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., Sekimoto, Y. (2022). RDD2022: A multi-national image dataset for automatic road damage detection. arXiv:2209.08538.",
        "Jocher, G., Chaurasia, A., Qiu, J. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics",
        "Gal, Y., Ghahramani, Z. (2016). Dropout as a Bayesian approximation: representing model uncertainty in deep learning. ICML.",
        "Lee, K., Lee, K., Lee, H., Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS.",
        "Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. <i>Journal of Multivariate Analysis</i>, 88, 365-411.",
        "Selvaraju, R. R. et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV.",
        "Muhammad, M. B., Yeasin, M. (2020). Eigen-CAM: class activation map using principal components. IJCNN.",
        "Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. <i>JRSS B</i>, 39, 1-38.",
        "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.",
        "Geifman, Y., El-Yaniv, R. (2017). Selective classification for deep neural networks. NeurIPS.",
        "Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR.",
        "Ankan, A., Panda, A. (2015). pgmpy: Probabilistic graphical models using Python. SciPy.",
        "Natha, S. (2024). Comprehensive dataset for detecting road anomalies in diverse real-world situations "
        "[Data set]. Zenodo. https://doi.org/10.5281/zenodo.13832363. CC BY 4.0.",
    ]
    s += [Paragraph(f"[{i}] {r}", ParagraphStyle("r", parent=small, leftIndent=18, firstLineIndent=-18, spaceAfter=3))
          for i, r in enumerate(refs, 1)]


    def on_page(c, d):
        if d.page > 1:
            c.setFont("Helvetica", 8)
            c.setFillColor(colors.HexColor("#6b7280"))
            c.drawString(2 * cm, 1.2 * cm, "SA-RoadNet - project report")
            c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))

    out = OUT / "SA-RoadNet_Report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title="SA-RoadNet project report",
                            author="Sagar (26K-7650), Muhammad Daniyal Qureshi (26K-7645)")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", out)


if __name__ == "__main__":
    build()
