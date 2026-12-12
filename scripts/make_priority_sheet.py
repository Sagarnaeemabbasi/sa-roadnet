"""Make the rater pack for the repair-priority agreement study.

    python scripts/make_priority_sheet.py --items results/priority/out/priority \
        --out results/priority/sheet --raters Sagar Daniyal

Writes:
  Priority_Rating_Sheet.pdf        images with item numbers + instructions (system answers NOT shown)
  ratings_<rater>.csv              one per rater: fill `priority` with High / Medium / Low
The system's priorities stay in priority_items.json; compare with scripts/priority_kappa.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INSTRUCTIONS = [
    "Each picture shows one road damage inside a <b>yellow box</b>. Judge only the boxed damage.",
    "Decide how urgently it should be repaired, assuming an <b>average city road with normal traffic</b>:",
    "&nbsp;&nbsp;&nbsp;<b>High</b> - repair soon; it is a risk to vehicles or will worsen quickly.",
    "&nbsp;&nbsp;&nbsp;<b>Medium</b> - repair in the next maintenance round.",
    "&nbsp;&nbsp;&nbsp;<b>Low</b> - minor; monitor only.",
    "Work <b>alone</b> and do not discuss items with the other rater until both are finished.",
    "Write High, Medium or Low in the <b>priority</b> column of your own CSV file "
    "(ratings_&lt;your name&gt;.csv), one row per item number. A note is optional.",
    "There is no right answer; your own judgement is what is measured. It takes about 20 minutes.",
]


def zoom_crop(src: Path, dst: Path, margin: float = 0.6) -> Path:
    """Crop around the yellow box drawn by priority_items.py (BGR 0,230,255), with some context."""
    import cv2
    import numpy as np

    img = cv2.imread(str(src))
    m = (np.abs(img.astype(int) - [0, 230, 255]).sum(axis=2) < 60)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        cv2.imwrite(str(dst), img)
        return dst
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    h, w = img.shape[:2]
    side = max(x2 - x1, y2 - y1) * (1 + margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
    c, d = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
    cv2.imwrite(str(dst), img[c:d, a:b], [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="folder with priority_items.json and items/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raters", nargs="+", default=["rater_A", "rater_B"])
    ap.add_argument("--per-page", type=int, default=3)
    args = ap.parse_args()

    src, out = Path(args.items), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads((src / "priority_items.json").read_text())

    for r in args.raters:
        if (out / f"ratings_{r}.csv").exists():      # never overwrite a rater's answers
            print("keeping existing", out / f"ratings_{r}.csv")
            continue
        with open(out / f"ratings_{r}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", "priority", "note"])
            for it in items:
                w.writerow([it["item"], "", ""])

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.5, leading=15)
    title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=18)
    lab = ParagraphStyle("l", parent=body, fontName="Helvetica-Bold", alignment=TA_CENTER, fontSize=11)
    story = [Paragraph("SA-RoadNet - Repair Priority Rating", title), Spacer(1, 6),
             Paragraph(f"{len(items)} items. Raters: {', '.join(args.raters)}.", body), Spacer(1, 10)]
    story += [Paragraph(t, body) for t in INSTRUCTIONS]
    story.append(PageBreak())

    W = A4[0] - 3 * cm
    zdir = out / "zoom"
    zdir.mkdir(exist_ok=True)
    rows = []
    for it in items:
        half = (W - 1.2 * cm) / 2
        img = Image(str(src / it["image"]))
        s = min(half / img.imageWidth, 6.6 * cm / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * s, img.imageHeight * s
        z = zoom_crop(src / it["image"], zdir / Path(it["image"]).name)
        zim = Image(str(z))
        s = min(half / zim.imageWidth, 6.6 * cm / zim.imageHeight)
        zim.drawWidth, zim.drawHeight = zim.imageWidth * s, zim.imageHeight * s
        pair = Table([[img, zim]], colWidths=[half + 0.3 * cm, half + 0.3 * cm],
                     style=[("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])
        rows.append([Paragraph(f"Item {it['item']} &nbsp;&nbsp;<font size=8 color='#6b7280'>(left: full picture, "
                               "right: zoom on the box)</font>", lab), pair,
                     Paragraph("High &nbsp;&nbsp; / &nbsp;&nbsp; Medium &nbsp;&nbsp; / &nbsp;&nbsp; Low", lab)])
    for k in range(0, len(rows), args.per_page):
        inner = [Table([[x] for x in r], colWidths=[W - 0.4 * cm],
                       style=[("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]) for r in rows[k:k + args.per_page]]
        t = Table([[x] for x in inner], colWidths=[W])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db")),
                               ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d1d5db"))]))
        story += [t, PageBreak()]
    story.pop()

    doc = SimpleDocTemplate(str(out / "Priority_Rating_Sheet.pdf"), pagesize=A4, leftMargin=1.5 * cm,
                            rightMargin=1.5 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm,
                            title="SA-RoadNet repair priority rating")
    doc.build(story)
    print("wrote", out / "Priority_Rating_Sheet.pdf", "and", [f"ratings_{r}.csv" for r in args.raters])


if __name__ == "__main__":
    main()
