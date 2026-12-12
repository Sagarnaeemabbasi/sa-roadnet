"""Cohen's kappa between the system's repair priority and each rater, and between raters.

    python scripts/priority_kappa.py --items results/priority/out/priority/priority_items.json \
        --ratings results/priority/sheet/ratings_Sagar.csv results/priority/sheet/ratings_Daniyal.csv

Linear-weighted kappa on Low < Medium < High (proposal 7.4). Writes kappa.json next to the first CSV.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sa_roadnet.metrics import priority_agreement  # noqa: E402

LEVELS = ["Low", "Medium", "High"]


def read(path: Path) -> dict[int, str]:
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = (row.get("priority") or "").strip().capitalize()
            v = {"L": "Low", "M": "Medium", "H": "High"}.get(v, v)
            if v in LEVELS:
                out[int(row["item"])] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--ratings", nargs="+", required=True)
    args = ap.parse_args()

    items = json.loads(Path(args.items).read_text())
    sources = {"system": {it["item"]: it["system_priority"] for it in items}}
    for p in args.ratings:
        sources[Path(p).stem.replace("ratings_", "")] = read(Path(p))
    res = {"n_items": len(items), "rated": {k: len(v) for k, v in sources.items()}, "pairs": {}}
    for a, b in itertools.combinations(sources, 2):
        common = sorted(set(sources[a]) & set(sources[b]))
        x, y = [sources[a][i] for i in common], [sources[b][i] for i in common]
        conf = [[sum(1 for u, v in zip(x, y) if u == r and v == c) for c in LEVELS] for r in LEVELS]
        res["pairs"][f"{a} vs {b}"] = {"n": len(common), "kappa_linear": round(priority_agreement(x, y), 3),
                                        "exact_agreement": round(sum(u == v for u, v in zip(x, y)) / max(1, len(x)), 3),
                                        "confusion_rows_" + a + "_cols_" + b: conf}
    out = Path(args.ratings[0]).with_name("kappa.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
