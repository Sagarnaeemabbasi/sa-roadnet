"""Extract the official RDD2022 zip, which contains one inner zip per country.

Only the labelled ``train`` part of each country is kept (the official test
folders have no annotations). One inner zip is processed at a time and deleted
right after, to keep peak disk usage low.

    python scripts/extract_rdd2022.py --zip data/raw/RDD2022.zip --out data/raw/RDD2022 [--countries Czech India]
"""
import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path


def extract_train(zf: zipfile.ZipFile, out: Path) -> int:
    n = 0
    for info in zf.infolist():
        parts = Path(info.filename).parts
        if info.is_dir() or "train" not in parts:
            continue
        rel = Path(*parts[parts.index("train") - 1:])          # <country>/train/...
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--countries", nargs="*", help="subset, e.g. Czech (default: all)")
    ap.add_argument("--tmp", type=Path, default=None, help="scratch dir for inner zips")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=args.tmp))

    with zipfile.ZipFile(args.zip) as outer:
        inner = [i for i in outer.infolist() if i.filename.lower().endswith(".zip")]
        if not inner:                                            # already a flat archive
            print("flat archive:", extract_train(outer, args.out), "files")
            return
        for info in inner:
            country = Path(info.filename).stem
            if args.countries and country not in args.countries:
                continue
            if (args.out / country / "train").exists():
                print(f"{country}: already extracted, skipping")
                continue
            path = tmp / Path(info.filename).name
            with outer.open(info) as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            with zipfile.ZipFile(path) as zf:
                n = extract_train(zf, args.out)
            path.unlink()
            print(f"{country}: {n} files")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
