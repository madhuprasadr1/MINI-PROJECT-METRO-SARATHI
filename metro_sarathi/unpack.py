"""Extract the files needed from the supplied dataset archives."""
import argparse
from pathlib import Path
from zipfile import ZipFile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=("crowd", "metro", "weights", "network"), required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(a.archive) as archive:
        selected = []
        for entry in archive.infolist():
            name = entry.filename.replace("\\", "/")
            lower = name.lower()
            if entry.is_dir():
                continue
            if a.kind == "crowd":
                keep = ("/images/" in f"/{lower}" and lower.endswith((".jpg", ".jpeg", ".png"))) or (
                    "/labels/" in f"/{lower}" and lower.endswith(".txt"))
            elif a.kind == "metro":
                keep = lower.endswith((".jpg", ".jpeg", ".xml"))
            elif a.kind == "weights":
                keep = lower.endswith((".pth", ".pt"))
            else:
                keep = lower.endswith((".csv", ".md"))
            if keep:
                selected.append(entry)
        if not selected:
            raise ValueError("Archive has no matching files")
        for entry in selected:
            archive.extract(entry, out)
    print(f"Extracted {len(selected)} files to {out}")


if __name__ == "__main__":
    main()
