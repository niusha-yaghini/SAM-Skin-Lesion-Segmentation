"""Image-only leakage screening. Never open test masks."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def fingerprint(path):
    data = path.read_bytes()
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None:
        raise ValueError(f"Cannot decode {path}")
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
    bits = np.packbits(coeff > np.median(coeff))
    return hashlib.sha256(data).hexdigest(), int.from_bytes(bits.tobytes(), "big")


def find_pairs(records, threshold=6):
    pairs = []
    for i, (left, split, digest, bits) in enumerate(records):
        for right, other, sha, phash in records[:i]:
            distance = (bits ^ phash).bit_count()
            if digest == sha or distance <= threshold:
                pairs.append(dict(left=left, right=right, splits=[split, other],
                                  cross_split=split != other, distance=distance,
                                  kind="exact" if digest == sha else "candidate"))
    return sorted(pairs, key=lambda p: p["distance"])


def scan(root, manifest, output):
    with manifest.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r["status"] != "PASS" for r in rows):
        raise ValueError("Validate the dataset first")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = pool.map(fingerprint, (root / r["image_path"] for r in rows))
        for row, (sha, bits) in zip(rows, hashes):
            records.append((row["id"], row["split"], sha, bits))
            if len(records) % 500 == 0:
                print(len(records), flush=True)
    pairs = find_pairs(records)
    report = dict(images=len(records), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  max_distance=6, pairs=pairs)
    with (output / "fingerprints.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "split", "sha256", "phash"])
        writer.writerows(records)
    (output / "duplicates.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(len(records), "images,", len(pairs), "pairs")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/data/manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eda"))
    args = parser.parse_args()
    scan(args.dataset_dir, args.manifest, args.output_dir)
