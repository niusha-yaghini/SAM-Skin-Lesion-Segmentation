"""EXP-000: CPU SAM ViT-B with training reference boxes, never automatic scores."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/data"
OUT = ROOT / "artifacts/exp-000"
WEIGHTS = ROOT / "artifacts/models/sam_vit_b_01ec64.pth"


EXPECTED_SHA = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"


def partition(rows, pairs):
    train = {r["id"] for r in rows if r["split"] == "train"}
    val = {r["id"] for r in rows if r["split"] == "validation"}
    flagged = set()
    for pair in pairs:
        ids = {pair["left"], pair["right"]}
        if pair["distance"] == 0 and ids & train and ids & val:
            flagged.update(ids & val)
    return {"official": sorted(val), "selection": sorted(val - flagged), "flagged": sorted(flagged)}


def select(rows):
    buckets = [[], [], []]
    for row in rows:
        if row["split"] != "train" or row["status"] != "PASS":
            continue
        f = float(row["lesion_fraction"])
        buckets[int(f >= .05) + int(f >= .5)].append(row)
    chosen = []
    for bucket in buckets:
        if len(bucket) < 4:
            raise ValueError("Need four training examples per coverage bin")
        bucket.sort(key=lambda r: (int(r["width"]) / int(r["height"]), r["id"]))
        chosen.extend(bucket[i] for i in np.linspace(0, len(bucket)-1, 4, dtype=int))
    return chosen


def load_pair(root, row):
    if row["split"] != "train" or row["status"] != "PASS":
        raise ValueError("EXP-000 accepts validated training samples only")
    rgb = cv2.imread(str(root / row["image_path"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    mask = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_UNCHANGED)
    shape = (int(row["height"]), int(row["width"]))
    if rgb is None or mask is None or rgb.shape[:2] != shape or mask.shape != shape:
        raise ValueError(f"Invalid dimensions for {row['id']}")
    if not mask.any() or not np.isin(mask, [0, 255]).all():
        raise ValueError("Expected a nonempty binary reference")
    x, y, w, h = cv2.boundingRect(mask)
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), mask > 0, [x, y, x+w-1, y+h-1]


def score(pred, truth):
    if pred.shape != truth.shape or pred.dtype != bool or truth.dtype != bool:
        raise ValueError("Expected aligned boolean masks")
    tp = int(np.count_nonzero(pred & truth))
    total = int(pred.sum() + truth.sum())
    return {"dice": 2*tp/total if total else 1., "iou": tp/(total-tp) if total else 1.}


def run(infer=False):
    manifest = DATA / "manifest.csv"
    report = json.loads((DATA / "validation_report.json").read_text(encoding="utf8"))
    audit = json.loads((ROOT / "artifacts/eda/duplicates.json").read_text(encoding="utf8"))
    if report["status"] != "PASS" or audit["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Refresh validation and duplicate reports")
    with manifest.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    root = Path(report["dataset_root"])
    OUT.mkdir(parents=True, exist_ok=True)
    groups = partition(rows, audit["pairs"])
    if len(groups["official"]) != 100 or len(groups["flagged"]) != 6:
        raise ValueError("Review changed validation cohort before proceeding")
    (OUT / "validation_groups.json").write_text(json.dumps(groups, indent=2), encoding="utf8")
    info = dict(experiment="EXP-000", prompt="oracle training box", manifest=audit["manifest_sha256"],
                samples=[], mode="inference" if infer else "preparation")
    if infer:
        import torch
        import torchvision
        from segment_anything import SamPredictor, sam_model_registry
        with WEIGHTS.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != EXPECTED_SHA:
            raise ValueError("Unexpected SAM checkpoint fingerprint")
        model = sam_model_registry["vit_b"](checkpoint=None)
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        predictor = SamPredictor(model.eval())
        info.update(torch=torch.__version__, torchvision=torchvision.__version__, device="cpu",
                    platform=platform.platform(), checkpoint_sha256=digest, threads=torch.get_num_threads())
    for row in select(rows):
        rgb, truth, box = load_pair(root, row)
        item = dict(id=row["id"], box=box, shape=list(truth.shape), fraction=float(truth.mean()))
        if infer:
            start = time.perf_counter()
            with torch.inference_mode():
                predictor.set_image(rgb)
                masks, _, _ = predictor.predict(box=np.array(box, dtype=np.float32), multimask_output=False)
            item["seconds"] = time.perf_counter() - start
            item.update(score(masks[0], truth))
            if not cv2.imwrite(str(OUT / (row["id"] + ".png")), masks[0].astype(np.uint8)*255):
                raise OSError("Cannot save prediction")
        info["samples"].append(item)
        print(item, flush=True)
    output = OUT / ("results.json" if infer else "prepared.json")
    output.write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer", action="store_true", help="Run real CPU inference with local weights")
    run(parser.parse_args().infer)
