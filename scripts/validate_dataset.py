"""Validate extracted ISIC 2018 Task 1 files without modifying them."""
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

SPLITS = {'train': ('Training', 2594), 'validation': ('Validation', 100), 'test': ('Test', 1000)}
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['split', 'id', 'image_path', 'mask_path', 'width', 'height', 'lesion_fraction', 'status', 'errors']


def index(folder, pattern):
    files, errors = {}, []
    if not folder.is_dir():
        return files, [f'Missing directory: {folder}']
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue
        match = re.fullmatch(pattern, path.name, re.IGNORECASE)
        if not match:
            errors.append(f'Unexpected image filename: {path}')
            continue
        key = match.group(1).upper()
        if key in files:
            errors.append(f'Duplicate ID: {key} in {folder}')
        else:
            files[key] = path
    return files, errors


def decode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def validate_pair(split, key, image, mask, root):
    row = dict.fromkeys(FIELDS, '')
    row.update(split=split, id=key)
    errors = []
    decoded = {}
    for kind, path in [('image', image), ('mask', mask)]:
        if path is None:
            errors.append(f'missing_{kind}')
            continue
        row[kind + '_path'] = path.relative_to(root).as_posix()
        try:
            value = decode(path)
            if value is None or value.size == 0:
                raise ValueError('empty decode')
            decoded[kind] = value
        except (OSError, ValueError, cv2.error):
            errors.append(f'invalid_{kind}')
    img, m = decoded.get('image'), decoded.get('mask')
    if img is not None:
        row['height'], row['width'] = img.shape[:2]
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            errors.append('unexpected_image_format')
    if m is not None:
        if img is not None and img.shape[:2] != m.shape[:2]:
            errors.append('dimension_mismatch')
        if m.ndim != 2 or m.dtype != np.uint8 or not np.isin(m, [0, 255]).all():
            errors.append('non_binary_mask')
        else:
            row['lesion_fraction'] = float(np.count_nonzero(m) / m.size)
            if row['lesion_fraction'] == 0:
                errors.append('empty_mask')
    row['status'] = 'FAIL' if errors else 'PASS'
    row['errors'] = ';'.join(errors)
    return row


def run(root, output, splits=SPLITS):
    root = root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, summary, seen = [], {}, {}
    overlap = []
    for split, (label, expected) in splits.items():
        images, errors = index(root / f'ISIC2018_Task1-2_{label}_Input', r'(ISIC_\d+)\.jpe?g')
        masks, mask_errors = index(root / f'ISIC2018_Task1_{label}_GroundTruth', r'(ISIC_\d+)_segmentation\.png')
        errors += mask_errors
        if len(images) != expected or len(masks) != expected:
            errors.append(f'Expected {expected} images and masks')
        current = []
        for key in sorted(images.keys() | masks.keys()):
            if key in seen:
                overlap.append({'id': key, 'splits': [seen[key], split]})
            seen[key] = split
            current.append(validate_pair(split, key, images.get(key), masks.get(key), root))
            if len(current) % 100 == 0:
                print(f'{split}: {len(current)} checked', flush=True)
        rows.extend(current)
        failed = sum(r['status'] == 'FAIL' for r in current)
        summary[split] = dict(expected=expected, images=len(images), masks=len(masks), failed=failed, errors=errors)
        print(f'{split}: {len(current)} records, {failed} failed, {len(errors)} index errors', flush=True)
    passed = not overlap and all(not s['failed'] and not s['errors'] for s in summary.values())
    with (output / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='PASS' if passed else 'FAIL', dataset_root=str(root), splits=summary, cross_split_id_overlap=overlap, records=len(rows), numpy=np.__version__, opencv=cv2.__version__)
    (output / 'validation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'artifacts/data')
    args = parser.parse_args()
    passed = run(args.dataset_dir, args.output_dir)
    print(f'{"PASS" if passed else "FAIL"}: {args.output_dir / "validation_report.json"}')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
