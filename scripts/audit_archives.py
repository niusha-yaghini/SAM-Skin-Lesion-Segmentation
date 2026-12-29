"""Read-only audit of official ISIC 2018 Task 1 ZIP archives."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

EXPECTED = {'Training': 2594, 'Validation': 100, 'Test': 1000}
IMAGE = re.compile(r'ISIC_\d+\.jpg', re.I)
MASK = re.compile(r'ISIC_\d+_segmentation\.png', re.I)


def audit(path, split, kind):
    result = {'path': str(path), 'split': split, 'kind': kind, 'errors': []}
    try:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        result['sha256'] = digest.hexdigest()
        result['bytes'] = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            pattern = IMAGE if kind == 'images' else MASK
            names = [Path(i.filename).name for i in archive.infolist() if not i.is_dir()]
            ids = [n.split('.')[0].removesuffix('_segmentation').upper() for n in names if pattern.fullmatch(n)]
            result['count'] = len(ids)
            result['ids'] = sorted(set(ids))
            result['other_files'] = sorted(n for n in names if not pattern.fullmatch(n))
            if len(ids) != EXPECTED[split]:
                result['errors'].append('Unexpected sample count')
            if len(ids) != len(set(ids)):
                result['errors'].append('Duplicate sample IDs')
            bad = archive.testzip()
            if bad is not None:
                result['errors'].append(f'CRC failure: {bad}')
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        result['errors'].append(str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/data/archive_audit.json'))
    args = parser.parse_args()
    if not args.archive_dir.is_dir():
        parser.error('Archive directory does not exist')
    records = []
    errors = []
    files = list(args.archive_dir.rglob('*.zip'))
    for split in EXPECTED:
        pair = {}
        for kind, suffix in [('images', 'Input'), ('masks', 'GroundTruth')]:
            name = f'ISIC2018_Task1-2_{split}_{suffix}.zip' if kind == 'images' else f'ISIC2018_Task1_{split}_{suffix}.zip'
            matches = [p for p in files if p.name.lower() == name.lower()]
            if len(matches) != 1:
                errors.append(f'{name}: expected one archive, found {len(matches)}')
                continue
            print(f'Auditing {matches[0]} ...', flush=True)
            record = audit(matches[0], split, kind)
            records.append(record)
            pair[kind] = set(record.get('ids', []))
            errors.extend(f'{name}: {e}' for e in record['errors'])
            print(f"  Samples: {record.get('count', 'unknown')}; errors: {len(record['errors'])}", flush=True)
        if len(pair) == 2 and pair['images'] != pair['masks']:
            errors.append(f'{split}: image/mask IDs differ')
    report = {'passed': not errors, 'errors': errors, 'archives': records, 'discovered_zip_files': [str(p) for p in sorted(files)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for error in errors:
        print(error)
    print(f"{'PASS' if not errors else 'FAIL'}: {args.output}")
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
