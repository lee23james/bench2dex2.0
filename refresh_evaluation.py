#!/usr/bin/env python3
"""Take a new point-in-time copy of the still-running evaluation's small reports."""
import argparse
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stable_read(path):
    for _ in range(10):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return data
        time.sleep(0.1)
    raise RuntimeError(f'File kept changing while reading: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/home/guagua/supermimic_ws/experiments/full_lafan1_evaluation_baseline01_corrected'))
    args = parser.parse_args()
    dest = ROOT / 'latest-evaluation'
    dest.mkdir(exist_ok=True)
    # Retry if a completed checkpoint is appended while copying its associated tables.
    for _ in range(10):
        before = stable_read(args.source / 'checkpoint_summary.csv')
        payload = {p.name: stable_read(p) for p in args.source.iterdir()
                   if p.is_file() and p.suffix in {'.csv', '.json', '.txt', '.log'}
                   and p.stat().st_size < 8 * 1024 * 1024}
        after = stable_read(args.source / 'checkpoint_summary.csv')
        if before == after:
            break
    else:
        raise RuntimeError('Summary changed repeatedly; retry once writing settles')
    rows = list(csv.DictReader(io.StringIO(after.decode())))
    for name, data in payload.items():
        (dest / name).write_bytes(data)
    status = {'captured_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'source': str(args.source), 'completed_checkpoint_count': len(rows),
              'last_completed_iteration': int(rows[-1]['checkpoint_iteration']) if rows else None,
              'scope': 'Additional live evaluation reports; original 15-checkpoint snapshot and its model selection remain unchanged.',
              'point_in_time_only': True,
              'restore': 'Copy these reports to supermimic_ws/experiments/full_lafan1_evaluation_baseline01_corrected after restoring the original snapshot, if this later report is desired.'}
    (dest / 'snapshot.json').write_text(json.dumps(status, indent=2) + '\n')
    items = []
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '.git' not in p.relative_to(ROOT).parts and p.name != 'payload_checksums.json':
            items.append({'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': digest(p)})
    (ROOT / 'metadata/payload_checksums.json').write_text(json.dumps(items, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(status, indent=2))
    print('Snapshot is local. Review, then git add/commit/push to back it up on GitHub.')


if __name__ == '__main__':
    main()
