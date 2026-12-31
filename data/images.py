"""Download the selected original JPEGs and write 448 × 448 inputs. Safe to resume."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image, ImageOps

from .geometry import SIZE, letterbox
from .prepare import BUCKET, HERE, read_manifests

IMAGE_DIR = HERE / 'images'
CACHE = HERE / 'raw' / 'train2017'


def decode_source(data, expected):
    with Image.open(BytesIO(data)) as im:
        if im.format != 'JPEG':
            raise ValueError('Source file is not a JPEG')
        im.load()
        if im.size != expected:
            im = ImageOps.exif_transpose(im)
        if im.size != expected:
            raise ValueError(f'Image dimensions {im.size} differ from COCO {expected}')
        return im.convert('RGB')


def atomic_bytes(path, contents):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as f:
        partial = Path(f.name)
    try:
        partial.write_bytes(contents)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def valid_prepared(path):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            im.load()
            return im.size == (SIZE, SIZE) and im.mode == 'RGB' and im.format == 'JPEG'
    except (OSError, ValueError):
        return False


def remote_image(name, size):
    url = f'{BUCKET}/train2017/{name}'
    for attempt in range(5):
        try:
            with urlopen(url, timeout=40) as response:
                data = response.read()
                length = response.headers.get('Content-Length')
                if length and len(data) != int(length):
                    raise OSError('Incomplete COCO JPEG')
            return data, decode_source(data, size)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (OSError, URLError, HTTPException, ValueError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)


def prepare_image(record, originals, destination, fetch):
    name = record['file_name']
    expected = tuple(record['source_size'])
    output = destination / name
    if valid_prepared(output):
        return 'already prepared'
    source = originals / name
    image = None
    if source.is_file():
        try:
            image = decode_source(source.read_bytes(), expected)
        except (OSError, ValueError):
            if not fetch:
                raise
    if image is None:
        if not fetch:
            raise FileNotFoundError(source)
        data, image = remote_image(name, expected)
        atomic_bytes(source, data)
    encoded = BytesIO()
    letterbox(image).save(encoded, format='JPEG', quality=92, subsampling=2)
    atomic_bytes(output, encoded.getvalue())
    return 'prepared'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--originals', type=Path, help='Read original COCO train2017 JPEGs from this folder, offline')
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    if not 1 <= args.workers <= 32:
        p.error('--workers must be 1 through 32')
    originals = args.originals or CACHE
    if not args.originals:
        originals.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    _, splits = read_manifests()
    records = [r for rows in splits.values() for r in rows]
    totals = Counter()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        tasks = {workers.submit(prepare_image, r, originals, IMAGE_DIR, args.originals is None): r
                 for r in records}
        for n, future in enumerate(as_completed(tasks), 1):
            try:
                totals[future.result()] += 1
            except (OSError, HTTPException, ValueError, RuntimeError) as exc:
                failures.append((tasks[future]['file_name'], str(exc)))
                if len(failures) <= 8:
                    print('Download/validation error:', failures[-1], flush=True)
            if n % 250 == 0 or n == len(records):
                print(f'{n}/{len(records)} checked, {len(failures)} failed', flush=True)
    print(dict(totals), flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} images are incomplete. Rerun the same command to resume.')


if __name__ == '__main__':
    main()
