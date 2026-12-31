"""Build the fixed source-image splits and annotations; run with python -m data.prepare."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from .geometry import model_box

HERE = Path(__file__).resolve().parent
SPLITS = HERE / 'splits'
RAW = HERE / 'raw' / 'annotations_trainval2017.zip'
BUCKET = 'https://s3.amazonaws.com/images.cocodataset.org'
ARCHIVE_URL = BUCKET + '/annotations/annotations_trainval2017.zip'
ARCHIVE_MD5 = 'f4bbac642086de4f52a3fdda2de5fa2c'
CLASSES = ('cup', 'bottle', 'bowl')
SEED = 42
SPLIT_NAMES = ('train', 'val', 'test')
# Columns total 2,800 / 600 / 600. Each original image belongs to one stratum.
QUOTAS = {'pair': (700, 150, 150), 'other_positive': (1820, 390, 390), 'negative': (280, 60, 60)}


def file_digest(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(piece)
    return digest.hexdigest()


def fetch_annotations():
    if RAW.is_file() and file_digest(RAW, 'md5') == ARCHIVE_MD5:
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=RAW.parent, suffix='.part', delete=False) as f:
        temporary = Path(f.name)
    try:
        with urlopen(ARCHIVE_URL, timeout=120) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        if file_digest(temporary, 'md5') != ARCHIVE_MD5:
            raise ValueError('Official annotation archive checksum mismatch; retry the download.')
        temporary.replace(RAW)
    finally:
        temporary.unlink(missing_ok=True)
    return RAW


def read_source(path):
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as z, z.open('annotations/instances_train2017.json') as f:
            return json.load(f)
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def collect_candidates(coco):
    name_to_source = {c['name']: c['id'] for c in coco['categories']}
    source_to_local = {name_to_source[name]: i for i, name in enumerate(CLASSES)}
    by_id = {im['id']: im for im in coco['images']}
    if len(by_id) != len(coco['images']):
        raise ValueError('Duplicate COCO image ID')
    excluded = set()
    boxes = defaultdict(list)
    counts = Counter()
    for ann in coco['annotations']:
        if ann['category_id'] not in source_to_local:
            continue
        k = ann['image_id']
        im = by_id[k]
        if ann.get('iscrowd'):
            counts['crowd_target_annotations'] += 1
            excluded.add(k)
            continue
        x, y, w, h = ann['bbox']
        width, height = im['width'], im['height']
        raw_box = [x, y, x+w, y+h]
        clipped = [max(0, x), max(0, y), min(width, x+w), min(height, y+h)]
        if (not all(math.isfinite(v) for v in raw_box) or w <= 0 or h <= 0
                or clipped[2] <= clipped[0] or clipped[3] <= clipped[1]
                or ann.get('area', w*h) <= 0):
            counts['invalid_target_annotations'] += 1
            excluded.add(k)
            continue
        if raw_box != clipped:
            counts['boxes_clipped_in_source'] += 1
        boxes[k].append({'annotation_id': ann['id'], 'class_id': source_to_local[ann['category_id']],
                         'source_xyxy': clipped, 'bbox_xyxy': model_box(clipped, width, height)})
    pools = {s: [] for s in QUOTAS}
    for image_id, im in by_id.items():
        if image_id in excluded or min(im['width'], im['height']) <= 0:
            continue
        labels = sorted(boxes.get(image_id, []), key=lambda x: x['annotation_id'])
        counts_by_class = Counter(o['class_id'] for o in labels)
        stratum = 'pair' if 2 in counts_by_class.values() else ('other_positive' if labels else 'negative')
        if im['file_name'] != f'{image_id:012d}.jpg':
            raise ValueError(f'Unexpected train2017 filename: {im["file_name"]}')
        pools[stratum].append({'image_id': image_id, 'file_name': im['file_name'],
                               'source_size': [im['width'], im['height']], 'license_id': im.get('license'),
                               'flickr_url': im.get('flickr_url', ''), 'stratum': stratum, 'objects': labels})
    counts['excluded_source_images'] = len(by_id) - sum(map(len, pools.values()))
    return pools, dict(counts), name_to_source


def order_key(record, seed, purpose):
    # Stable across operating systems, Python versions and COCO annotation ordering.
    return hashlib.sha256(f'{seed}/{purpose}/{record["image_id"]}'.encode('ascii')).digest()


def select_splits(pools, quotas=QUOTAS, seed=SEED):
    splits = {s: [] for s in SPLIT_NAMES}
    for stratum, sizes in quotas.items():
        if len(pools[stratum]) < sum(sizes):
            raise ValueError(f'{stratum}: need {sum(sizes)} eligible images, found {len(pools[stratum])}')
        chosen = sorted(pools[stratum], key=lambda r: order_key(r, seed, 'select'))[:sum(sizes)]
        chosen.sort(key=lambda r: order_key(r, seed, 'split'))
        start = 0
        for split, n in zip(SPLIT_NAMES, sizes):
            splits[split].extend(chosen[start:start+n])
            start += n
    for records in splits.values():
        records.sort(key=lambda r: r['image_id'])
    return splits


def pairs_in(record):
    by_class = defaultdict(list)
    for obj in record['objects']:
        by_class[obj['class_id']].append(obj)
    diagonal = math.hypot(*record['source_size'])
    result = []
    for class_id, objs in sorted(by_class.items()):
        if len(objs) != 2:
            continue
        a, b = (o['source_xyxy'] for o in objs)
        distance = math.hypot((a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2) / diagonal
        result.append({'class_id': class_id, 'annotation_ids': [o['annotation_id'] for o in objs],
                       'distance': distance})
    return result


def add_spacing(splits):
    for records in splits.values():
        for record in records:
            record['pairs'] = pairs_in(record)
    cutoff = statistics.median(pair['distance'] for rec in splits['train'] for pair in rec['pairs'])
    for records in splits.values():
        for rec in records:
            for pair in rec['pairs']:
                pair['spacing'] = 'close' if pair['distance'] <= cutoff else 'far'
    return cutoff


def read_manifests(directory=SPLITS):
    meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    splits = {}
    for name in SPLIT_NAMES:
        path = directory / (name + '.jsonl')
        if file_digest(path) != meta['manifest_sha256'][name]:
            raise ValueError(f'Split digest mismatch for {name}. Restore or rebuild the manifests.')
        with path.open(encoding='utf-8') as f:
            splits[name] = [json.loads(line) for line in f]
    return meta, splits


def write_manifests(splits, meta, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as name:
        work = Path(name)
        hashes = {}
        for split, records in splits.items():
            path = work / (split + '.jsonl')
            with path.open('w', encoding='utf-8', newline='\n') as f:
                for rec in records:
                    f.write(json.dumps(rec, separators=(',', ':'), allow_nan=False) + '\n')
            hashes[split] = file_digest(path)
        meta['manifest_sha256'] = hashes
        (work / 'metadata.json').write_bytes((json.dumps(meta, indent=2) + '\n').encode())
        # Write metadata last. Readers check hashes and reject any interrupted update.
        for filename in [s + '.jsonl' for s in SPLIT_NAMES] + ['metadata.json']:
            (work / filename).replace(directory / filename)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, help='Original COCO 2017 annotation ZIP or instances_train2017.json')
    p.add_argument('--output', type=Path, default=SPLITS)
    args = p.parse_args()
    source = args.annotations or fetch_annotations()
    coco = read_source(source)
    pools, cleaning, ids = collect_candidates(coco)
    licenses = coco['licenses']
    source_images = len(coco['images'])
    del coco
    splits = select_splits(pools)
    cutoff = add_spacing(splits)
    meta = {'source': 'COCO train2017', 'annotations_url': ARCHIVE_URL, 'seed': SEED,
            'classes': [{'id': i, 'name': n, 'coco_id': ids[n]} for i, n in enumerate(CLASSES)],
            'source_images': source_images, 'cleaning': cleaning, 'eligible_pools': {k: len(v) for k, v in pools.items()},
            'quotas_by_split': QUOTAS, 'close_pair_cutoff': cutoff, 'licenses': licenses}
    write_manifests(splits, meta, args.output)
    print(', '.join(f'{k}: {len(v)} images' for k, v in splits.items()))
    print(f'Training median normalized center distance: {cutoff:.6f}')


if __name__ == '__main__':
    main()
