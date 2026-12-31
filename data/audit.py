"""Verify the complete prepared dataset and optionally regenerate the preparation evidence."""

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import random
import statistics

from PIL import Image, ImageDraw, ImageFont

from .geometry import SIZE, load_example, model_box
from .images import IMAGE_DIR
from .prepare import CLASSES, HERE, QUOTAS, SPLIT_NAMES, pairs_in, read_manifests

REPORTS = HERE.parent / 'reports'
COLORS = ('#e9a638', '#69b5ff', '#7bd995')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(meta, splits, images):
    seen_ids, seen_names, seen_annotations = set(), set(), set()
    pixel_owners = {}
    all_distances = defaultdict(list)
    stats = {}
    for split in SPLIT_NAMES:
        counts = Counter()
        for r in splits[split]:
            image_id, name = r['image_id'], r['file_name']
            require(image_id not in seen_ids and name not in seen_names, f'Repeated image: {image_id}')
            require(name == f'{image_id:012d}.jpg', f'Unexpected image filename: {name}')
            seen_ids.add(image_id)
            seen_names.add(name)
            with Image.open(images / name) as im:
                require(im.size == (SIZE, SIZE) and im.mode == 'RGB' and im.format == 'JPEG', f'Invalid image: {name}')
                pixel_hash = hashlib.sha256(im.tobytes()).digest()  # This also decodes the whole JPEG.
            previous = pixel_owners.setdefault(pixel_hash, (split, image_id))
            require(previous[0] == split, f'Identical prepared pixels cross splits: {previous}, {(split, image_id)}')
            counts['identical_within_split'] += previous[1] != image_id
            width, height = r['source_size']
            local_counts = Counter()
            for obj in r['objects']:
                ann_id, cls = obj['annotation_id'], obj['class_id']
                require(ann_id not in seen_annotations, f'Reused annotation {ann_id}')
                seen_annotations.add(ann_id)
                require(0 <= cls < len(CLASSES), f'Invalid local label in {name}')
                x1, y1, x2, y2 = obj['source_xyxy']
                require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, f'Invalid source box {ann_id}')
                expected = model_box(obj['source_xyxy'], width, height)
                require(len(obj['bbox_xyxy']) == 4 and all(math.isclose(a, b, abs_tol=1e-7)
                        for a, b in zip(expected, obj['bbox_xyxy'])), f'Misaligned 448 box {ann_id}')
                local_counts[cls] += 1
            expected_pairs = pairs_in(r)
            pairs = r['pairs']
            require(len(pairs) == len(expected_pairs), f'Missing or extra pair in {name}')
            for pair, expected in zip(pairs, expected_pairs):
                require(all(pair[k] == expected[k] for k in ('class_id', 'annotation_ids', 'distance')),
                        f'Incorrect pair annotation in {name}')
                expected_group = 'close' if pair['distance'] <= meta['close_pair_cutoff'] else 'far'
                require(pair['spacing'] == expected_group, f'Incorrect spacing in {name}')
                all_distances[split].append(pair['distance'])
                counts[pair['spacing']] += 1
            group = 'pair' if pairs else ('other_positive' if local_counts else 'negative')
            require(group == r['stratum'], f'Wrong sampling stratum in {name}')
            counts.update({group: 1, 'images': 1, 'boxes': len(r['objects'])})
            for cls, number in local_counts.items():
                counts[CLASSES[cls]] += number
                counts[CLASSES[cls] + '_images'] += 1
        for group, sizes in QUOTAS.items():
            require(counts[group] == sizes[SPLIT_NAMES.index(split)], f'Incorrect {group} quota in {split}')
        stats[split] = counts
    require(statistics.median(all_distances['train']) == meta['close_pair_cutoff'], 'Cutoff must come from training pairs')
    return stats


def plot_examples(records, image_dir, output):
    """Each column contains two views of the same labeled training photo."""
    width, height = 350, 350
    margin, header = 12, 27
    canvas = Image.new('RGB', (3*(width+margin)+margin, 2*(height+header+margin)+margin), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    big = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=13)
    examples = []
    for cls, label in enumerate(CLASSES):
        # Prefer clearly visible pairs from attribution-licensed images for the shared example sheet.
        candidates = [r for r in records if r['license_id'] == 4 and len(r['objects']) <= 5
                      and any(p['class_id'] == cls for p in r['pairs']) and r not in examples]
        def smaller_box_area(r):
            boxes = [o['bbox_xyxy'] for o in r['objects'] if o['class_id'] == cls]
            return min((x2-x1)*(y2-y1) for x1, y1, x2, y2 in boxes)
        rec = max(candidates, key=smaller_box_area)
        examples.append(rec)
        for row, flip in enumerate([False, True]):
            image, objects = load_example(rec, image_dir, 'train', rng=random.Random(42), flip_probability=int(flip))
            tile = image.resize((width, height), Image.Resampling.LANCZOS)
            ink = ImageDraw.Draw(tile)
            for obj in objects:
                color = COLORS[obj['class_id']]
                coords = [k*width/SIZE for k in obj['bbox_xyxy']]
                ink.rectangle(coords, outline=color, width=3)
                txt = CLASSES[obj['class_id']]
                x, y = coords[0], max(0, coords[1]-17)
                ink.rectangle([x, y, x+ink.textlength(txt, small)+6, y+16], fill='#17202a')
                ink.text((x+3, y), txt, font=small, fill='white')
            x = margin + cls*(width+margin)
            y = margin + row*(height+header+margin)
            view = 'Horizontal flip' if flip else 'Prepared input'
            draw.text((x, y), f'{view} / {label} pair', fill='#20252b', font=big)
            canvas.paste(tile, (x, y+header))
    canvas.save(output, quality=92)
    return examples


def write_report(meta, stats, examples):
    total = sum(stats.values(), Counter())
    lines = [
        '# Data preparation results', '',
        'Source: [MS COCO train2017](https://cocodataset.org/#download). Fixed selection and split seed: 42. '
        'This report covers the Stage 1 annotation, geometry and image checks.', '',
        '| Split | Images | No target | Exactly-two images | Cup boxes | Bottle boxes | Bowl boxes | All boxes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for split, c in [*stats.items(), ('Total', total)]:
        lines.append(f'| {split} | {c["images"]:,} | {c["negative"]:,} | {c["pair"]:,} | '
                     f'{c["cup"]:,} | {c["bottle"]:,} | {c["bowl"]:,} | {c["boxes"]:,} |')
    lines += ['', '## Eligible pairs', '',
              'An image contributes one pair for each target class that appears exactly twice. '
              'One image may contribute more than one pair.', '',
              '| Split | Close pairs | Far pairs | Total pairs |', '|---|---:|---:|---:|']
    for split, c in stats.items():
        lines.append(f'| {split} | {c["close"]} | {c["far"]} | {c["close"]+c["far"]} |')
    lines += ['', f'Close means center distance / original image diagonal ≤ **{meta["close_pair_cutoff"]:.6f}**. '
              'This cutoff is the training median. Validation and test use the same cutoff.', '',
              '## Cleaning and leakage checks', '',
              f'- Inspected {meta["source_images"]:,} source images. Excluded {meta["cleaning"]["excluded_source_images"]:,} '
              'before sampling because a selected class had a crowd/invalid target or the image dimensions were invalid.',
              f'- Source target annotations: {meta["cleaning"].get("crowd_target_annotations",0)} crowd entries, '
              f'{meta["cleaning"].get("invalid_target_annotations",0)} invalid entries and '
              f'{meta["cleaning"].get("boxes_clipped_in_source",0)} boxes clipped to image bounds.',
              f'- Fully decoded all {total["images"]:,} prepared JPEGs. Each is 448 × 448 RGB.',
              '- Verified independent source image IDs, filenames and annotation IDs. No duplicate prepared pixel array crosses splits. '
              'Different photographs of the same scene are possible.',
              f'- Verified {total["boxes"]:,} source boxes, resized box coordinates and pair assignments. '
              'Training-only flips are generated at read time.', '',
              '## Training examples', '', '![Prepared training images and their horizontally flipped annotations](training_examples.jpg)', '',
              'Images are from COCO. Example sources (CC BY 2.0):', '']
    for r in examples:
        photo_id = r['flickr_url'].rsplit('/', 1)[-1].split('_')[0]
        lines.append(f'- COCO {r["image_id"]}: [Flickr source](https://www.flickr.com/photo.gne?id={photo_id}), '
                     '[license](https://creativecommons.org/licenses/by/2.0/). Images resized and annotated.')
    (REPORTS / 'data_preparation.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write-report', action='store_true', help='Refresh the statistics and training-only example sheet')
    p.add_argument('--images', type=Path, default=IMAGE_DIR)
    args = p.parse_args()
    meta, splits = read_manifests()
    stats = audit(meta, splits, args.images)
    if args.write_report:
        REPORTS.mkdir(parents=True, exist_ok=True)
        examples = plot_examples(splits['train'], args.images, REPORTS / 'training_examples.jpg')
        write_report(meta, stats, examples)
    for split, counts in stats.items():
        print(f'{split}: {counts["images"]} images, {counts["boxes"]} boxes, {counts["pair"]} pair images, '
              f'{counts["negative"]} negative images')
    print('PASS: all files decoded; no repeated image IDs or identical prepared pixels across splits.')


if __name__ == '__main__':
    main()
