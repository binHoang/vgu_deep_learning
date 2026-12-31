"""Coordinate transforms shared by preparation and the future data loader."""

from pathlib import Path

from PIL import Image, ImageOps

SIZE = 448
PADDING = (114, 114, 114)


def resize_geometry(width, height):
    # Round each resized edge once. Odd padding puts the extra pixel at right/bottom.
    longest = max(width, height)
    rw = max(1, (width * SIZE + longest // 2) // longest)
    rh = max(1, (height * SIZE + longest // 2) // longest)
    return rw, rh, (SIZE - rw) // 2, (SIZE - rh) // 2


def model_box(box, width, height):
    rw, rh, left, top = resize_geometry(width, height)
    x1, y1, x2, y2 = box
    return [x1 * rw / width + left, y1 * rh / height + top,
            x2 * rw / width + left, y2 * rh / height + top]


def letterbox(image):
    rw, rh, left, top = resize_geometry(*image.size)
    canvas = Image.new('RGB', (SIZE, SIZE), PADDING)
    canvas.paste(image.convert('RGB').resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
    return canvas


def load_example(record, image_dir, split, *, rng=None, flip_probability=0.5):
    """Return a prepared RGB image and copied targets. Supply a seeded RNG for training."""
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown split: {split}')
    if not 0 <= flip_probability <= 1:
        raise ValueError('flip_probability must be between 0 and 1')
    with Image.open(Path(image_dir) / record['file_name']) as source:
        image = source.convert('RGB')
    if image.size != (SIZE, SIZE):
        raise ValueError('Expected a prepared 448 × 448 image')
    flip = split == 'train' and rng is not None and rng.random() < flip_probability
    targets = []
    for obj in record['objects']:
        x1, y1, x2, y2 = obj['bbox_xyxy']
        box = [SIZE - x2, y1, SIZE - x1, y2] if flip else [x1, y1, x2, y2]
        targets.append({'class_id': obj['class_id'], 'annotation_id': obj['annotation_id'], 'bbox_xyxy': box})
    return (ImageOps.mirror(image) if flip else image), targets
