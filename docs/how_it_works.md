# How Stage 1 prepares a training example

1. Read `instances_train2017.json` and resolve the three categories by name. Keep the original COCO annotation and image IDs so a box can be traced back to its source.
2. Convert each COCO box from `[left, top, width, height]` to `[x1, y1, x2, y2]`. Clip to the original image. Exclude the entire image if a target annotation is a group (`iscrowd`) or has invalid geometry. This prevents a group of bottles from being counted as a negative example.
3. Give each image one sampling group. A negative has no annotated target. A pair image has exactly two instances of at least one target class. Other positives can include a single object, several different classes or three or more objects of one class. A seeded hash of the source ID orders each group for selection. A second ordering partitions it into 70% training, 15% validation and 15% test.
4. Resize the photo so its longest edge is 448 pixels, keep its aspect ratio and pad to 448 × 448 with RGB (114, 114, 114). Transform the coordinates using the actual rounded resize width and height and the left/top padding. Both the source and prepared box are retained.
5. During training, the loader can flip a sample horizontally with probability 0.5. The new horizontal endpoints are `448 - x2` and `448 - x1`. Validation and test never flip. The prepared JPEGs and the manifest stay the same between epochs.

## Read one sample

```python
import random
from data.geometry import load_example
from data.images import IMAGE_DIR
from data.prepare import read_manifests

metadata, splits = read_manifests()
training_rng = random.Random(42)  # Create once, then reuse for the training samples.
record = next(r for r in splits["train"] if r["stratum"] == "pair")
image, targets = load_example(record, IMAGE_DIR, "train", rng=training_rng)
print(image.size, targets)
```

`image` is a Pillow RGB image with size (448, 448). `targets` is a list with one entry per object, or an empty list for a negative image. Each entry contains a local class ID, the original annotation ID and a box in prepared-image pixel coordinates. The next stage can convert the image to a PyTorch tensor shaped (3, 448, 448) and keep a variable number of boxes per image.

## Pair spacing

For each class appearing exactly twice, measure the Euclidean distance between the two original box centers and divide by the original image diagonal. The median across eligible **training** pairs sets the close/far cutoff. A pair at or below that cutoff is close. An image with two cups and two bowls contributes one image to the sampling quota and two pairs to the pair analysis.

## Data provenance

`data/splits/metadata.json` contains the COCO category IDs, image license definitions and hashes of the three manifests. Each image record includes its Flickr source and license ID. The hashes of each prepared JPEG's decoded pixels are checked across splits by `data.audit`. Different views of the same scene may still occur.

Stage 1 scripts, tests and the initial preparation report were drafted and run with ChatGPT assistance. The team can rehearse this stage by tracing one pair from its original COCO boxes to its resized and flipped coordinates.
