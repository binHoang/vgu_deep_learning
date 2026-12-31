# Data preparation results

Source: [MS COCO train2017](https://cocodataset.org/#download). Fixed selection and split seed: 42. This report covers the Stage 1 annotation, geometry and image checks.

| Split | Images | No target | Exactly-two images | Cup boxes | Bottle boxes | Bowl boxes | All boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 2,800 | 280 | 700 | 2,684 | 2,842 | 1,946 | 7,472 |
| val | 600 | 60 | 150 | 580 | 567 | 358 | 1,505 |
| test | 600 | 60 | 150 | 541 | 598 | 465 | 1,604 |
| Total | 4,000 | 400 | 1,000 | 3,805 | 4,007 | 2,769 | 10,581 |

## Eligible pairs

An image contributes one pair for each target class that appears exactly twice. One image may contribute more than one pair.

| Split | Close pairs | Far pairs | Total pairs |
|---|---:|---:|---:|
| train | 374 | 374 | 748 |
| val | 87 | 67 | 154 |
| test | 78 | 84 | 162 |

Close means center distance / original image diagonal ≤ **0.165845**. This cutoff is the training median. Validation and test use the same cutoff.

## Cleaning and leakage checks

- Inspected 118,287 source images. Excluded 376 before sampling because a selected class had a crowd/invalid target or the image dimensions were invalid.
- Source target annotations: 383 crowd entries, 0 invalid entries and 0 boxes clipped to image bounds.
- Fully decoded all 4,000 prepared JPEGs. Each is 448 × 448 RGB.
- Verified independent source image IDs, filenames and annotation IDs. No duplicate prepared pixel array crosses splits. Different photographs of the same scene are possible.
- Verified 10,581 source boxes, resized box coordinates and pair assignments. Training-only flips are generated at read time.

## Training examples

![Prepared training images and their horizontally flipped annotations](training_examples.jpg)

Images are from COCO. Example sources (CC BY 2.0):

- COCO 439339: [Flickr source](https://www.flickr.com/photo.gne?id=9241564688), [license](https://creativecommons.org/licenses/by/2.0/). Images resized and annotated.
- COCO 350851: [Flickr source](https://www.flickr.com/photo.gne?id=363358354), [license](https://creativecommons.org/licenses/by/2.0/). Images resized and annotated.
- COCO 69816: [Flickr source](https://www.flickr.com/photo.gne?id=5113352446), [license](https://creativecommons.org/licenses/by/2.0/). Images resized and annotated.
