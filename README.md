# VGU Deep Learning course project

## Detecting Household Objects in Cluttered Scenes

**Start date** December 18, 2026  
**Instructor** Dr. Nguyen Tuan Cuong

We will train a small YOLOv1-style detector from scratch in core PyTorch. Given a cluttered photo, it will return a box, category and confidence score for each cup, bottle or bowl it finds. We will compare two detection-grid sizes and two settings for removing duplicate predictions.

### Team members

| ID | Name |
| --- | --- |
| 21026023 | Hoang Minh Tuoi |
| 21026035 | Hoang Nguyen An Binh |
| 21026009 | Nguyen Van Dung |
| 21026039 | Trinh Minh Khoi |

## Dataset source

Our images and bounding boxes come from **Microsoft COCO 2017**. We select 4,000 photos from COCO’s `train2017` split and use the boxes for cups, bottles and bowls in `annotations/instances_train2017.json`. We divide those photos into our own training, validation and test sets. [Official COCO downloads page](https://cocodataset.org/#download)

| Official COCO download | What it contains |
| --- | --- |
| [2017 Train/Val annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) | Object labels and box coordinates. The preparation script downloads this archive (about 253 MB). |
| [2017 Train images](https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip) | All original training photos (about 19.3 GB). For this project, the script downloads just the 4,000 selected JPEGs directly from COCO. |

One training photo has annotations for all three target classes. [View the original COCO image 790](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000000790.jpg)

### Project subset

Each prepared image is a 448 × 448 RGB JPEG. The manifests contain the individual boxes for the three target classes, including both boxes when nearby objects share a grid cell.

| Split | Images | Images with no target | Images with exactly two of a target class | Labeled boxes |
| --- | ---: | ---: | ---: | ---: |
| Training | 2,800 | 280 | 700 | 7,472 |
| Validation | 600 | 60 | 150 | 1,505 |
| Test | 600 | 60 | 150 | 1,604 |
| **Total** | **4,000** | **400** | **1,000** | **10,581** |

One manifest row represents one original image. Class IDs are `0 = cup`, `1 = bottle` and `2 = bowl`. The frozen split uses seed 42 and keeps every original image ID in a single split. We will use the test split for final evaluation after selecting the model on validation. [Counts, checks and sample boxes](reports/data_preparation.md)

## Download and prepare the COCO subset

After cloning the repository, open a terminal in the directory containing `requirements.txt`. Use Python 3.10 or newer and run the commands for your system.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.prepare
.\.venv\Scripts\python.exe -m data.images
.\.venv\Scripts\python.exe -m data.audit
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux or macOS**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m data.prepare
.venv/bin/python -m data.images
.venv/bin/python -m data.audit
.venv/bin/python -m unittest discover -s tests -v
```

1. `data.prepare` downloads the official annotations to `data/raw/annotations_trainval2017.zip`, verifies the archive and writes the lists of selected images and boxes to `data/splits/`. If you already have the split files from Git, you can go straight to `data.images` after installing the requirements.
2. `data.images` downloads each selected photo by its COCO image ID. It caches the originals in `data/raw/train2017/` and writes the resized, padded JPEGs to `data/images/`. If the download stops, run the same command again to reuse completed files.
3. `data.audit` checks the images and boxes. A successful run prints `PASS` and the split counts shown above. Add `--write-report` to regenerate the counts and labeled examples in `reports/`.

**Already have COCO on disk?** You can reuse the official downloads. Place `annotations_trainval2017.zip` in `data/raw/` before running `data.prepare`, or pass an extracted file with `--annotations path/to/instances_train2017.json`. If you have the full training image archive, extract it so the JPEGs are directly inside `data/raw/train2017/`. In the commands above, add `--originals data/raw/train2017` to the `data.images` command to read those photos locally.

## Repository structure

| Path | Role |
| --- | --- |
| `data/prepare.py` | Select images, clean boxes, split by source ID and calculate pair spacing. |
| `data/images.py`, `data/geometry.py` | Download the selected photos, resize and pad them, transform boxes and apply training-only flips. |
| `data/splits/` | Track the three split manifests, class mapping, image licenses, training cutoff and manifest hashes in Git. |
| `data/images/`, `data/raw/` | Keep prepared JPEGs and original downloads locally. Git ignores both directories. |
| `data/audit.py`, `tests/` | Verify the files and annotations and test the preparation logic. |
| `reports/`, `docs/how_it_works.md` | Record the data statistics and examples and explain how to read a training sample. |

As the team implements the remaining stages, use `detector/dataset.py` for the PyTorch loader and `collate_fn`, `detector/model.py` for the CNN, `detector/loss.py` for the detection loss, and `detector/metrics.py` for mAP and pair recall. Put the training entry point in `train.py`, experiment logging in `detector/tracking.py` and error analysis in `analysis/`.
