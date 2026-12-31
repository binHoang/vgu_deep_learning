import copy
import math
from pathlib import Path
import random
import tempfile
import unittest

from PIL import Image

from data.geometry import SIZE, letterbox, load_example, model_box, resize_geometry
from data.prepare import CLASSES, add_spacing, collect_candidates, select_splits


def scene(image_id, boxes):
    objects = [{'class_id': 0, 'annotation_id': image_id*10+i, 'source_xyxy': box}
               for i, box in enumerate(boxes)]
    return {'image_id': image_id, 'source_size': [100, 100], 'objects': objects}


class PreparationTests(unittest.TestCase):
    def test_exclude_ambiguous_images_before_sampling_negatives(self):
        images = [{'id': k, 'file_name': f'{k:012d}.jpg', 'width': 100, 'height': 50}
                  for k in range(1, 5)]
        coco = {'images': images, 'categories': [{'id': 11+i, 'name': n} for i,n in enumerate(CLASSES)],
                'annotations': [
                    {'id': 1, 'image_id': 2, 'category_id': 11, 'bbox': [-2, 3, 10, 20]},
                    {'id': 2, 'image_id': 3, 'category_id': 11, 'bbox': [1, 2, 20, 10], 'iscrowd': 1},
                    {'id': 3, 'image_id': 4, 'category_id': 12, 'bbox': [40, 5, 0, 8]}]}
        pools, clean, _ = collect_candidates(coco)
        self.assertEqual([r['image_id'] for r in pools['negative']], [1])
        self.assertEqual(pools['other_positive'][0]['objects'][0]['source_xyxy'], [0,3,8,23])
        self.assertEqual(clean['excluded_source_images'], 2)

    def test_split_is_order_independent_and_disjoint(self):
        pools = {'group': [{'image_id': k} for k in range(20)]}
        quotas = {'group': (7,2,1)}
        first = select_splits(pools, quotas)
        pools['group'].reverse()
        self.assertEqual(first, select_splits(pools, quotas))
        ids = [r['image_id'] for records in first.values() for r in records]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual([len(v) for v in first.values()], [7,2,1])

    def test_distance_uses_only_train_for_cutoff(self):
        box = [0, 0, 10, 10]
        splits = {'train': [scene(1,[box,[10,0,20,10]]), scene(2,[box,[30,0,40,10]])],
                  'val': [scene(3,[box,[90,0,100,10]])], 'test': [scene(4,[box,[15,0,25,10]])]}
        cutoff = add_spacing(splits)
        self.assertAlmostEqual(cutoff, 20 / math.hypot(100,100))
        self.assertEqual(splits['val'][0]['pairs'][0]['spacing'], 'far')
        self.assertEqual(splits['test'][0]['pairs'][0]['spacing'], 'close')

    def test_padding_and_train_only_flip_keep_boxes_aligned(self):
        self.assertEqual(resize_geometry(100,50), (448,224,0,112))
        self.assertEqual(resize_geometry(50,100), (224,448,112,0))
        self.assertEqual(resize_geometry(101,34), (448,151,0,148))
        self.assertEqual(model_box([0,0,100,50],100,50), [0,112,448,336])
        original = [10, 20, 35, 50]
        rec = {'file_name':'scene.jpg', 'objects':[{'class_id':1,'annotation_id':15,'bbox_xyxy':original}]}
        initial = copy.deepcopy(rec)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = Image.new('RGB',(100,50),'red')
            letterbox(source).save(directory / 'scene.jpg')
            image, objs = load_example(rec,directory,'train',rng=random.Random(0),flip_probability=1)
            self.assertEqual(image.size,(SIZE,SIZE))
            self.assertEqual(objs[0]['bbox_xyxy'], [413,20,438,50])
            for split in ('val','test'):
                _, objs = load_example(rec,directory,split,rng=random.Random(0),flip_probability=1)
                self.assertEqual(objs[0]['bbox_xyxy'],original)
        self.assertEqual(rec,initial)


if __name__ == '__main__':
    unittest.main()
