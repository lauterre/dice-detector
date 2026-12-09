import unittest

import torch

from dice_detector.metrics import DetectionStats, single_object_detection_f1
from dice_detector.synchronize_annotations import synchronize_row


class EvaluationIntegrityTests(unittest.TestCase):
    def test_unmatched_box_is_both_fp_and_fn(self):
        result = single_object_detection_f1([0] * 10, [0] * 10, [True] * 8 + [False] * 2, [0])
        self.assertAlmostEqual(result["macro_f1"], 0.8)

    def test_wrong_label_and_no_overlap(self):
        self.assertEqual(single_object_detection_f1([0], [1], [False], [0, 1])["macro_f1"], 0)

    def test_rejection_and_detection_are_separate(self):
        stats = DetectionStats()
        truth = torch.tensor([0., 0., .4, .4])
        for i in range(10):
            pred = truth if i < 8 else torch.tensor([.6, .6, 1., 1.])
            stats.update(pred, 0, truth, 0, ["d4_1"])
        result = stats.summary()
        self.assertAlmostEqual(result["class_detection_macro_f1_iou50"], .8)
        self.assertAlmostEqual(result["class_macro_f1_rejected_iou50"], 8 / 9)
        self.assertEqual(result["class_macro_f1"], result["class_macro_f1_rejected_iou50"])
        self.assertEqual(result["class_accuracy"], .8)

    def test_noncontiguous_class_ids(self):
        stats = DetectionStats()
        box = torch.tensor([0., 0., 1., 1.])
        stats.update(box, 2, box, 2, ["d4_1", "d4_2", "d4_3"])
        self.assertAlmostEqual(stats.summary()["class_macro_f1_rejected_iou50"], 1 / 3)

    def test_coordinate_sync_is_idempotent(self):
        resize = {"old_width": 1024, "old_height": 768, "new_width": 480, "new_height": 480}
        row = {"image_id": "sample", "width": 1024, "height": 768,
               "bbox": [301, 214, 679, 533], "bbox_xywhn": [], "split_group_id": "same"}
        synced, changed = synchronize_row(row, resize)
        self.assertTrue(changed)
        self.assertEqual(synced["bbox"], [141.09375, 133.75, 318.28125, 333.125])
        self.assertEqual(synced["split_group_id"], "same")
        again, changed = synchronize_row(synced, resize)
        self.assertFalse(changed)
        self.assertEqual(again, synced)

    def test_unknown_coordinate_space_is_not_guessed(self):
        with self.assertRaises(ValueError):
            synchronize_row({"image_id": "x", "width": 320, "height": 320},
                            {"old_width": 1024, "old_height": 768, "new_width": 480, "new_height": 480})

    def test_manual_box_in_current_pixels_is_not_scaled_twice(self):
        box = [175, 150, 329, 324]
        result, changed = synchronize_row(
            {"image_id": "x", "width": 1024, "height": 768, "bbox": box, "bbox_xywhn": []},
            {"old_width": 1024, "old_height": 768, "new_width": 480, "new_height": 480},
            bbox_in_current_pixels=True,
        )
        self.assertTrue(changed)
        self.assertEqual(result["bbox"], box)
        self.assertEqual(result["width"], 480)
        self.assertAlmostEqual(result["bbox_xywhn"][0], 252 / 480)


if __name__ == "__main__":
    unittest.main()
