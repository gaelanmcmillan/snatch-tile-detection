import json
import os
from enum import Enum
from dataclasses import dataclass
import shared_types.types as ty



@dataclass
class ClassificationQuality:
    non_tile: bool
    expected_label: str
    actual_label: str

@dataclass
class Evaluation:
    accuracy: float
    qualities: list[ClassificationQuality]

@dataclass
class AnnotationRect:
    x: float
    y: float
    w: float
    h: float
    label: str

    def contains(self, px: float, py: float) -> bool:
        return (self.x <= px < self.x + self.w) and (self.y <= py < self.y + self.h)

class ClassificationEvaluator:
    def __init__(self, label_data_path: str):
        self.annotations_by_image_path: dict[str, list[AnnotationRect]] = {}
        with open(label_data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            img_path = item["file_upload"]
            self.annotations_by_image_path[img_path] = []
            for annotation in item["annotations"][0]["result"]:
                x = (annotation["value"]["x"] / 100) * annotation["original_width"]
                y = (annotation["value"]["y"] / 100) * annotation["original_height"]
                w = (annotation["value"]["width"] / 100) * annotation["original_width"]
                h = (annotation["value"]["height"] / 100) * annotation["original_height"]
                label = annotation["value"]["rectanglelabels"][0]
                self.annotations_by_image_path[img_path].append(AnnotationRect(x, y, w, h, label))
        pass

    def has_data_for(self, img_path: str) -> bool:
        basename = os.path.basename(img_path)
        return basename in self.annotations_by_image_path

    def evaluate(self, img_path: str, cla: ty.ImageClassification):
        basename = os.path.basename(img_path)
        assert basename in self.annotations_by_image_path

        qualities: list[ClassificationQuality] = []
        annotations = self.annotations_by_image_path[basename]

        for seg in cla.classified_segments:
            rect = seg.segment.rect

            found = False
            for annotation in annotations:
                if annotation.contains(rect.cx, rect.cy):
                    found = True
                    qualities.append(ClassificationQuality(non_tile=False, expected_label=annotation.label, actual_label=seg.label))

            if not found:
                qualities.append(ClassificationQuality(non_tile=True, expected_label='_', actual_label='_'))

        expected_count = len(annotations)
        actual_count = sum(1 for q in qualities if not q.non_tile and q.actual_label == q.expected_label)
        accuracy = actual_count / expected_count

        return Evaluation(accuracy=accuracy, qualities=qualities)


