from abc import ABC, abstractmethod
import cv2 as cv
import shared_types.types as ty
import os
import numpy as np
from dataclasses import dataclass
import utils.utils as ut
import time

@dataclass
class TileClassification:
    label: str
    score: float
    visualization: cv.Mat
    grid: cv.Mat


class Classifier(ABC):
    @abstractmethod
    def classify(self, patch: cv.Mat) -> TileClassification:
        ...


class TemplateClassifier(Classifier):
    template_dictionary: dict[str, cv.Mat]
    max_shift: int

    def __init__(self, template_directory: str, max_shift=5):
        self.template_dictionary = {}
        self.max_shift = max_shift  # how many pixels to slide in x/y

        for f in os.listdir(template_directory):
            if f.startswith("."):
                continue

            basename = os.path.basename(f)
            letter = basename[: basename.index(".png")]
            image_path = os.path.join(template_directory, f)
            template_image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

            assert template_image is not None, f"failed to load {image_path}"
            assert template_image.shape == (32, 32), "expected a 32 by 32 template image"

            self.template_dictionary[letter] = template_image

    def _find_best_alignment(self, template: cv.Mat, image: cv.Mat, fp_weight=1.2, fn_weight=2.0, tp_weight=1.0):
        h,w = template.shape
        assert template.shape == (32,32)
        S = self.max_shift
        template_padded = np.zeros((h+2*S, w+2*S), dtype=np.uint8)
        template_padded[S:S+h, S:S+w] = template

        best_alignment = template
        best_score = np.inf # lower is better

        i_on = image == 255

        for dy in range(-S,S+1):
            for dx in range(-S,S+1):
                y0 = S+dy
                x0 = S+dx
                template_shifted = template_padded[y0:y0+h, x0:x0+w]
                t_on = template_shifted == 255

                tp = np.count_nonzero(t_on & i_on)
                fp = np.count_nonzero(~t_on & i_on)
                fn = np.count_nonzero(t_on & ~i_on)

                score = (fp_weight * fp) + (fn_weight * fn) - (tp_weight * tp)

                if score < best_score:
                    best_score = score
                    best_alignment = template_shifted

        return best_alignment.copy(), best_score

    def _visualize_score(self, t: cv.Mat, i: cv.Mat, score: float) -> cv.Mat:
        out = np.zeros((32,32,3), dtype=np.uint8)
        both_black = (t == 0) & (i == 0)
        both_white = (t == 255) & (i == 255)
        t_white_i_black = (t == 255) & (i == 0)
        t_black_i_white = (t == 0) & (i == 255)

        out[both_black] = (0,0,0)
        out[both_white] = (255,255,255)
        out[t_white_i_black] = (0,0,255)
        out[t_black_i_white] = (255,0,0)

        # out = cv.putText(out, f'{score:.2f}', (0,28), cv.FONT_HERSHEY_SIMPLEX, 0.2, (0,255,255), 1)

        return out


    def classify(self, patch: cv.Mat) -> TileClassification:
        assert patch.shape == (32,32)
        assert patch.dtype == np.uint8

        rots = [0,1,2,3]

        best_label = None
        best_score = np.inf
        best_score_visual = None
        best_score_index = 0

        viz_patches = [
            (cv.cvtColor(patch, cv.COLOR_GRAY2BGR), -1e10)
        ]

        index = 1

        for letter in sorted(self.template_dictionary.keys()):
            template = self.template_dictionary[letter]
            for rot_count in rots:
                template_rotated = np.rot90(template, k=rot_count, axes=(0,1))
                alignment, score = self._find_best_alignment(template_rotated, patch)
                score_visual = self._visualize_score(alignment, patch, score)
                viz_patches.append((score_visual, score))


                if score < best_score:
                    best_score = score
                    best_label = letter
                    best_score_visual = score_visual
                    best_score_index = index

                index += 1

        # viz_patches.sort(key=lambda t: t[1])

        g = ut.visualize_patch_grid([t for t,s in viz_patches], best_score_index)

        return TileClassification(label=best_label, score=best_score, visualization=best_score_visual, grid=g)


