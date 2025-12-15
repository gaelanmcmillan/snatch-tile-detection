from enum import Enum
from typing import List
import typer
from dataclasses import dataclass
import cv2 as cv
import shared_types.types as ty
import numpy as np
from sklearn.cluster import DBSCAN
from collections import Counter
import utils.utils as ut
import ocr

TEMPLATE_DIR = 'templates'
LABEL_DATA_PATH = 'label_data.json'


class Pipeline:
    classifier: ocr.Classifier
    evaluator: ocr.ClassificationEvaluator
    dbscan: DBSCAN
    slideshow_pairs: list[tuple[cv.Mat, str]]
    generate_debug_visuals: bool

    def __init__(self, classifier: ocr.Classifier, evaluator: ocr.ClassificationEvaluator, dbscan: DBSCAN):
        self.classifier = classifier
        self.evaluator = evaluator
        self.dbscan = dbscan
        self.slideshow_pairs = []
        self.generate_debug_visuals = False

    def _preprocess_lab(self, img:ty.Image) -> ty.PreprocessedImage:
        lab_pix = cv.cvtColor(img.pixels, cv.COLOR_BGR2LAB)
        L,A,_ = cv.split(lab_pix)

        blur_ksize = (9,9)
        blur_sigma = 2
        L_blurred = cv.GaussianBlur(L, ksize=blur_ksize, sigmaX=blur_sigma)

        canny_low = 20
        canny_high = 90
        L_edges = cv.Canny(L_blurred, threshold1=canny_low, threshold2=canny_high)

        dilate_ksize = (5,5)
        dilate_kernel = np.ones(dilate_ksize, np.uint8)
        L_edges_dilated = cv.dilate(L_edges, kernel=dilate_kernel, iterations=1)

        L_edges_dilated_inverted = 255-L_edges_dilated

        A_eq = cv.equalizeHist(A)
        low_thresh = 30
        _, A_eq_thresh = cv.threshold(A_eq, thresh=low_thresh, maxval=255, type=cv.THRESH_BINARY)
        A_eq_thresh_inv = 255 - A_eq_thresh

        min_mask = cv.min(L_edges_dilated_inverted, A_eq_thresh_inv)

        return ty.PreprocessedImage(original=img, pixels=min_mask)

    def _preprocess_h_edges(self, img: ty.Image):

        def to3(i):
            return cv.cvtColor(i, cv.COLOR_GRAY2BGR)

        L = cv.cvtColor(img.pixels, cv.COLOR_BGR2GRAY)

        hsv = cv.cvtColor(img.pixels, cv.COLOR_BGR2HSV)
        H,_,_ = cv.split(hsv)

        thresh = 25
        _,T = cv.threshold(H, thresh, 255, cv.THRESH_BINARY)

        T_dilate_ksize = (9,9)
        T_dilate_kernel = np.ones(T_dilate_ksize, np.uint8)
        T_dilated = cv.dilate(T, kernel=T_dilate_kernel, iterations=1)

        blur_ksize = (9,9)
        blur_sigma = 2
        L_blurred = cv.GaussianBlur(L, ksize=blur_ksize, sigmaX=blur_sigma)

        canny_low = 20
        canny_high = 90
        L_edges = cv.Canny(L_blurred, threshold1=canny_low, threshold2=canny_high)

        dilate_ksize = (7,7)
        dilate_kernel = np.ones(dilate_ksize, np.uint8)
        L_edges_dilated = cv.dilate(L_edges, kernel=dilate_kernel, iterations=1)

        out_mask = (T_dilated & (L_edges_dilated == 0)) * 255

        if self.generate_debug_visuals:
            h3 = to3(H)
            t3 = to3(T)
            d3 = to3(T_dilated)
            l3 = to3(L_edges_dilated)
            o3 = to3(out_mask)
            self.slideshow_pairs.append((
                ut.stitch([img.pixels, h3, t3, d3, l3, o3]),
                'pixels, edges, out mask'
            ))

        return ty.PreprocessedImage(original=img, pixels=out_mask)

    def _preprocess_hsv(self, img: ty.Image) -> ty.PreprocessedImage:
        lab = cv.cvtColor(img.pixels, cv.COLOR_BGR2LAB)
        L,_,_ = cv.split(lab)
        L = cv.cvtColor(img.pixels, cv.COLOR_BGR2GRAY)

        hsv = cv.cvtColor(img.pixels, cv.COLOR_BGR2HSV)
        H,S,_ = cv.split(hsv)
        HS_abs_diff = np.abs(H-S)

        HS_abs_diff = H.copy()

        thresh = 25
        _,t = cv.threshold(HS_abs_diff, thresh, 255, cv.THRESH_BINARY)

        D = ut.stitch([HS_abs_diff, t.astype(np.uint8)])
        self.slideshow_pairs.append((D, 'histeq'))

        HS_abs_diff = 255-t


        blur_ksize = (9,9)
        blur_sigma = 2
        L_blurred = cv.GaussianBlur(L, ksize=blur_ksize, sigmaX=blur_sigma)

        canny_low = 20
        canny_high = 90
        L_edges = cv.Canny(L_blurred, threshold1=canny_low, threshold2=canny_high)

        dilate_ksize = (7,7)
        dilate_kernel = np.ones(dilate_ksize, np.uint8)
        L_edges_dilated = cv.dilate(L_edges, kernel=dilate_kernel, iterations=1)

        _, tile_mask_otsu = cv.threshold(HS_abs_diff, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        tile_mask_otsu_inv = 255 - tile_mask_otsu

        out_mask = (tile_mask_otsu_inv & (L_edges_dilated == 0)) * 255

        if self.generate_debug_visuals:
            def to3(i):
                return cv.cvtColor(i, cv.COLOR_GRAY2BGR)

            g3 = to3(cv.cvtColor(img.pixels, cv.COLOR_BGR2GRAY))
            l3 = to3(L)
            self.slideshow_pairs.append((
                ut.stitch([img.pixels, g3, l3]),
                'original versus L'
            ))

            h3 = to3(H)
            s3 = to3(S)
            self.slideshow_pairs.append((
                ut.stitch([img.pixels, h3, s3]),
                'original versus hue, saturation'
            ))

            e3 = to3(L_edges_dilated)
            t3 = to3(tile_mask_otsu_inv)
            o3 = to3(out_mask)

            dbg = ut.stitch([img.pixels, e3, t3, o3])
            self.slideshow_pairs.append((dbg, f'{img.filepath} - edges, threshold, mask'))

        return ty.PreprocessedImage(original=img, pixels=out_mask)


    def preprocess(self,img: ty.Image, mode='h_edges') -> ty.PreprocessedImage:
        if mode == 'hsv':
            return self._preprocess_hsv(img)
        elif mode == 'lab':
            return self._preprocess_lab(img)
        elif mode == 'h_edges':
            return self._preprocess_h_edges(img)
        else:
            assert False

    def _filter_contours(self, pre: ty.PreprocessedImage, contours: list[cv.Mat]) -> tuple[list[cv.Mat], list[ty.RotatedRect]]:
        minimum_area = 100

        # filter contours
        filtered_contours = []
        filtered_rects = []
        filtered_areas = []

        for contour in contours:
            rect_tuple = cv.minAreaRect(contour)
            rect = ty.RotatedRect(rect_tuple)

            area = rect.w * rect.h

            if area < minimum_area:
                continue

            aspect = max(rect.w, rect.h) / min(rect.w, rect.h)

            if 0.7 <= aspect <= 1.4:
                filtered_contours.append(contour)
                filtered_rects.append(rect)
                filtered_areas.append(area)

        areas_array = np.asarray(filtered_areas, dtype=np.float64)
        x = np.log(areas_array)
        X = x.reshape(-1,1)
        labels = self.dbscan.fit_predict(X=X)
        label_to_size = Counter(labels)

        expected_cluster_size = 97

        best_label = 0
        best_delta = 1e10

        for label, cluster_size in label_to_size.items():
            delta = abs(expected_cluster_size - cluster_size)
            if delta < best_delta:
                best_delta = delta
                best_label = label


        final_contours = []
        final_rects = []

        for c, r, label in zip(filtered_contours, filtered_rects, labels):
            if label == best_label:
                final_contours.append(c)
                final_rects.append(r)

        return final_contours, final_rects

    def _extract_image_patch(pixels: cv.Mat, rect: ty.RotatedRect, output_dim: int=32):
        (cx,cy), (w,h), angle = rect.as_tuple()
        if rect.w < rect.h:
            angle += 90.0
            w, h = h, w
        M = cv.getRotationMatrix2D((cx,cy), angle, 1.0)
        H,W = pixels.shape[:2]
        rotated = cv.warpAffine(pixels, M, (W,H), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_CONSTANT, borderValue=(0,0,0))

        half_width = int(round(w/2.0))
        half_height = int(round(h/2.0))
        x = int(round(cx))
        y = int(round(cy))

        x0 = x-half_width
        y0 = y-half_height
        x1 = x+half_width
        y1 = y+half_height

        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(W, x1)
        y1 = min(H, y1)

        if x0 >= x1 or y0 >= y1:
            return None

        patch = rotated[y0:y1, x0:x1]

        resized = cv.resize(patch, (output_dim, output_dim), interpolation=cv.INTER_CUBIC)

        return resized

    def _detect_nontiles_and_blanks(self, patches: list[cv.Mat]) -> list[bool]:
        if len(patches) == 0: return []

        split = [cv.split(p) for p in patches]
        labs = [cv.split(cv.cvtColor(p, cv.COLOR_BGR2LAB)) for p in patches]

        # yellow pixels are low in blue, high in green and red.
        yellow_ratio = 0.8
        yellow_diff_thresh = 40
        blue_red_ratio = 0.95
        blue_diff_thresh = 200

        yellow_masks = [
            (
                (b < yellow_ratio * g) & # blue is less than 80% of green
                (b < yellow_ratio * r) & # blue is less than 80% of red
                (np.abs(r - g) < yellow_diff_thresh) # red and green are close
            )
            for b,g,r in split]

        blue_masks = [
            (
                (r < blue_red_ratio * b) &
                (np.abs(b-g) < blue_diff_thresh)
            )
            for b,g,r in split
        ]

        yellow_counts = [int(np.count_nonzero(m)) for m in yellow_masks]

        blue_counts = [int(np.count_nonzero(m)) for m in blue_masks]

        h,w,_ = patches[0].shape
        pixel_count = h*w

        # we consider a tile blank if less than two percent of the image is yellow
        is_blank = [yc < pixel_count * 0.02 for yc in yellow_counts]

        # we consider a patch to not contain a tile if it's less than 10% blue
        is_tile = [not blank or bc > pixel_count * 0.1 for blank, bc in zip(is_blank,blue_counts)]


        if self.generate_debug_visuals:
            montages = [cv.hconcat(s + s0) for s,s0 in zip(split, labs)]

            count_image_pairs = []
            tiles = []
            for t,b,ym,yc,bm,bc,montage,patch in zip(is_tile,is_blank,yellow_masks,yellow_counts,blue_masks,blue_counts,montages,patches):
                yellow_viz = cv.cvtColor(cv.cvtColor(patch, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)
                blue_viz = yellow_viz.copy()
                tile = yellow_viz.copy()
                yellow_viz[ym] = (0,255,255)
                blue_viz[bm] = (255,0,0)
                tile[ym]=(0,255,255)
                tile[bm]=(255,200,0)

                if not t:
                    cv.rectangle(tile, (0,0), (32,32), (0,0,255), 2)
                elif b:
                    cv.rectangle(tile, (0,0), (32,32), (0,255,0), 2)

                bgr_montage = cv.cvtColor(montage, cv.COLOR_GRAY2BGR)
                montage=cv.hconcat([bgr_montage, blue_viz, yellow_viz, patch])
                with_text = cv.putText(montage, f'{yc}, {bc}', (0,28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 1)
                tiles.append(tile)
                count_image_pairs.append((yc, with_text))

            g = ut.visualize_patch_grid(tiles)
            self.slideshow_pairs.append((g, 'red outlined: nontile, magenta outlined: blank'))

            # count_image_pairs.sort(key=lambda t: t[0])
            # self.slideshow_pairs.extend([(p,f'{i} ({c})') for i,(c,p) in enumerate(count_image_pairs)])

        return is_tile, is_blank


    def _binarize(patches: list[cv.Mat]) -> list[cv.Mat]:
        binarized = []
        for p in patches:
            lab = cv.cvtColor(p, cv.COLOR_BGR2LAB)
            _, _, b = cv.split(lab)
            # Otsu on b channel: high b -> white (255), low b -> black (0)
            _, binary = cv.threshold(b, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            binarized.append(binary)
        return binarized


    def segment_tiles(self, proc: ty.PreprocessedImage) -> ty.TileSegmentation:

        raw_contours, _ = cv.findContours(proc.pixels, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        filtered_contours, rects = self._filter_contours(proc, raw_contours)

        if self.generate_debug_visuals:
            I = proc.original.pixels.copy()
            J = I.copy()
            K = I.copy()

            cv.drawContours(I, raw_contours, -1, (255,0,255), 4)
            cv.drawContours(J, filtered_contours, -1, (255,0,255), 4)

            bps = [np.intp(cv.boxPoints(r.as_tuple())) for r in rects]
            cv.drawContours(K, bps, -1, (255,255,0), 4)

            dbg = ut.stitch([I,J,K])

            self.slideshow_pairs.append((dbg, 'raw contours | filtered contours | min area rects'))

        if self.generate_debug_visuals:
            img = proc.original.pixels.copy()
            for ctr in raw_contours:

                pass

        patches = [Pipeline._extract_image_patch(proc.original.pixels, r) for r in rects]

        segments = [ty.ImageSegment(patch=p, rect=r) for p,r in zip(patches, rects) if p is not None]

        return ty.TileSegmentation(preprocessed_image=proc, segments=segments)


    def classify_tiles(self,seg: ty.TileSegmentation) -> ty.ImageClassification:
        # reject non-tiles
        patches = [s.patch for s in seg.segments]

        if self.generate_debug_visuals:
            g = ut.visualize_patch_grid(patches)
            self.slideshow_pairs.append((g, 'all patches'))

        is_tile_mask, is_blank_mask = self._detect_nontiles_and_blanks(patches)

        binarized = Pipeline._binarize(patches)

        classified_segments: list[ty.ClassifiedImageSegment] = []

        # grids = []
        num_grids_to_get = 3

        for is_tile, is_blank, binarized, segment in zip(is_tile_mask, is_blank_mask, binarized, seg.segments):
            if not is_tile: continue

            if is_blank:
                classified = ty.ClassifiedImageSegment(
                    segment=segment,
                    label='blank',
                    label_match_score=0,
                    word_id=-1,
                    score_visual=np.zeros((32,32,3), dtype=np.uint8),
                    grid_visual=np.zeros((32,32,3), dtype=np.uint8)
                )
                classified_segments.append(classified)
            else:
                classification = self.classifier.classify(binarized)
                classified = ty.ClassifiedImageSegment(
                    segment=segment,
                    label=classification.label,
                    label_match_score=classification.score,
                    word_id=-1,
                    score_visual=classification.visualization,
                    grid_visual=classification.grid
                )
                classified_segments.append(classified)
                if self.generate_debug_visuals and num_grids_to_get > 0:
                    num_grids_to_get -= 1
                    self.slideshow_pairs.append((classification.grid, ''))

        return ty.ImageClassification(preprocessed_image=seg.preprocessed_image, classified_segments=classified_segments)

    def evaluate(self, cla: ty.ImageClassification):
        path = cla.preprocessed_image.original.filepath
        print(f'evaluating classification for "{path}"')
        eva = self.evaluator.evaluate(path, cla)

        viz = cla.preprocessed_image.original.pixels.copy()

        grids: list[cv.Mat] = []

        for quality, seg in zip(eva.qualities, cla.classified_segments):
            rect = seg.segment.rect
            color = (255, 255, 255)
            text = ''
            if quality.non_tile:
                color = (0, 255, 255)
            elif quality.expected_label == quality.actual_label:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
                text = f'got {quality.actual_label.upper()}, expected {quality.expected_label.upper()}'

            box_points = np.intp(cv.boxPoints(rect.as_tuple()))

            cv.drawContours(viz, [box_points], -1, color, 5)
            if text != '':
                offset = 100
                text_anchor = (int(seg.segment.rect.cx), int(seg.segment.rect.cy) + offset)
                viz=cv.putText(viz, text, text_anchor, cv.FONT_HERSHEY_DUPLEX, 2, (0,0,0), 12)
                viz=cv.putText(viz, text, text_anchor, cv.FONT_HERSHEY_DUPLEX, 2, color, 3)
                grids.append(seg.grid_visual)

        if self.generate_debug_visuals:
            self.slideshow_pairs.append((viz, f'evaluation (accuracy={eva.accuracy:.2f})'))
            self.slideshow_pairs.extend([(g, f'g {i}') for i,g in enumerate(grids)])

        print(f'Accuracy: {eva.accuracy}')

    def visualize_output(self,cla: ty.ImageClassification) -> ty.ImageClassification:
        I = cla.preprocessed_image.original.pixels.copy()
        for c in cla.classified_segments:
            rect = c.segment.rect

            box_points = np.intp(cv.boxPoints(rect.as_tuple()))
            cv.drawContours(I, [box_points], -1, (255,255,0), 5)
            if c.label != 'blank':
                x = int(rect.cx)
                y = int(rect.cy)
                offset = 50
                I=cv.putText(I, c.label.upper(), (x,y+offset), cv.FONT_HERSHEY_DUPLEX, 2, (0,0,0), 12)
                I=cv.putText(I, c.label.upper(), (x,y+offset), cv.FONT_HERSHEY_DUPLEX, 2, (255,255,0), 3)

        self.slideshow_pairs.append((I, 'output'))

app = typer.Typer()

@app.command()
def process(img_paths: list[str]):
    images: list[ty.Image] = []
    for path in img_paths:
        pixels = cv.imread(path)
        images.append(ty.Image(pixels, path))

    classifier = ocr.TemplateClassifier(template_directory=TEMPLATE_DIR)
    evaluator = ocr.ClassificationEvaluator(label_data_path=LABEL_DATA_PATH)
    dbscan = DBSCAN(eps=0.12, min_samples=3)

    pipeline = Pipeline(classifier, evaluator, dbscan)
    pipeline.generate_debug_visuals = True

    for image in images:
        print(f'processing "{image.filepath}"')
        preprocessed = pipeline.preprocess(image)
        tiles = pipeline.segment_tiles(preprocessed)
        classified = pipeline.classify_tiles(tiles)
        if pipeline.evaluator.has_data_for(image.filepath):
            pipeline.evaluate(classified)
        pipeline.visualize_output(classified)

    ut.slideshow(pipeline.slideshow_pairs)


if __name__ == "__main__":
    import sys
    print(sys.argv[1:])

    # process(sys.argv[1:])
    app()
