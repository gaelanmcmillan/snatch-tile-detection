from dataclasses import dataclass
import cv2 as cv

@dataclass
class RotatedRect:
    cx: float
    cy: float
    w: float
    h: float
    angle: float

    def __init__(self, cv_rotated_rect: tuple[tuple[float,float], tuple[float,float], float]):
        (cx,cy), (w,h), angle = cv_rotated_rect
        self.cx = cx
        self.cy = cy
        self.w = w
        self.h = h
        self.angle = angle

    def as_tuple(self) -> tuple[tuple[float,float], tuple[float,float], float]:
        return ((self.cx, self.cy), (self.w, self.h), self.angle)

@dataclass
class Image:
    pixels: cv.Mat
    filepath: str

@dataclass
class PreprocessedImage:
    original: Image
    pixels: cv.Mat

@dataclass
class ImageSegment:
    patch: cv.Mat
    rect: RotatedRect

@dataclass
class TileSegmentation:
    preprocessed_image: PreprocessedImage
    segments: list[ImageSegment]

@dataclass
class ClassifiedImageSegment:
    segment: ImageSegment
    label: str # a-z or 'blank'
    label_match_score: float
    word_id: int # -1 if free, positive otherwise
    score_visual: cv.Mat
    grid_visual: cv.Mat

@dataclass
class ImageClassification:
    preprocessed_image: PreprocessedImage
    classified_segments: list[ClassifiedImageSegment]

@dataclass
class SnatchBoardState:
    tile_count: int
    free_tiles: dict[str, int]
    words: list[str]