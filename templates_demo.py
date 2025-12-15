import cv2 as cv
import utils.utils as ut
import sys

img_paths = sys.argv[1:]

imgs = [cv.imread(p) for p in img_paths]

ut.slideshow([(
    ut.stitch(imgs, seperator_width=4),
    'templates'
)])
