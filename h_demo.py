import cv2 as cv
import utils.utils as ut
import sys

img_paths = sys.argv[1:]

imgs = [cv.imread(p) for p in img_paths]

Hs = [cv.split(cv.cvtColor(i, cv.COLOR_BGR2HSV))[0] for i in imgs]

hstitch = ut.stitch([cv.cvtColor(h, cv.COLOR_GRAY2BGR) for h in Hs])
istitch = ut.stitch(imgs)

stack = cv.vconcat([istitch, hstitch])

ut.slideshow([(
    stack,
    'H channels'
)])
