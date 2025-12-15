import cv2 as cv
import numpy as np

def stitch(images: list[cv.Mat], seperator_width = 40, col=255):
    assert len(images) > 0
    shape = images[0].shape
    sep = None

    if len(shape) == 3:
        h,_,d = shape
        sep = np.ones((h,seperator_width,d), dtype=images[0].dtype)
        sep *= col
    elif len(shape) == 2:
        h,_ = shape
        sep = np.ones((h,seperator_width), dtype=images[0].dtype)
        sep *= col

    to_stitch = []
    for i,img in enumerate(images):
        to_stitch.append(img)
        if i != len(images)-1:
            to_stitch.append(sep)

    return cv.hconcat(to_stitch)

def slideshow(img_caption_pairs):
    i = 0
    win = 'slideshow (hotkeys: a=prev, d=next, q=quit)'
    cv.namedWindow(win, cv.WINDOW_NORMAL)

    while True:
        img, caption = img_caption_pairs[i]
        caption = f"[{i+1}/{len(img_caption_pairs)}] {caption}"
        cv.setWindowTitle(win, caption)
        cv.imshow(win, img)

        key = cv.waitKey(50) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('a'):
            i = (i - 1) % len(img_caption_pairs)
        elif key == ord('d'):
            i = (i + 1) % len(img_caption_pairs)

    cv.destroyAllWindows()

def visualize_patch_grid(patches: list[cv.Mat], highlight=-1) -> cv.Mat:
    assert len(patches) > 0

    num_patches = len(patches)
    col_count = 10
    row_count = (num_patches + (col_count-1)) // col_count
    if row_count * col_count < num_patches: row_count += 1

    h,w,_ = patches[0].shape

    size = (h * row_count, w * col_count, 3)

    out = np.zeros(size, dtype=np.uint8)

    for i, p in enumerate(patches):
        r = i // col_count
        c = i % col_count
        out[r*h:r*h+h, c*w:c*w+w] = p

    if highlight != -1:
        hr = highlight // col_count
        hc = highlight % col_count
        out = cv.rectangle(out, (hc*w, hr*h), (hc*w+w, hr*h+h), (0,255,0), 2)

    return out