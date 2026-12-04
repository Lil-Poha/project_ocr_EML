"""Split a straight, single-column page into horizontal text strips."""

import cv2
import numpy as np


def page_lines(pixels):
    height, width = pixels.shape
    _, ink = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if min(height, width) >= 3:
        window = min(101, min(height, width) | 1)
        local = cv2.adaptiveThreshold(pixels, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, window, 15)
        ink &= local
    active = (ink != 0).sum(axis=1) >= max(2, round(width * 0.003))
    # Bridge short gaps between strokes and dots inside a text line.
    gap = max(3, round(height * 0.003) | 1)
    active = cv2.morphologyEx(active.astype(np.uint8)[:, None], cv2.MORPH_CLOSE,
                              np.ones((gap, 1), dtype=np.uint8)).ravel()
    boundaries = np.flatnonzero(np.diff(np.r_[0, active, 0]))
    for top, bottom in boundaries.reshape(-1, 2):
        if bottom - top < max(3, round(height * 0.003)):
            continue
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        if not len(columns):
            continue
        margin = max(2, (bottom - top) // 8)
        left, right = columns[0], columns[-1] + 1
        yield pixels[max(0, top - margin):bottom + margin,
                     max(0, left - margin):right + margin]
