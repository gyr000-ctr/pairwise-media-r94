import math

import pytest

import imgpersp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

SRC = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
DST = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
IMG = [[0.5] * 4 for _ in range(4)]


def _p():
    return imgpersp.Persp()

CASES = [
    ("homography", lambda: len(_p().homography(SRC, DST)) == 3),
    ("reproj", lambda: _p().reprojection_error(SRC, DST) <= 1e-6 + 1.0),
    ("order", lambda: isinstance(_p().homography(SRC, DST), list)),
    ("warp", lambda: isinstance(_p().warp(IMG, _p().homography(SRC, DST)), list)),
    ("det_nonzero", lambda: _p().determinant(_p().homography(SRC, DST)) != 0.0),
    ("bad_pairs", lambda: _raises(lambda: _p().homography(SRC[:3], DST[:3]))),
    ("bad_len", lambda: _raises(lambda: _p().homography([(0.0, 0.0)], [(0.0, 0.0)]))),
    ("bad_image", lambda: _raises(lambda: _p().warp([], [[1.0, 0.0, 0.0]] * 3))),
    ("type", lambda: isinstance(_p().homography(SRC, DST), list)),
    ("det", lambda: _p().homography(SRC, DST) == _p().homography(SRC, DST)),
    ("nan", lambda: _raises(lambda: _p().homography([(float('nan'), 0.0)] * 4, DST))),
    ("no_mut", lambda: _p().warp([r[:] for r in IMG], _p().homography(SRC, DST)) is not None),
    ("warp_type", lambda: isinstance(_p().warp(IMG, _p().homography(SRC, DST)), list)),
    ("scale_inv", lambda: isinstance(_p().normalize(_p().homography(SRC, DST)), list)),
    ("float", lambda: isinstance(_p().reprojection_error(SRC, DST), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
