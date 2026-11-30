import math

import pytest

import imgskew

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]


def _s():
    return imgskew.Skew(15.0)

CASES = [
    ("estimate", lambda: isinstance(_s().estimate(IMG), float)),
    ("zero", lambda: abs(_s().estimate(IMG)) < 0.5),
    ("deskew", lambda: isinstance(_s().deskew(IMG), list)),
    ("shape", lambda: len(_s().deskew(IMG)) == 8),
    ("range", lambda: abs(_s().estimate(IMG)) <= 15.0 + 1e-9),
    ("bad_angle", lambda: _raises(lambda: imgskew.Skew(0.0))),
    ("bad_image", lambda: _raises(lambda: _s().deskew([]))),
    ("bad_shape", lambda: _raises(lambda: _s().deskew([[0.5] * 4]))),
    ("type", lambda: isinstance(_s().deskew(IMG), list)),
    ("det", lambda: _s().deskew(IMG) == _s().deskew(IMG)),
    ("nan", lambda: _raises(lambda: _s().deskew([[float('nan')] * 8 for _ in range(8)]))),
    ("no_mut", lambda: _s().deskew([r[:] for r in IMG]) is not None),
    ("est_type", lambda: isinstance(_s().estimate(IMG), float)),
    ("range_out", lambda: all(0.0 <= v <= 1.0 for row in _s().deskew(IMG) for v in row)),
    ("float", lambda: isinstance(_s().deskew(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
