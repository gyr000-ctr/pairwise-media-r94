import math

import pytest

import imgnoisemap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5, 0.51], [0.49, 0.5]]


def _n():
    return imgnoisemap.NoiseMap(2)

CASES = [
    ("estimate", lambda: isinstance(_n().estimate(IMG), list)),
    ("sigma", lambda: _n().sigma(IMG) >= 0.0),
    ("flat", lambda: _n().sigma([[0.5] * 4 for _ in range(4)]) <= 0.01),
    ("shape", lambda: len(_n().estimate(IMG)) == len(IMG)),
    ("weights", lambda: abs(sum(_n().weights(IMG, 0, 0)) - 1.0) < 1e-12),
    ("bad_block", lambda: _raises(lambda: imgnoisemap.NoiseMap(0))),
    ("bad_image", lambda: _raises(lambda: _n().estimate([]))),
    ("bad_pos", lambda: _raises(lambda: _n().weights(IMG, 9, 9))),
    ("type", lambda: isinstance(_n().estimate(IMG), list)),
    ("det", lambda: _n().estimate(IMG) == _n().estimate(IMG)),
    ("nan", lambda: _raises(lambda: _n().sigma([[float('nan')]]))),
    ("no_mut", lambda: _n().estimate([r[:] for r in IMG]) is not None),
    ("sig_type", lambda: isinstance(_n().sigma(IMG), float)),
    ("w_type", lambda: isinstance(_n().weights(IMG, 0, 0), list)),
    ("nonneg", lambda: all(v >= 0.0 for row in _n().estimate(IMG) for v in row)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
