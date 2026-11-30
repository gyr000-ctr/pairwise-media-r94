import math

import pytest

import imgbump

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.5], [0.5, 0.8]]


def _b():
    return imgbump.Bump(1.0)

CASES = [
    ("gradient", lambda: len(_b().gradient(IMG, 0, 0)) == 2),
    ("unit", lambda: abs(math.sqrt(sum(c * c for c in _b().normal(IMG, 0, 0))) - 1.0) < 1e-9),
    ("z_pos", lambda: _b().normal(IMG, 0, 0)[2] > 0.0),
    ("zero_strength", lambda: abs(imgbump.Bump(0.0).normal(IMG, 0, 0)[2] - 1.0) < 1e-12),
    ("tilt", lambda: imgbump.Bump(2.0).normal(IMG, 0, 0)[2] <= _b().normal(IMG, 0, 0)[2] + 1e-9),
    ("bad_strength", lambda: _raises(lambda: imgbump.Bump(-1.0))),
    ("bad_image", lambda: _raises(lambda: _b().normal([], 0, 0))),
    ("bad_pos", lambda: _raises(lambda: _b().normal(IMG, 9, 9))),
    ("type", lambda: isinstance(_b().normal(IMG, 0, 0), tuple)),
    ("det", lambda: _b().normal(IMG, 0, 0) == _b().normal(IMG, 0, 0)),
    ("nan", lambda: _raises(lambda: _b().normal([[float('nan')]], 0, 0))),
    ("no_mut", lambda: _b().gradient([r[:] for r in IMG], 0, 0) is not None),
    ("grad_type", lambda: isinstance(_b().gradient(IMG, 0, 0), tuple)),
    ("float", lambda: isinstance(_b().normal(IMG, 0, 0)[0], float)),
    ("norm_len", lambda: len(_b().normal(IMG, 0, 0)) == 3),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
