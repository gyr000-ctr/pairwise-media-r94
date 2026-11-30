import math

import pytest

import imgradial

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _r():
    return imgradial.Radial(0.1, 0.02)

CASES = [
    ("distort", lambda: len(_r().distort((0.5, 0.5))) == 2),
    ("identity", lambda: all(abs(a - b) < 1e-12 for a, b in zip(imgradial.Radial(0.0, 0.0).distort((0.5, 0.5)), (0.5, 0.5)))),
    ("roundtrip", lambda: abs(_r().undistort(_r().distort((0.5, 0.5)))[0] - 0.5) < 1e-6),
    ("unit_r", lambda: abs(_r().distort((1.0, 0.0))[0] - 1.0) < 1e-3),
    ("residual", lambda: _r().residual((0.4, 0.4)) <= 1e-9),
    ("bad_k", lambda: _raises(lambda: imgradial.Radial(float('nan'), 0.0))),
    ("bad_p", lambda: _raises(lambda: _r().distort((0.5,)))),
    ("bad_dist", lambda: _raises(lambda: _r().distort((2.0, 0.0)))),
    ("type", lambda: isinstance(_r().distort((0.2, 0.2)), tuple)),
    ("det", lambda: _r().distort((0.2, 0.2)) == _r().distort((0.2, 0.2))),
    ("nan", lambda: _raises(lambda: _r().distort((float('nan'), 0.0)))),
    ("no_mut", lambda: _r().undistort((0.2, 0.2)) is not None),
    ("und_type", lambda: isinstance(_r().undistort((0.2, 0.2)), tuple)),
    ("res_type", lambda: isinstance(_r().residual((0.3, 0.3)), float)),
    ("float", lambda: isinstance(_r().distort((0.1, 0.1))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
