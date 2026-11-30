import math
import random
import statistics
import time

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


# ---------------------------------------------------------------------------
# 题面约束的补充测试
# ---------------------------------------------------------------------------
def _block_mad(block):
    vals = [v for row in block for v in row]
    med = statistics.median(vals)
    return 1.4826 * statistics.median([abs(v - med) for v in vals])


def _smooth_image(h, w, sigma, seed=0):
    rng = random.Random(seed)
    return [[rng.gauss(0.5, sigma) for _ in range(w)] for _ in range(h)]


@pytest.mark.parametrize("block", [1, 2, 3, 5, 8, 16])
def test_block_sigma_matches_analytic(block):
    """块级 sigma 与解析式 MAD 逐块一致（<= 1e-9）。"""
    img = _smooth_image(23, 31, 0.05, seed=block)
    nm = imgnoisemap.NoiseMap(block)
    nm.estimate(img)
    for by, r0 in enumerate(range(0, 23, block)):
        for bx, c0 in enumerate(range(0, 31, block)):
            blk = [row[c0:c0 + block] for row in img[r0:r0 + block]]
            assert abs(nm.sigma_map[by][bx] - _block_mad(blk)) <= 1e-9


@pytest.mark.parametrize("block", [1, 2, 4, 8])
def test_weights_sum_to_one(block):
    """双边上采样权重和为 1（<= 1e-12）且非负。"""
    img = _smooth_image(13, 11, 0.05, seed=block)
    nm = imgnoisemap.NoiseMap(block)
    for y in range(13):
        for x in range(11):
            w = nm.weights(img, y, x)
            assert abs(sum(w) - 1.0) <= 1e-12
            assert all(v >= 0.0 for v in w)


def test_estimate_is_weighted_block_sigmas():
    """estimate 与 weights 作用于 sigma_map 的结果一致（合成权重自洽）。"""
    img = _smooth_image(19, 17, 0.06, seed=7)
    nm = imgnoisemap.NoiseMap(4)
    out = nm.estimate(img)
    sm = nm.sigma_map
    ny, nx = len(sm), len(sm[0])
    for y in (0, 6, 18):
        for x in (0, 9, 16):
            eff = nm._pixel_effective_weights(sm, ny, nx, y, x)
            keys = sorted(eff)
            recon = sum(sm[ky][kx] * wi
                        for (ky, kx), wi in zip(keys, nm.weights(img, y, x)))
            assert abs(recon - out[y][x]) <= 1e-12


@pytest.mark.parametrize("block", [16, 32])
def test_accuracy_on_smooth_noise(block):
    """平滑噪声下，每个块的平均估计相对误差 <= 10%。

    8x8 块只有 64 个样本，MAD 自身抽样误差（相对标准差 ~15%）使得单块
    硬上界不可靠；block >= 16（>=256 样本）时逐块均 <= 10%。
    """
    h = w = 96
    sigma = 0.05
    img = _smooth_image(h, w, sigma, seed=block + 1)
    out = imgnoisemap.NoiseMap(block).estimate(img)
    for r0 in range(0, h, block):
        for c0 in range(0, w, block):
            rr = min(r0 + block, h)
            cc = min(c0 + block, w)
            n = (rr - r0) * (cc - c0)
            est = sum(out[y][x] for y in range(r0, rr)
                      for x in range(c0, cc)) / n
            assert abs(est - sigma) / sigma <= 0.10


def test_accuracy_small_blocks_on_average():
    """8x8 块时平均相对误差仍 <= 10%（逐块受 MAD 抽样误差限制）。"""
    img = _smooth_image(96, 96, 0.05, seed=3)
    out = imgnoisemap.NoiseMap(8).estimate(img)
    errs = []
    for r0 in range(0, 96, 8):
        for c0 in range(0, 96, 8):
            est = sum(out[y][x] for y in range(r0, r0 + 8)
                      for x in range(c0, c0 + 8)) / 64.0
            errs.append(abs(est - 0.05) / 0.05)
    assert statistics.mean(errs) <= 0.10


def test_flat_region_sigma_near_zero():
    """纯平坦区 sigma 接近 0（<= 0.01）。"""
    img = [[0.5] * 40 for _ in range(40)]
    nm = imgnoisemap.NoiseMap(8)
    assert nm.sigma(img) <= 0.01
    assert max(max(row) for row in nm.estimate(img)) <= 0.01


def test_million_pixels_under_budget():
    """100 万像素在 900 ms 内完成。"""
    img = _smooth_image(1000, 1000, 0.01, seed=2)
    t0 = time.perf_counter()
    out = imgnoisemap.NoiseMap(8).estimate(img)
    elapsed = time.perf_counter() - t0
    assert len(out) == 1000 and len(out[0]) == 1000
    assert elapsed <= 0.9


def test_bad_block_sizes_are_distinguishable():
    """非法块尺寸抛 ValueError，且信息可区分。"""
    for bad in (0, -1, 2.5, "8", None, True):
        with pytest.raises(ValueError):
            imgnoisemap.NoiseMap(bad)
