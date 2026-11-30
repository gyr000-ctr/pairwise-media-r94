"""imgnoisemap 核心 API（仅标准库）。

噪声图估计分三步：

1. **分块 MAD**：把图像切成非重叠的 ``block x block`` 块，每块用
   样本的 MAD（中位数绝对偏差）估计噪声标准差::

       median = median(x_1..x_n)
       MAD    = median(|x_i - median|)
       sigma  = K * MAD,  K = 1.4826 = 1 / Phi^{-1}(3/4)

   结果保存在 ``self.sigma_map[by][bx]``，与解析式逐块一致（误差仅来自
   浮点舍入）。多通道像素按通道分别取 MAD，再对通道取平均。

2. **双边精修**：块级 MAD 只用到单块样本（如 8x8 块仅 64 个样本），
   随机误差较大。以每个块中心为中心，在 ``5 x 5`` 块邻域（半径 2；块
   小于 4 时用半径 1，因为此时精度本就被样本数限制，缩小邻域只提速不信
   息）上做一次双边加权平均::

       w = spatial(dy, dx) * exp(-0.5 * (d_sigma / (k * max(s_a, s_b))) ** 2)

   其中 ``spatial`` 是块中心的 Gaussian 核（sigma = 2 块），``d_sigma``
   为两块的 sigma 差，``k = 0.15``。相邻块样本互不重叠，平均后显著降低
   估计方差；对线性变化的噪声保持无偏，值域权重则让噪声水平突变的边界
   （两块异质噪声）不被过度平滑。精修在块尺度完成，开销与块数成正比。

3. **双线性上采样**：把精修后的块图按像素中心 ``(x + 0.5) / block - 0.5``
   双线性插值到逐像素。最终每个像素是各块 sigma 的加权平均，权重
   = 双线性空间权重 x 该块精修时的双边值域权重，全部归一化后和为 1。

``weights(image, y, x)`` 返回像素 ``(y, x)`` 在最终估计中作用于各块的
**合成权重**（按 ``(by, bx)`` 排序），并满足 ``sum(weights) == 1``；
``estimate`` 在该像素上的值恰好等于 ``sum(w_j * sigma_map[by_j][bx_j])``。
"""

import math

__all__ = ["NoiseMap", "MAD_TO_SIGMA", "RANGE_K"]

# 1 / Phi^{-1}(3/4)：正态分布下由 MAD 还原标准差的换算常数。
MAD_TO_SIGMA = 1.4826

# 双边值域权重系数（相对 sigma 差），越小越"保边"。
RANGE_K = 0.15

# 精修邻域半径（块）与空间核宽度（块）。
_RADIUS = 2
_SPATIAL_SIGMA = 2.0


class NoiseMap:
    """基于分块 MAD 与双边上采样的噪声图估计器。"""

    def __init__(self, block):
        """构造；``block`` 必须是正整数（bool 不算），否则抛 ``ValueError``。"""
        if isinstance(block, bool) or not isinstance(block, int):
            raise ValueError("block must be a positive integer, got %r" % (block,))
        if block <= 0:
            raise ValueError("block must be a positive integer, got %r" % (block,))
        self.block = block
        # 最近一次 estimate/weights 的块级 MAD sigma 图（等于解析式）。
        self.sigma_map = []

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------
    def estimate(self, image):
        """返回与 ``image`` 同形状的噪声（sigma）图。

        每个元素是与像素所在块及其邻块 sigma 的双边加权平均，非负 float。
        ``image`` 为行优先二维序列，元素可为标量或通道序列；不修改输入。
        非法图像抛 ``ValueError``。
        """
        rows, h, w, nc = self._prepare(image)
        sigma_map, ny, nx = self._block_sigmas(rows, h, w, nc)
        refined = self._refine(sigma_map, ny, nx)
        return self._upsample(refined, h, w, ny, nx)

    def sigma(self, image):
        """用整幅图像所有样本的 MAD 给出标量噪声标准差。

        逐通道做 MAD，再对通道 sigma 取平均。平坦且无噪声时返回 0。
        """
        rows, h, w, nc = self._prepare(image)
        per_channel = [self._sigma_of([v for r in rows[c] for v in r])
                       for c in range(nc)]
        return float(max(0.0, sum(per_channel) / len(per_channel)))

    def weights(self, image, y, x):
        """返回像素 ``(y, x)`` 的合成双边权重列表（按 ``(by, bx)`` 排序）。

        权重全部为正且和为 1（浮点误差 <= 1e-12）。坐标越界抛 ValueError。
        ``estimate`` 在该像素的值等于 ``sum(w_j * sigma_map[by_j][bx_j])``。
        """
        rows, h, w, nc = self._prepare(image)
        if isinstance(y, bool) or isinstance(x, bool):
            raise ValueError("position must be an integer index")
        if not isinstance(y, int) or not isinstance(x, int):
            raise ValueError("position must be an integer index")
        if not (0 <= y < h and 0 <= x < w):
            raise ValueError("position (%r, %r) out of range for %dx%d image"
                             % (y, x, h, w))
        sigma_map, ny, nx = self._block_sigmas(rows, h, w, nc)
        eff = self._pixel_effective_weights(sigma_map, ny, nx, y, x)
        return _normalize_ordered(eff)

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    def _prepare(self, image):
        """校验图像并转成 ``(rows, h, w, nc)``。

        ``rows`` 是按通道列存的 float 二维表：``rows[c][r][k]``。
        校验一次性完成：行/列形状、通道数、数值类型与有限性。
        """
        if not isinstance(image, (list, tuple)):
            raise ValueError("image must be a non-empty 2-D sequence")
        if len(image) == 0:
            raise ValueError("image must be non-empty")
        first = image[0]
        if not isinstance(first, (list, tuple)) or len(first) == 0:
            raise ValueError("image must be a non-empty 2-D sequence")
        h = len(image)
        w = len(first)
        nc = self._n_channels(first[0])
        out = [[[0.0] * w for _ in range(h)] for _ in range(nc)]
        for r in range(h):
            row = image[r]
            if not isinstance(row, (list, tuple)):
                raise ValueError("image row %d is not a sequence" % r)
            if len(row) != w:
                raise ValueError("image is ragged at row %d" % r)
            if nc == 1:
                dst = out[0][r]
                for k in range(w):
                    dst[k] = _to_float(row[k])
            else:
                for k in range(w):
                    px = row[k]
                    if not isinstance(px, (list, tuple)) or len(px) != nc:
                        raise ValueError("inconsistent channel count at row %d" % r)
                    for c in range(nc):
                        out[c][r][k] = _to_float(px[c])
        return out, h, w, nc

    @staticmethod
    def _n_channels(v):
        if isinstance(v, (list, tuple)):
            if len(v) == 0:
                raise ValueError("empty pixel")
            return len(v)
        return 1

    @staticmethod
    def _sigma_of(vals):
        """一列样本的 1.4826 * MAD。"""
        med = _median(vals)
        return MAD_TO_SIGMA * _median([abs(v - med) for v in vals])

    # ------------------------------------------------------------------
    # 1. 分块 MAD
    # ------------------------------------------------------------------
    def _block_sigmas(self, rows, h, w, nc):
        """计算并缓存块级 MAD sigma 图；返回 ``(sigma_map, ny, nx)``。"""
        b = self.block
        ny = (h + b - 1) // b
        nx = (w + b - 1) // b
        sigma_map = []
        for by in range(ny):
            r0 = by * b
            r1 = min(r0 + b, h)
            row = []
            for bx in range(nx):
                c0 = bx * b
                c1 = min(c0 + b, w)
                sig = 0.0
                for c in range(nc):
                    sig += self._block_sigma_1(rows[c], r0, r1, c0, c1)
                row.append(sig / nc)
            sigma_map.append(row)
        self.sigma_map = sigma_map
        return sigma_map, ny, nx

    @staticmethod
    def _block_sigma_1(frows, r0, r1, c0, c1):
        """单通道块：先做一次常数快速判断，再走通用 MAD。"""
        first = frows[r0][c0]
        same = True
        for r in range(r0, r1):
            for v in frows[r][c0:c1]:
                if v != first:
                    same = False
                    break
            if not same:
                break
        if same:
            # 常数块：MAD 恒为 0，无需排序。
            return 0.0
        vals = []
        for r in range(r0, r1):
            vals.extend(frows[r][c0:c1])
        med = _median(vals)
        return MAD_TO_SIGMA * _median([abs(v - med) for v in vals])

    def _refine_radius(self):
        """精修邻域半径；小块用更小的邻域（见 :meth:`_refine`）。"""
        return _RADIUS if self.block >= 4 else 1

    # ------------------------------------------------------------------
    # 2. 块尺度双边精修
    # ------------------------------------------------------------------
    def _refine(self, sigma_map, ny, nx):
        """对每个块在 ``(2*RADIUS+1)^2`` 邻域上做双边加权平均。"""
        R = self._refine_radius()
        # 常量图（如 block=1 时每块仅 1 个样本、MAD 恒为 0）无需精修。
        vmin = vmax = sigma_map[0][0]
        for row in sigma_map:
            for v in row:
                if v < vmin:
                    vmin = v
                elif v > vmax:
                    vmax = v
        if vmax <= vmin:
            return [row[:] for row in sigma_map]

        sp_flat = [_spatial(dy, dx) for dy in range(-R, R + 1)
                   for dx in range(-R, R + 1)]
        rw_k = RANGE_K
        exp = math.exp
        side = 2 * R + 1
        n_off = side * side
        # 每个块列的双边列索引（夹紧后），对全部行共享。
        cols = [[_clamp(bx + dx, nx) for _dy in range(side)
                 for dx in range(-R, R + 1)] for bx in range(nx)]
        refined = []
        for by in range(ny):
            s_row = sigma_map[by]
            # 每行在 dy 方向重复 side 次，与 cols 的排列顺序对齐。
            flat_rows = [sigma_map[_clamp(by + dy, ny)]
                         for dy in range(-R, R + 1) for _ in range(side)]
            out_row = [0.0] * nx
            for bx in range(nx):
                cs = s_row[bx]
                cidx = cols[bx]
                num = 0.0
                den = 0.0
                for j in range(n_off):
                    s = flat_rows[j][cidx[j]]
                    hi = s if s > cs else cs
                    if hi > 0.0:
                        d = (s - cs) / (rw_k * hi)
                        wt = sp_flat[j] * exp(-0.5 * d * d)
                    else:
                        wt = sp_flat[j]
                    num += wt * s
                    den += wt
                out_row[bx] = num / den if den > 0.0 else cs
            refined.append(out_row)
        return refined

    # ------------------------------------------------------------------
    # 3. 双线性上采样
    # ------------------------------------------------------------------
    def _pixel_stencil(self, y, x, ny, nx):
        """像素 ``(y, x)`` 的双线性块坐标及空间权重，返回 2x2 列表。"""
        (y0, wy0), (y1, wy1) = _axis_geom(y, ny, self.block)
        (x0, wx0), (x1, wx1) = _axis_geom(x, nx, self.block)
        return [(y0, x0, wy0 * wx0), (y0, x1, wy0 * wx1),
                (y1, x0, wy1 * wx0), (y1, x1, wy1 * wx1)]

    def _upsample(self, refined, h, w, ny, nx):
        b = self.block
        # 每列的双线性几何只与 x 有关，预计算一次。
        xgeom = [_axis_geom(x, nx, b) for x in range(w)]
        out = []
        for y in range(h):
            (y0, wy0), (y1, wy1) = _axis_geom(y, ny, b)
            r0 = refined[y0]
            r1 = refined[y1]
            row_out = []
            append = row_out.append
            for (x0, wx0), (x1, wx1) in xgeom:
                append(wy0 * (wx0 * r0[x0] + wx1 * r0[x1])
                       + wy1 * (wx0 * r1[x0] + wx1 * r1[x1]))
            out.append(row_out)
        return out

    def _pixel_effective_weights(self, sigma_map, ny, nx, y, x):
        """像素 ``(y, x)`` 对每个块的合成权重（未归一化、未排序）。

        合成：``eff_j = sum_k s_k * W_kj / sum_l W_kl``，其中 ``s_k`` 为
        双线性空间权重，``W_kj`` 为块 ``k`` 精修时块 ``j`` 的双边权重。
        """
        acc = {}
        R = self._refine_radius()
        for (ky, kx, s_k) in self._pixel_stencil(y, x, ny, nx):
            ks = sigma_map[ky][kx]
            ws = {}
            total = 0.0
            for dy in range(-R, R + 1):
                jy = _clamp(ky + dy, ny)
                for dx in range(-R, R + 1):
                    jx = _clamp(kx + dx, nx)
                    wt = (_spatial(dy, dx)
                          * _range_weight(sigma_map[jy][jx], ks))
                    ws[(jy, jx)] = ws.get((jy, jx), 0.0) + wt
                    total += wt
            if total <= 0.0 or not math.isfinite(total):
                ws = {(ky, kx): 1.0}
                total = 1.0
            for key, wt in ws.items():
                acc[key] = acc.get(key, 0.0) + s_k * wt / total
        return acc


def _to_float(x):
    """把像素标量校验并转为 float；bool 与 NaN/Inf 视为非法。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("pixel values must be real numbers")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("pixel values must be finite")
    return x


def _clamp(i, n):
    if i < 0:
        return 0
    if i >= n:
        return n - 1
    return i


def _axis_geom(i, nblocks, block):
    """单轴双线性几何：返回 ``((nb0, w0), (nb1, w1))``。"""
    c = (i + 0.5) / block - 0.5
    lo = math.floor(c)
    f = c - lo
    a = _clamp(lo, nblocks)
    d = _clamp(lo + 1, nblocks)
    return (a, 1.0 - f), (d, f)


def _spatial(dy, dx):
    """块中心间的空间权重（Gaussian，单位：块）。"""
    d2 = dy * dy + dx * dx
    return math.exp(-0.5 * d2 / (_SPATIAL_SIGMA * _SPATIAL_SIGMA))


def _range_weight(other, center):
    """双边值域权重；两值相等（或都 <= 0）时为 1。"""
    hi = other if other > center else center
    if hi <= 0.0:
        return 1.0
    d = (other - center) / (RANGE_K * hi)
    return math.exp(-0.5 * d * d)


def _normalize_ordered(eff):
    """把 ``{(by, bx): w}`` 归一化为按 ``(by, bx)`` 排序、和为 1 的列表。"""
    keys = sorted(eff)
    raw = [eff[k] for k in keys]
    total = 0.0
    for v in raw:
        total += v
    if total <= 0.0 or not math.isfinite(total):
        out = [0.0] * len(raw)
        out[0] = 1.0
        return out
    out = [v / total for v in raw[:-1]]
    # 最后一个由 1 减去其余之和，使和尽可能精确为 1；夹紧到非负以防
    # 浮点求和略微超过 1（此时和仍与 1 相差 ~1 ulp）。
    out.append(max(0.0, 1.0 - math.fsum(out)))
    return out


def _median(vals):
    """数值序列的中位数（不就地修改）。"""
    if not vals:
        raise ValueError("cannot take median of empty block")
    s = sorted(vals)
    n = len(s)
    h = n // 2
    if n & 1:
        return s[h]
    return 0.5 * (s[h - 1] + s[h])
