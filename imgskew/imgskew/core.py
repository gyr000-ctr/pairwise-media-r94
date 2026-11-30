"""imgskew 核心实现：Hough 角度估计 + 双线性反向重采样（仅标准库）。

边界策略：环回（wrap），见 Skew.BOUNDARY_MODE。
"""

import math

__all__ = ["Skew"]


class Skew:
    """倾斜校正器。

    max_angle: 最大可估计角度（度），合法范围为 (0, 45]。
    非法角度范围抛出 ValueError（非数值类型抛出 TypeError，可区分）。
    """

    #: 边界策略标记：旋转后边界不留空，采用环回（wrap）采样。
    BOUNDARY_MODE = "wrap"

    _COARSE_STEP = 1.0   # Hough 粗搜步长（度）
    _FINE_STEP = 0.05    # Hough 细搜步长（度）
    _MAX_EDGE_POINTS = 10000   # 参与投票的边缘点上限
    _EST_MAX_PIXELS = 250000   # 角度估计时的降采样阈值（保证大图性能）

    def __init__(self, max_angle):
        if isinstance(max_angle, bool) or not isinstance(max_angle, (int, float)):
            raise TypeError(
                "max_angle must be a number, got %s" % type(max_angle).__name__
            )
        max_angle = float(max_angle)
        if not math.isfinite(max_angle):
            raise ValueError("max_angle must be finite, got %r" % max_angle)
        if not (0.0 < max_angle <= 45.0):
            raise ValueError(
                "max_angle out of range: require 0 < max_angle <= 45, got %r"
                % max_angle
            )
        self.max_angle = max_angle
        self.boundary_mode = self.BOUNDARY_MODE

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(image):
        """校验并转换为 float 的 list[list]，返回 (rows, width)。"""
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise ValueError("image must be a non-empty 2D sequence")
        rows = []
        width = None
        for row in image:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError("image rows must be non-empty sequences")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("image rows have inconsistent lengths")
            out_row = []
            for v in row:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise TypeError(
                        "pixels must be numbers, got %s" % type(v).__name__
                    )
                f = float(v)
                if not math.isfinite(f):
                    raise ValueError("pixels must be finite, got %r" % f)
                out_row.append(f)
            rows.append(out_row)
        if len(rows) < 2 or width < 2:
            raise ValueError(
                "image must be at least 2x2, got %dx%d" % (len(rows), width)
            )
        return rows, width

    # ------------------------------------------------------------------
    # 角度估计（Hough 变换）
    # ------------------------------------------------------------------
    def estimate(self, image):
        """估计图像倾斜角（度），返回 float，范围 [-max_angle, max_angle]。

        无边缘（如纯色图像）或纯平移图像返回 0.0。
        """
        img, w = self._validate(image)
        return self._estimate(img, w, len(img))

    @staticmethod
    def _edge_points(img, w, h):
        """提取边缘点：((x, y), 梯度幅值)，按幅值阈值过滤并限量。"""
        pts = []
        mags = []
        for y in range(h - 1):
            r0 = img[y]
            r1 = img[y + 1]
            fy = y + 0.5
            row_m = [abs(a - b) + abs(c - b)
                     for a, b, c in zip(r0[1:], r0, r1)]
            for x, m in enumerate(row_m):
                if m > 0.0:
                    pts.append((x + 0.5, fy))
                    mags.append(m)
        if not pts:
            return []
        thr = max(mags) * 0.3
        pts = [(p, m) for p, m in zip(pts, mags) if m >= thr]
        if len(pts) > Skew._MAX_EDGE_POINTS:
            stride = max(1, len(pts) // Skew._MAX_EDGE_POINTS)
            pts = pts[::stride]
        return pts

    @staticmethod
    def _hough_score(pts, cx, cy, angle_deg):
        """候选线方向角的 Hough 得分：rho 累加值的平方和（投影剖面方差准则）。

        投票按梯度幅值加权，并在相邻两个 rho 桶间线性分配（消除量化分裂）。
        """
        rad = math.radians(angle_deg)
        nx = -math.sin(rad)  # 线法向
        ny = math.cos(rad)
        acc = {}
        for (x, y), m in pts:
            rho = (x - cx) * nx + (y - cy) * ny
            k = int(math.floor(rho))
            f = rho - k
            w1 = m * f
            acc[k] = acc.get(k, 0.0) + (m - w1)
            acc[k + 1] = acc.get(k + 1, 0.0) + w1
        s = 0.0
        for v in acc.values():
            s += v * v
        return s

    def _estimate(self, img, w, h):
        # 大图降采样（仅用于估计，不影响精度：线仍然很长）
        if w * h > self._EST_MAX_PIXELS:
            stride = int(math.ceil(math.sqrt(w * h / self._EST_MAX_PIXELS)))
            img = [row[::stride] for row in img[::stride]]
            w = len(img[0])
            h = len(img)
            if w < 2 or h < 2:
                return 0.0

        pts = self._edge_points(img, w, h)
        if not pts:
            return 0.0
        cx = w / 2.0
        cy = h / 2.0
        ma = self.max_angle
        score = self._hough_score

        # 粗搜
        n = int(round(2.0 * ma / self._COARSE_STEP)) + 1
        best_angle = 0.0
        best_score = -1.0
        for i in range(n):
            ang = -ma + i * self._COARSE_STEP
            s = score(pts, cx, cy, ang)
            if s > best_score:
                best_score = s
                best_angle = ang

        # 细搜（粗峰附近）
        lo = max(-ma, best_angle - self._COARSE_STEP)
        hi = min(ma, best_angle + self._COARSE_STEP)
        n = int(round((hi - lo) / self._FINE_STEP)) + 1
        angles = [lo + i * self._FINE_STEP for i in range(n)]
        scores = [score(pts, cx, cy, a) for a in angles]

        # 平台质心细化：对对称平台（无倾斜/纯平移图像）给出无偏结果
        smax = max(scores)
        if smax <= 0.0:
            return 0.0
        thr = smax * 0.995
        num = 0.0
        den = 0.0
        for a, s in zip(angles, scores):
            if s >= thr:
                num += a * s
                den += s
        best_angle = num / den

        if best_angle > ma:
            best_angle = ma
        elif best_angle < -ma:
            best_angle = -ma
        return float(best_angle)

    # ------------------------------------------------------------------
    # 校正（反向重采样 + 双线性插值，边界环回）
    # ------------------------------------------------------------------
    def deskew(self, image):
        """按估计角度的反向旋转校正图像，返回新的 list[list[float]]。

        不修改输入；输出尺寸与输入一致；边界采用环回（wrap）采样，
        不留空；输出值截断到 [0.0, 1.0]。
        """
        img, w = self._validate(image)
        h = len(img)
        angle = self._estimate(img, w, h)

        if abs(angle) < 1e-12:
            # 无需旋转：直接返回截断后的浮点拷贝
            return [[min(1.0, max(0.0, v)) for v in row] for row in img]

        rad = math.radians(angle)  # 反向映射：source = center + R(angle) @ (p - center)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0

        out = []
        for y in range(h):
            dy = y - cy
            base_x = -sin_a * dy + cx
            base_y = cos_a * dy + cy
            out_row = []
            for x in range(w):
                dx = x - cx
                sx = (cos_a * dx + base_x) % w
                sy = (sin_a * dx + base_y) % h
                x0 = int(sx)
                y0 = int(sy)
                fx = sx - x0
                fy = sy - y0
                x1 = x0 + 1
                if x1 == w:
                    x1 = 0
                y1 = y0 + 1
                if y1 == h:
                    y1 = 0
                r0 = img[y0]
                r1 = img[y1]
                v = (r0[x0] * (1.0 - fx) + r0[x1] * fx) * (1.0 - fy) + (
                    r1[x0] * (1.0 - fx) + r1[x1] * fx
                ) * fy
                if v < 0.0:
                    v = 0.0
                elif v > 1.0:
                    v = 1.0
                out_row.append(v)
            out.append(out_row)
        return out
