"""imgradial 核心 API（仅标准库）。

坐标约定
--------
点坐标以成像视场的最大半径为 1 归一化，有效范围为单位圆盘 ``|p| <= 1``。

畸变模型
--------
::

    s(r) = (1 + k1 * r^2 + k2 * r^4) / (1 + k1 + k2)
    distort(p) = p * s(|p|)

归一化因子 ``1 + k1 + k2`` 保证 ``s(1) == 1``，即半径 1 处不缩放；而
``k1 == k2 == 0`` 时 ``s(r)`` 恒为 1，正算为逐位精确的恒等映射。

反解（牛顿迭代）
----------------
设畸变半径为 ``rd``、未畸变半径 ``r = rd * u``，要解的是 ``G(r) = rd``，其中
``G(r) = r * (1 + k1*r^2 + k2*r^4) / (1 + k1 + k2)``。消去 ``rd`` 后可写成关于
缩放因子 ``u`` 的无量纲方程::

    f(u) = u * (1 + k1 * rd^2 * u^2 + k2 * rd^4 * u^4) - (1 + k1 + k2) = 0
    f'(u) = 1 + 3 * k1 * rd^2 * u^2 + 5 * k2 * rd^4 * u^4

构造时保证 ``f'(u) > 0``（见 ``_check_monotonic``），牛顿迭代单调收敛；每次
迭代把解钳制在 ``u in [0, 1/rd]``，等价于把未畸变半径钳制在 ``[0, 1]``。
"""

import math

__all__ = [
    "Radial",
    "InvalidCoefficientError",
    "InvertibilityError",
    "InvalidPointError",
]

# 牛顿迭代收敛阈值：float64 下 |f| 已降到舍入噪声水平。
_TOL = 1e-15
# 迭代上限；对模型允许的全部系数组合，实测收敛 ≤ 8 步。
_MAX_ITER = 32


class InvalidCoefficientError(ValueError):
    """畸变系数类型错误或非有限值。"""


class InvertibilityError(ValueError):
    """系数组合使径向映射不可逆（归一化因子非正或映射非单调）。"""


class InvalidPointError(ValueError):
    """坐标非法：结构错误、非有限值或落在单位圆外。"""


def _coefficient(value, name):
    """把系数转换为有限 float，否则抛出带字段名的 InvalidCoefficientError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidCoefficientError(
            "coefficient %s is not a real number: %r" % (name, value)
        )
    try:
        out = float(value)
    except OverflowError:
        raise InvalidCoefficientError(
            "coefficient %s overflows float: %r" % (name, value)
        ) from None
    if not math.isfinite(out):
        raise InvalidCoefficientError(
            "coefficient %s is not finite: %r" % (name, value)
        )
    return out


def _point(p):
    """解析二维点，返回 (float, float)。

    float 二元组/列表走无异常的快路径（百万点量级的热路径依赖于此），
    其余输入交给 ``_validate_point`` 做精确诊断。
    """
    tp = type(p)
    if tp is tuple or tp is list:
        if len(p) == 2:
            x, y = p
            if type(x) is float and type(y) is float and x == x and y == y:
                # ``x == x`` 为假即 NaN；±inf 交给调用方的圆盘范围校验拦截。
                return x, y
    return _validate_point(p)


def _validate_point(p):
    """``_point`` 的慢路径：校验结构、类型与有限性并返回 (float, float)。"""
    if isinstance(p, (str, bytes)) or not isinstance(p, (tuple, list)):
        raise InvalidPointError("point must be a sequence of two numbers: %r" % (p,))
    if len(p) != 2:
        raise InvalidPointError(
            "point must have exactly 2 coordinates, got %d" % len(p)
        )
    x, y = p
    for v in (x, y):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InvalidPointError(
                "point coordinate is not a real number: %r" % (v,)
            )
    try:
        fx = float(x)
        fy = float(y)
    except OverflowError:
        raise InvalidPointError(
            "point coordinate overflows float: %r" % ((x, y),)
        ) from None
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise InvalidPointError("point has non-finite coordinate: %r" % ((x, y),))
    return fx, fy


def _reject_point(p, x, y):
    """批量热路径的出错分支：先精确诊断 p，再抛出越界错误。"""
    _validate_point(p)  # 结构/类型/非有限值错误在这里抛出
    raise InvalidPointError(
        "point lies outside the unit disc (r^2 = %r > 1)" % (x * x + y * y,)
    )


class Radial:
    """归一化 k1/k2 径向畸变模型。"""

    def __init__(self, k1, k2):
        """构造并校验系数；非法系数抛出可区分的 ValueError 子类。"""
        self._k1 = _coefficient(k1, "k1")
        self._k2 = _coefficient(k2, "k2")

        denom = 1.0 + self._k1 + self._k2
        if not math.isfinite(denom):
            raise InvertibilityError(
                "normalizing factor 1 + k1 + k2 is not finite: %r" % (denom,)
            )
        if denom <= 0.0:
            raise InvertibilityError(
                "model is not invertible: 1 + k1 + k2 = %r <= 0" % (denom,)
            )
        self._denom = denom
        self._inv_denom = 1.0 / denom
        self._check_monotonic()

    def _check_monotonic(self):
        """校验 f'(u) = 1 + 3*k1*t + 5*k2*t^2 > 0，t = r^2 遍历 [0, 1]。

        该二次式在 [0, 1] 上的最小值只可能出现在端点或驻点 ``t = -3k1/(10k2)``
        处，逐一检查即可，无需采样。
        """
        k1 = self._k1
        k2 = self._k2
        candidates = [0.0, 1.0]
        if k2 != 0.0:
            t = -3.0 * k1 / (10.0 * k2)
            if 0.0 < t < 1.0:
                candidates.append(t)
        for t in candidates:
            h = 1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t
            if not math.isfinite(h) or h <= 0.0:
                raise InvertibilityError(
                    "model is not monotonic on r in [0, 1] "
                    "(f' numerator = %r at r^2 = %r)" % (h, t)
                )

    def distort(self, p):
        """正算：未畸变点 -> 畸变点，返回二元组。"""
        x, y = _point(p)
        r2 = x * x + y * y
        if r2 > 1.0:
            raise InvalidPointError(
                "point lies outside the unit disc (r^2 = %r > 1)" % (r2,)
            )
        if self._k1 == 0.0 and self._k2 == 0.0:
            # 恒等映射，逐位精确。
            return (x, y)
        s = (1.0 + self._k1 * r2 + self._k2 * r2 * r2) * self._inv_denom
        return (x * s, y * s)

    def undistort(self, p):
        """反解：畸变点 -> 未畸变点，返回二元组（逐点牛顿迭代）。"""
        x, y = _point(p)
        r2 = x * x + y * y
        if r2 > 1.0:
            raise InvalidPointError(
                "point lies outside the unit disc (r^2 = %r > 1)" % (r2,)
            )
        if r2 == 0.0 or (self._k1 == 0.0 and self._k2 == 0.0):
            # 恒等模型逐位返回输入，避免牛顿迭代引入任何舍入偏差。
            return (x, y)
        k1 = self._k1
        k2 = self._k2
        denom = self._denom
        hi = 1.0 / math.sqrt(r2)
        u = 1.0
        for _ in range(_MAX_ITER):
            t = r2 * u * u
            f = u * (1.0 + k1 * t + k2 * t * t) - denom
            if -_TOL <= f <= _TOL:
                break
            df = 1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t
            if df <= 0.0:
                break
            nu = u - f / df
            if nu < 0.0:
                nu = 0.0
            elif nu > hi:
                nu = hi
            if abs(nu - u) <= 4e-16 * u:
                u = nu
                break
            u = nu
        return (x * u, y * u)

    def residual(self, p):
        """正算-反解闭环残差：``distort(undistort(p))`` 与 p 的最大绝对偏差。"""
        fx, fy = _point(p)
        ux, uy = self.undistort((fx, fy))
        dx, dy = self.distort((ux, uy))
        return max(abs(dx - fx), abs(dy - fy))

    def distort_many(self, points):
        """批量正算（百万点性能路径），返回二元组列表。

        校验逻辑与 ``distort`` 完全一致，只是把快路径内联进循环。
        """
        k1 = self._k1
        k2 = self._k2
        inv = self._inv_denom
        out = []
        append = out.append
        if k1 == 0.0 and k2 == 0.0:
            # 恒等映射逐位精确，且不受系数影响。
            for p in points:
                if type(p) is tuple and len(p) == 2 \
                        and type(p[0]) is float and type(p[1]) is float \
                        and p[0] == p[0] and p[1] == p[1]:
                    x, y = p
                    if not x * x + y * y <= 1.0:
                        _reject_point(p, x, y)
                else:
                    x, y = _point(p)
                    if x * x + y * y > 1.0:
                        raise InvalidPointError(
                            "point lies outside the unit disc (r^2 = %r > 1)"
                            % (x * x + y * y,)
                        )
                append((x, y))
            return out
        for p in points:
            if type(p) is tuple and len(p) == 2 \
                    and type(p[0]) is float and type(p[1]) is float \
                    and p[0] == p[0] and p[1] == p[1]:
                x, y = p
                r2 = x * x + y * y
                if not r2 <= 1.0:
                    _reject_point(p, x, y)
            else:
                x, y = _point(p)
                r2 = x * x + y * y
                if r2 > 1.0:
                    raise InvalidPointError(
                        "point lies outside the unit disc (r^2 = %r > 1)" % (r2,)
                    )
            s = (1.0 + k1 * r2 + k2 * r2 * r2) * inv
            append((x * s, y * s))
        return out

    def undistort_many(self, points):
        """批量反解（百万点性能路径），返回二元组列表，逐点牛顿迭代。"""
        k1 = self._k1
        k2 = self._k2
        denom = self._denom
        identity = k1 == 0.0 and k2 == 0.0
        sqrt = math.sqrt
        out = []
        append = out.append
        for p in points:
            if type(p) is tuple and len(p) == 2 \
                    and type(p[0]) is float and type(p[1]) is float \
                    and p[0] == p[0] and p[1] == p[1]:
                x, y = p
                r2 = x * x + y * y
                if not r2 <= 1.0:
                    _reject_point(p, x, y)
            else:
                x, y = _point(p)
                r2 = x * x + y * y
                if r2 > 1.0:
                    raise InvalidPointError(
                        "point lies outside the unit disc (r^2 = %r > 1)" % (r2,)
                    )
            if r2 == 0.0 or identity:
                # 恒等模型逐位返回输入，避免牛顿迭代引入任何舍入偏差。
                append((x, y))
                continue
            hi = 1.0 / sqrt(r2)
            u = 1.0
            for _ in range(_MAX_ITER):
                t = r2 * u * u
                f = u * (1.0 + k1 * t + k2 * t * t) - denom
                if -_TOL <= f <= _TOL:
                    break
                df = 1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t
                if df <= 0.0:
                    break
                nu = u - f / df
                if nu < 0.0:
                    nu = 0.0
                elif nu > hi:
                    nu = hi
                if abs(nu - u) <= 4e-16 * u:
                    u = nu
                    break
                u = nu
            append((x * u, y * u))
        return out
