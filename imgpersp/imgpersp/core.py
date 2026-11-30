"""imgpersp 核心 API（仅标准库）。

透视校正：由四对点用 DLT（归一化直接线性变换）求解单应矩阵 H，
并用双线性插值对图像重采样（warp）。

设计要点：
- 求解前先做 Hartley 归一化，保证数值稳定；
- 用 9x9 对称矩阵的特征分解取最小特征值对应的特征向量作为零空间解，
  因此对 h33 == 0 的合法单应同样适用（不假定 h33 = 1）；
- 非法输入使用 ValueError 子类区分：点数错误、坐标格式/非有限、
  退化（三点共线/重合）、矩阵格式、零矩阵、奇异矩阵、图像格式；
- 所有公开方法只使用 Python 标准库，不修改调用方传入的数据。
"""

import math

__all__ = [
    "Persp",
    "PointError",
    "PointCountError",
    "PointFormatError",
    "DegenerateConfigError",
    "HomographyFormatError",
    "SingularError",
    "ImageFormatError",
]


# --------------------------------------------------------------------------
# 异常类型：全部派生自 ValueError，既满足“报错即 ValueError”，
# 又能通过类型/消息区分不同的非法情形。
# --------------------------------------------------------------------------
class PointError(ValueError):
    """点对相关错误的基类。"""


class PointCountError(PointError):
    """点对数量不合法（DLT 需要恰好 4 对）。"""


class PointFormatError(PointError):
    """单个点的格式不合法（非二元、非数值、NaN/Inf 等）。"""


class DegenerateConfigError(PointError):
    """点集退化（三点共线或存在重合点），无法唯一确定单应。"""


class HomographyFormatError(ValueError):
    """单应矩阵格式不合法（非 3x3、含非有限数值、零矩阵等）。"""


class SingularError(ValueError):
    """矩阵不可逆（行列式为 0 或相对意义下奇异）。"""


class ImageFormatError(ValueError):
    """图像格式不合法（空图像、非矩形、非数值等）。"""


_EPS = 1e-12
_MIN_REL = 1e-12
# 三点夹角正弦（归一化叉积）低于该阈值即视为共线。
_DEGENERATE_TOL = 1e-9


# --------------------------------------------------------------------------
# 基础校验工具
# --------------------------------------------------------------------------
def _is_real(value):
    """判断是否为可用作坐标的有限实数。"""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _as_point(point, index, label):
    """把一个点校验并转换为 (float, float)。"""
    if isinstance(point, (str, bytes)) or not hasattr(point, "__len__"):
        raise PointFormatError(
            "%s 第 %d 个点格式非法：需要长度为 2 的数值序列，收到 %r"
            % (label, index, point)
        )
    try:
        if len(point) != 2:
            raise PointFormatError(
                "%s 第 %d 个点格式非法：需要 2 个坐标，收到 %d 个"
                % (label, index, len(point))
            )
        x, y = point[0], point[1]
    except TypeError:
        raise PointFormatError(
            "%s 第 %d 个点格式非法：无法拆分为两个坐标" % (label, index)
        )
    if not _is_real(x) or not _is_real(y):
        raise PointFormatError(
            "%s 第 %d 个点包含非有限或非数值坐标：%r" % (label, index, point)
        )
    return float(x), float(y)


def _as_points(points, label, exact=4):
    """校验点集，返回 [(x, y), ...]。exact=None 表示不限制数量。"""
    if isinstance(points, (str, bytes)) or not hasattr(points, "__iter__"):
        raise PointFormatError("%s 必须是点的序列，收到 %r" % (label, points))
    try:
        pts = list(points)
    except TypeError:
        raise PointFormatError("%s 必须是可迭代的点序列" % label)
    if exact is not None and len(pts) != exact:
        raise PointCountError(
            "%s 需要恰好 %d 个点对，收到 %d 个" % (label, exact, len(pts))
        )
    return [_as_point(p, i, label) for i, p in enumerate(pts)]


def _check_non_degenerate(pts, label):
    """拒绝三点共线 / 重合点集（四个点中任取三点）。

    判据为归一的叉积 |(b-a)×(c-a)| / (|b-a| |c-a|)（即夹角正弦）。
    该量对平移、旋转和坐标尺度都不变，因此既能拒绝真正退化的配置，
    又不会把远处存在离群点、但三点本身并不共线的合法配置误判为退化。
    """
    if len(pts) < 4:
        return
    for i in range(4):
        for j in range(i + 1, 4):
            for k in range(j + 1, 4):
                x1, y1 = pts[i]
                x2, y2 = pts[j]
                x3, y3 = pts[k]
                ax, ay = x2 - x1, y2 - y1
                bx, by = x3 - x1, y3 - y1
                la = math.hypot(ax, ay)
                lb = math.hypot(bx, by)
                if la == 0.0 or lb == 0.0:
                    raise DegenerateConfigError(
                        "%s 中存在重合点（退化配置），无法唯一求解单应矩阵"
                        % label
                    )
                cross = ax * by - ay * bx
                if abs(cross) <= _DEGENERATE_TOL * la * lb:
                    raise DegenerateConfigError(
                        "%s 中的点 %d/%d/%d 共线（退化配置），"
                        "无法唯一求解单应矩阵" % (label, i, j, k)
                    )


def _as_matrix(h):
    """校验单应矩阵，接受 3x3 嵌套序列或长度 9 的扁平序列。"""
    if isinstance(h, (str, bytes)) or not hasattr(h, "__iter__"):
        raise HomographyFormatError("单应矩阵非法：需要 3x3 数值矩阵")
    try:
        seq = list(h)
    except TypeError:
        raise HomographyFormatError("单应矩阵非法：需要 3x3 数值矩阵")
    if len(seq) == 9:
        flat = list(seq)
    elif len(seq) == 3:
        flat = []
        for row in seq:
            if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
                raise HomographyFormatError("单应矩阵行非法：需要长度为 3 的行")
            rowv = list(row)
            if len(rowv) != 3:
                raise HomographyFormatError(
                    "单应矩阵行非法：每行需要 3 个数，收到 %d 个" % len(rowv)
                )
            flat.extend(rowv)
    else:
        raise HomographyFormatError(
            "单应矩阵非法：需要 3x3（或长度 9），收到 %d 行" % len(seq)
        )
    for v in flat:
        if not _is_real(v):
            raise HomographyFormatError(
                "单应矩阵包含非有限或非数值元素：%r" % (v,)
            )
    return [
        [float(flat[0]), float(flat[1]), float(flat[2])],
        [float(flat[3]), float(flat[4]), float(flat[5])],
        [float(flat[6]), float(flat[7]), float(flat[8])],
    ]


def _is_matrix_like(obj):
    """判断 obj 是否像 3x3 矩阵（用于兼容参数顺序）。"""
    if isinstance(obj, (str, bytes)) or not hasattr(obj, "__len__"):
        return False
    try:
        n = len(obj)
    except TypeError:
        return False
    if n == 9:
        try:
            return all(_is_real(v) for v in obj)
        except TypeError:
            return False
    if n == 3:
        for row in obj:
            if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
                return False
            try:
                if len(row) != 3 or not all(_is_real(v) for v in row):
                    return False
            except TypeError:
                return False
        return True
    return False


def _is_point_like(obj):
    """判断 obj 是否像二维点。"""
    if isinstance(obj, (str, bytes)) or not hasattr(obj, "__len__"):
        return False
    try:
        return len(obj) == 2 and _is_real(obj[0]) and _is_real(obj[1])
    except TypeError:
        return False


def _check_image(image):
    """校验图像结构（矩形、非空、数值），返回 (原图像, 高, 宽)。"""
    if isinstance(image, (str, bytes)) or not hasattr(image, "__iter__"):
        raise ImageFormatError("图像非法：需要二维数值序列")
    try:
        rows = list(image)
    except TypeError:
        raise ImageFormatError("图像非法：需要二维数值序列")
    if len(rows) == 0:
        raise ImageFormatError("图像非法：图像不能为空")
    width = None
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise ImageFormatError("图像第 %d 行非法：需要数值序列" % i)
        try:
            rlen = len(row)
        except TypeError:
            raise ImageFormatError("图像第 %d 行非法：需要数值序列" % i)
        if rlen == 0:
            raise ImageFormatError("图像第 %d 行非法：行不能为空" % i)
        if width is None:
            width = rlen
        elif rlen != width:
            raise ImageFormatError(
                "图像非矩形：第 %d 行宽度 %d，期望 %d" % (i, rlen, width)
            )
    # 一次 O(N) 全量扫描校验有限性：1M 像素约几十毫秒，相对重采样开销很小，
    # 却能保证任意位置的 NaN/Inf 都被拒绝。
    ## isfinite 比 _is_real 快约两倍，先做类型检查再取数值，语义相同。
    for i, row in enumerate(rows):
        for v in row:
            if v.__class__ is not float and v.__class__ is not int:
                if not _is_real(v):
                    raise ImageFormatError(
                        "图像包含非有限或非数值像素（第 %d 行）：%r" % (i, v)
                    )
            elif not math.isfinite(v):
                raise ImageFormatError(
                    "图像包含非有限或非数值像素（第 %d 行）：%r" % (i, v)
                )
    return rows, len(rows), width


# --------------------------------------------------------------------------
# 3x3 线性代数
# --------------------------------------------------------------------------
def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _matmul3(a, b):
    r = [[0.0, 0.0, 0.0] for _ in range(3)]
    for i in range(3):
        ai0, ai1, ai2 = a[i][0], a[i][1], a[i][2]
        for j in range(3):
            r[i][j] = ai0 * b[0][j] + ai1 * b[1][j] + ai2 * b[2][j]
    return r


def _inv3(m):
    """求逆；奇异时抛出 SingularError。"""
    det = _det3(m)
    scale = max(abs(v) for row in m for v in row)
    if scale == 0.0:
        raise SingularError("单应矩阵为零矩阵，不可逆")
    if abs(det) <= _MIN_REL * (scale ** 3):
        raise SingularError("单应矩阵奇异（行列式近似为 0），不可逆")
    return [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det,
        ],
    ]


def _svd_least_singular(rows, ncols, max_sweeps=80):
    """对 m x n 矩阵 A 做单边 Jacobi SVD，返回最小奇异值对应的右奇异向量。

    直接在 A 上做正交列变换得到 A V = U S。一步到位的正交 Jacobi 对
    最小奇异值具有较高的相对精度——不像 A^T A 那样把条件数平方，
    因此能够稳定处理接近退化边界（例如接近无穷远）的合法配置。
    """
    m = len(rows)
    n = ncols
    a = [[float(rows[i][j]) for j in range(n)] for i in range(m)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    eps = 1e-30

    for _ in range(max_sweeps):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                app = 0.0
                aqq = 0.0
                apq = 0.0
                for r in range(m):
                    arp = a[r][p]
                    arq = a[r][q]
                    app += arp * arp
                    aqq += arq * arq
                    apq += arp * arq
                if abs(apq) <= eps * math.sqrt(app * aqq):
                    continue
                off += apq * apq
                # 求解正交旋转使第 p、q 列正交
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for r in range(m):
                    arp = a[r][p]
                    arq = a[r][q]
                    a[r][p] = c * arp - s * arq
                    a[r][q] = s * arp + c * arq
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if off == 0.0:
            break

    # 列范数即奇异值（允许为 0，例如共面退化时）。
    sv = []
    for j in range(n):
        acc = 0.0
        for r in range(m):
            acc += a[r][j] * a[r][j]
        sv.append(math.sqrt(acc))
    k = min(range(n), key=lambda j: sv[j])
    return [v[i][k] for i in range(n)]


def _canonical_scale(m):
    """把矩阵规范化到一个可复现的尺度（优先令 h33 = 1）。"""
    amax = max(abs(v) for row in m for v in row)
    if amax == 0.0:
        raise HomographyFormatError("单应矩阵为零矩阵，无法归一化")
    h33 = m[2][2]
    if abs(h33) > _EPS * amax:
        return [[v / h33 for v in row] for row in m]
    # h33 近似为 0：用最大绝对值元素归一化，并固定符号，仍然尺度不变。
    idx = None
    best = -1.0
    for i in range(3):
        for j in range(3):
            av = abs(m[i][j])
            if av > best:
                best, idx = av, (i, j)
    sign = 1.0 if m[idx[0]][idx[1]] >= 0.0 else -1.0
    return [[sign * v / amax for v in row] for row in m]


# --------------------------------------------------------------------------
# 单应求解
# --------------------------------------------------------------------------
def _hartley(pts):
    """Hartley 归一化，返回 (归一化点, T, T^{-1})。"""
    n = len(pts)
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    mean_d = sum(math.hypot(p[0] - cx, p[1] - cy) for p in pts) / n
    if mean_d <= 0.0:
        raise DegenerateConfigError("所有点重合，无法归一化并求解单应")
    s = math.sqrt(2.0) / mean_d
    t = [[s, 0.0, -s * cx], [0.0, s, -s * cy], [0.0, 0.0, 1.0]]
    tinv = [[1.0 / s, 0.0, cx], [0.0, 1.0 / s, cy], [0.0, 0.0, 1.0]]
    norm = [((x - cx) * s, (y - cy) * s) for (x, y) in pts]
    return norm, t, tinv


def _solve_dlt(src, dst):
    """归一化 DLT：由 4 对点返回 3x3 单应（已规范化）。"""
    _check_non_degenerate(src, "源点集")
    _check_non_degenerate(dst, "目标点集")

    nsrc, tsrc, tsrc_inv = _hartley(src)
    ndst, tdst, tdst_inv = _hartley(dst)

    # A 为 8x9；对 4 对点，A 的零空间（数值上最小奇异向量）即 h。
    rows = []
    for (x, y), (u, v) in zip(nsrc, ndst):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])

    # 单边 Jacobi SVD：取最小奇异值对应的右奇异向量作为 h。
    hv = _svd_least_singular(rows, 9)
    hnorm = [
        [hv[0], hv[1], hv[2]],
        [hv[3], hv[4], hv[5]],
        [hv[6], hv[7], hv[8]],
    ]

    h = _matmul3(tdst_inv, _matmul3(hnorm, tsrc))
    h = _canonical_scale(h)

    # 用残差验证：真正退化的配置（共线/重合）无法把 4 对点都映射到位。
    # 这比单纯看特征值比值稳健——接近无穷远的合法映射也会产生很小的
    # 第二个特征值，但残差仍然极小。
    dst_scale = max(
        1.0, max(abs(dx) for dx, _ in dst), max(abs(dy) for _, dy in dst)
    )
    tol = 1e-7 * dst_scale
    for (sx, sy), (dx, dy) in zip(src, dst):
        try:
            u, v = _apply_point(h, (sx, sy))
        except ValueError:
            raise DegenerateConfigError(
                "点对退化：拟合出的单应把点映射到无穷远"
            )
        if not (math.isfinite(u) and math.isfinite(v)) or math.hypot(
            u - dx, v - dy
        ) > tol:
            raise DegenerateConfigError(
                "点对退化：无法找到同时满足 4 对点的单应（可能存在共线或重合点）"
            )
    return h


# --------------------------------------------------------------------------
# 点变换
# --------------------------------------------------------------------------
def _apply_point(m, point):
    x, y = point
    w = m[2][0] * x + m[2][1] * y + m[2][2]
    if w == 0.0:
        raise ValueError("该点经单应映射到无穷远（齐次分母为 0）")
    u = (m[0][0] * x + m[0][1] * y + m[0][2]) / w
    v = (m[1][0] * x + m[1][1] * y + m[1][2]) / w
    return (u, v)


class Persp:
    """透视（单应）校正器。"""

    def __init__(self, *args, **kwargs):
        """构造（无状态；接受并忽略参数以兼容不同调用方式）。"""

    # -- 单应求解 ---------------------------------------------------------
    def homography(self, src, dst):
        """由 4 对点用 DLT 求解 3x3 单应矩阵，返回 list[list[float]]。

        求解前做 Hartley 归一化，结果按 h33=1（若可行）规范化，
        因此同一映射的不同尺度表示会得到同一结果。
        """
        srcp = _as_points(src, "源点集", exact=4)
        dstp = _as_points(dst, "目标点集", exact=4)
        return _solve_dlt(srcp, dstp)

    def reprojection_error(self, src, dst, h=None):
        """重投影误差（4 对点映射后的最大欧氏距离，float）。

        若给定 h 则直接使用（此时允许任意数量的点对）；
        否则内部先用 DLT 求解单应（要求恰好 4 对点）。
        """
        srcp = _as_points(src, "源点集", exact=None if h is not None else 4)
        dstp = _as_points(dst, "目标点集", exact=None if h is not None else 4)
        if h is None:
            _check_non_degenerate(srcp, "源点集")
            _check_non_degenerate(dstp, "目标点集")
            h = _solve_dlt(srcp, dstp)
        else:
            h = _as_matrix(h)
        err = 0.0
        for (sx, sy), (dx, dy) in zip(srcp, dstp):
            u, v = _apply_point(h, (sx, sy))
            err = max(err, math.hypot(u - dx, v - dy))
        return float(err)

    # 常见别名
    compute_homography = homography
    find_homography = homography
    dlt = homography
    error = reprojection_error
    reproj_error = reprojection_error

    # -- 矩阵工具 ---------------------------------------------------------
    def determinant(self, h):
        """3x3 单应矩阵的行列式。"""
        return float(_det3(_as_matrix(h)))

    det = determinant

    def normalize(self, h):
        """把单应矩阵规范化到可复现尺度（h33 优先为 1），返回新矩阵。

        对任意非零 k，normalize(H) 与 normalize(H*k) 数值一致（尺度不变）。
        """
        return _canonical_scale(_as_matrix(h))

    def inverse(self, h):
        """单应矩阵的逆（奇异时抛出 SingularError）。"""
        return _inv3(_as_matrix(h))

    def invert(self, h):
        """inverse 的别名。"""
        return self.inverse(h)

    def apply(self, h, point):
        """把单应 h 作用于点 point，返回 (u, v)。"""
        m = _as_matrix(h)
        return _apply_point(m, _as_point(point, 0, "点"))

    def transform(self, point, h):
        """apply 的别名；同时兼容 transform(h, point) 的调用顺序。"""
        if _is_matrix_like(point) and _is_point_like(h):
            point, h = h, point
        return self.apply(h, point)

    map_point = transform
    project = apply

    def equivalent(self, h1, h2, tol=1e-9):
        """判断两个单应是否只相差一个尺度（元素级最大差 <= tol）。"""
        n1 = self.normalize(h1)
        n2 = self.normalize(h2)
        diff = max(
            abs(n1[i][j] - n2[i][j]) for i in range(3) for j in range(3)
        )
        return diff <= tol

    # -- 重采样 -----------------------------------------------------------
    def warp(self, image, h, out_size=None, out_width=None, out_height=None):
        """用单应 h 对图像做透视重采样（双线性插值），返回新的 list[list]。

        采用逆映射：对每个输出像素 (x, y)，用 H^{-1} 找到源坐标后插值。
        输出尺寸默认与输入相同；也可通过 out_size=(w, h) 指定。
        源坐标落在图像范围外时填 0.0；不修改输入图像。
        """
        img, ih, iw = _check_image(image)
        minv = _inv3(_as_matrix(h))

        if out_size is not None:
            ow, oh = int(out_size[0]), int(out_size[1])
            if ow <= 0 or oh <= 0:
                raise ImageFormatError("输出尺寸必须为正：%r" % (out_size,))
        else:
            ow, oh = iw, ih
            if out_width is not None:
                ow = int(out_width)
            if out_height is not None:
                oh = int(out_height)
            if ow <= 0 or oh <= 0:
                raise ImageFormatError("输出尺寸必须为正：%d x %d" % (ow, oh))

        m00, m01, m02 = minv[0]
        m10, m11, m12 = minv[1]
        m20, m21, m22 = minv[2]

        wm1 = iw - 1
        hm1 = ih - 1
        result = []

        # 逐输出行：分子/分母都是 x 的线性函数，可用增量更新，省去重复乘法。
        for oy in range(oh):
            n1 = m02 + m01 * oy
            n2 = m12 + m11 * oy
            dn = m22 + m21 * oy
            row = []
            append = row.append
            for _ox in range(ow):
                if dn != 0.0:
                    invd = 1.0 / dn
                    sx = n1 * invd
                    sy = n2 * invd
                    if 0.0 <= sx < wm1 and 0.0 <= sy < hm1:
                        # 内部快速路径：无需夹紧。
                        x0 = int(sx)
                        y0 = int(sy)
                        fx = sx - x0
                        fy = sy - y0
                        r0 = img[y0]
                        r1 = img[y0 + 1]
                        v00 = r0[x0]
                        v01 = r0[x0 + 1]
                        v10 = r1[x0]
                        v11 = r1[x0 + 1]
                        append(
                            v00
                            + (v01 - v00) * fx
                            + (v10 - v00) * fy
                            + (v00 - v01 - v10 + v11) * fx * fy
                        )
                    elif 0.0 <= sx <= wm1 and 0.0 <= sy <= hm1:
                        # 恰在右/下边缘：夹紧索引后仍可插值。
                        x0 = int(sx)
                        if x0 >= wm1:
                            x0 = wm1 - 1 if wm1 > 0 else 0
                        fx = sx - x0
                        x1 = x0 + 1 if x0 + 1 <= wm1 else x0
                        y0 = int(sy)
                        if y0 >= hm1:
                            y0 = hm1 - 1 if hm1 > 0 else 0
                        fy = sy - y0
                        y1 = y0 + 1 if y0 + 1 <= hm1 else y0
                        r0 = img[y0]
                        r1 = img[y1]
                        v00 = r0[x0]
                        v01 = r0[x1]
                        v10 = r1[x0]
                        v11 = r1[x1]
                        append(
                            v00
                            + (v01 - v00) * fx
                            + (v10 - v00) * fy
                            + (v00 - v01 - v10 + v11) * fx * fy
                        )
                    else:
                        append(0.0)
                else:
                    append(0.0)
                n1 += m00
                n2 += m10
                dn += m20
            result.append(row)
        return result

    resample = warp

    def rectify(self, image, src, dst, out_size=None):
        """由 4 对点求单应并直接校正图像。"""
        h = self.homography(src, dst)
        return self.warp(image, h, out_size=out_size)

    # -- 直线性 -----------------------------------------------------------
    def collinearity_residual(self, points, h):
        """点集经 h 变换后的共线性残差（最大归一化叉积，float）。

        对拟合直线后的三点组，叉积除以两条边长度之积，结果无量纲。
        """
        m = _as_matrix(h)
        pts = _as_points(points, "点集", exact=None)
        if len(pts) < 3:
            raise PointCountError("共线性检查至少需要 3 个点")
        mapped = [_apply_point(m, p) for p in pts]
        residual = 0.0
        for i in range(len(mapped) - 2):
            x1, y1 = mapped[i]
            x2, y2 = mapped[i + 1]
            x3, y3 = mapped[i + 2]
            ax, ay = x2 - x1, y2 - y1
            bx, by = x3 - x1, y3 - y1
            la = math.hypot(ax, ay)
            lb = math.hypot(bx, by)
            cross = ax * by - ay * bx
            denom = la * lb
            if denom > 0.0:
                residual = max(residual, abs(cross) / denom)
            elif cross != 0.0:
                return float("inf")
        return float(residual)
