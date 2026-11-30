"""imgbump 核心 API：Sobel 梯度 + 强度控制的凹凸法线贴图（仅标准库）。

梯度由 3x3 Sobel 算子（除以 8）给出，本质是沿水平/竖直方向的
中心差分加权平均；内部像素即标准中心差分，边界像素通过线性外推
取得虚拟邻居（p(-1) = 2p(0) - p(1)），因此在线性高度场上，包括
边界在内的每个像素梯度都与解析式一致。单宽/单高图像沿缺失轴的
梯度为 0。

法线由高度场梯度 (gx, gy) 与强度 strength（记为 s）构造：

    n = (-s*gx, -s*gy, 1) 经单位归一化

归一化后 z 分量恒正；s == 0 时直接返回 (0.0, 0.0, 1.0)。
强度越大，法线相对 z 轴的倾角越大（z 分量单调不增）。

为满足 100 万像素 < 700 ms 的约束，首次访问某张图像时一次性预算
整张图的梯度与法线；之后对同一图像的逐像素访问只做 O(1) 缓存
查找，热路径上不做整图重校验。
"""

import math

__all__ = [
    "Bump",
    "BumpError",
    "StrengthError",
    "ImageError",
    "PositionError",
]


class BumpError(ValueError):
    """Bump 相关错误的基类（仍是 ValueError，便于统一捕获）。"""


class StrengthError(BumpError):
    """非法强度。"""


class ImageError(BumpError):
    """非法输入图像。"""


class PositionError(BumpError):
    """非法像素坐标。"""


def _is_real_number(value):
    # bool 是 int 的子类，按非数值处理。
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Bump:
    def __init__(self, strength):
        """构造一个强度为 strength 的凹凸贴图生成器。

        strength 必须是有限的非负实数，否则抛出 StrengthError
        （它同时是 ValueError，可区分捕获）。
        """
        if not _is_real_number(strength) or not math.isfinite(strength):
            raise StrengthError("strength 必须是有限实数，得到 %r" % (strength,))
        if strength < 0.0:
            raise StrengthError("strength 必须非负，得到 %r" % (strength,))
        self.strength = float(strength)
        # 缓存键：id(image) -> 缓存条目元组；有界（最多 2 张），防止无界增长。
        self._cache = {}

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    def _validate_image(self, image):
        """校验图像并返回 (宽, 高)；非法时抛出 ImageError。"""
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise ImageError("image 必须是非空的二维序列")
        width = None
        for row in image:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ImageError("image 的每一行必须是非空序列")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ImageError("image 的各行长度必须一致（矩形网格）")
            for value in row:
                if not _is_real_number(value) or not math.isfinite(value):
                    raise ImageError("image 中的像素必须是有限实数")
        return width, len(image)

    # ------------------------------------------------------------------
    # 缓存
    #
    # 条目为固定布局的元组（热路径用下标/解包，比字典更快）：
    #   0 image, 1 width, 2 height, 3 tl, 4 br, 5 gx, 6 gy, 7 nz
    # ------------------------------------------------------------------
    def _resolve(self, image):
        """未命中路径：完整校验 + 整图预算 + 入缓存。"""
        width, height = self._validate_image(image)
        gx, gy, nz = self._precompute(image, width, height)
        entry = (
            image,                          # 强引用：id 复用时身份判定可靠，驻留上限 2 张
            width,
            height,
            image[0][0],                    # 轻量角点签名，用于发现原地改写
            image[height - 1][width - 1],
            gx,
            gy,
            nz,
        )
        self._cache[id(image)] = entry
        if len(self._cache) > 2:
            self._cache.pop(next(iter(self._cache)))
        return entry

    def _fast_entry(self, image):
        """热路径：O(1) 缓存查找，仅做轻量结构/角点签名检查。"""
        entry = self._cache.get(id(image))
        if entry is not None and entry[0] is image:
            width = entry[1]
            height = entry[2]
            try:
                if (
                    len(image) == height
                    and len(image[0]) == width
                    and image[0][0] == entry[3]
                    and image[height - 1][width - 1] == entry[4]
                ):
                    return entry
            except (IndexError, TypeError):
                pass  # 结构被破坏：落到 _resolve，由完整校验报 ImageError
        return self._resolve(image)

    def _index(self, image, x, y):
        """返回 (缓存条目, 扁平索引)；热路径为整数坐标的无异常分支。"""
        entry = self._fast_entry(image)
        width = entry[1]
        height = entry[2]
        if (
            type(x) is int
            and type(y) is int
            and 0 <= x < width
            and 0 <= y < height
        ):
            return entry, y * width + x
        x, y = self._check_position(entry, x, y)
        return entry, y * width + x

    def _check_position(self, entry, x, y):
        """热路径外的完整坐标校验，返回整数 (x, y)。"""
        width = entry[1]
        height = entry[2]
        if not _is_real_number(x) or not _is_real_number(y):
            raise PositionError("坐标必须是整数，得到 (%r, %r)" % (x, y))
        if isinstance(x, float) and not x.is_integer():
            raise PositionError("x 必须是整数坐标，得到 %r" % (x,))
        if isinstance(y, float) and not y.is_integer():
            raise PositionError("y 必须是整数坐标，得到 %r" % (y,))
        x = int(x)
        y = int(y)
        if x < 0 or y < 0 or x >= width or y >= height:
            raise PositionError(
                "坐标 (%d, %d) 越界，图像尺寸为 %dx%d" % (x, y, width, height)
            )
        return x, y

    # ------------------------------------------------------------------
    # 核心计算
    # ------------------------------------------------------------------
    def _precompute(self, image, width, height):
        """一次性预算整张图的 Sobel 梯度与法线 z 分量。

        Sobel（除以 8），以 (x, y) 为中心的 3x3 邻域：

            gx = (p(x+1,y-1) + 2 p(x+1,y) + p(x+1,y+1)
                  - p(x-1,y-1) - 2 p(x-1,y) - p(x-1,y+1)) / 8
            gy = (p(x-1,y+1) + 2 p(x,y+1) + p(x+1,y+1)
                  - p(x-1,y-1) - 2 p(x,y-1) - p(x+1,y-1)) / 8
        """
        total = width * height
        gx = [0.0] * total
        gy = [0.0] * total
        strength = self.strength
        if strength == 0.0:
            # 强度为 0：法线恒为 (0,0,1)，但梯度仍需正常计算。
            nz = None
        else:
            nz = [0.0] * total
        sqrt = math.sqrt
        x_last = width - 1
        y_last = height - 1

        def row_value(row_index, col):
            """某一真实行上、允许列越界一列的线性外推取值。"""
            if col < 0:
                return 2.0 * image[row_index][0] - image[row_index][1]
            if col >= width:
                return 2.0 * image[row_index][x_last] - image[row_index][x_last - 1]
            return image[row_index][col]

        def sample(col, row):
            """带线性外推的 3x3 邻域采样，仅用于边界环。"""
            if width == 1:
                col = 0
            if height == 1:
                row = 0
            if row < 0:
                return 2.0 * row_value(0, col) - row_value(1, col)
            if row >= height:
                return 2.0 * row_value(y_last, col) - row_value(y_last - 1, col)
            return row_value(row, col)

        # ---- 内部：无分支紧凑循环（占像素的绝大多数）----
        for j in range(1, y_last):
            up = image[j - 1]
            row = image[j]
            down = image[j + 1]
            base = j * width
            for i in range(1, x_last):
                il = i - 1
                ir = i + 1
                g_x = (
                    up[ir] + 2.0 * row[ir] + down[ir]
                    - up[il] - 2.0 * row[il] - down[il]
                ) * 0.125
                g_y = (
                    down[il] + 2.0 * down[i] + down[ir]
                    - up[il] - 2.0 * up[i] - up[ir]
                ) * 0.125
                k = base + i
                gx[k] = g_x
                gy[k] = g_y
                if nz is not None:
                    a = -strength * g_x
                    b = -strength * g_y
                    nz[k] = 1.0 / sqrt(1.0 + a * a + b * b)

        # ---- 边界环：线性外推（小图时可能覆盖全部像素）----
        border_rows = [0] if height == 1 else [0, y_last]
        border_cols = [0] if width == 1 else [0, x_last]
        border_positions = set()
        for j in border_rows:
            for i in range(width):
                border_positions.add((i, j))
        for i in border_cols:
            for j in range(height):
                border_positions.add((i, j))
        for i, j in border_positions:
            g_x = (
                sample(i + 1, j - 1) + 2.0 * sample(i + 1, j)
                + sample(i + 1, j + 1)
                - sample(i - 1, j - 1) - 2.0 * sample(i - 1, j)
                - sample(i - 1, j + 1)
            ) * 0.125
            g_y = (
                sample(i - 1, j + 1) + 2.0 * sample(i, j + 1)
                + sample(i + 1, j + 1)
                - sample(i - 1, j - 1) - 2.0 * sample(i, j - 1)
                - sample(i + 1, j - 1)
            ) * 0.125
            k = j * width + i
            gx[k] = g_x
            gy[k] = g_y
            if nz is not None:
                a = -strength * g_x
                b = -strength * g_y
                nz[k] = 1.0 / sqrt(1.0 + a * a + b * b)

        return gx, gy, nz

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def gradient(self, image, x, y):
        """返回像素 (x, y) 处的 Sobel 中心差分梯度 (gx, gy)。"""
        entry, k = self._index(image, x, y)
        return entry[5][k], entry[6][k]

    def normal(self, image, x, y):
        """返回像素 (x, y) 处的单位法线 (nx, ny, nz) 元组。

        法线已归一化、z 分量为正；强度为 0 时返回 (0.0, 0.0, 1.0)。
        """
        entry, k = self._index(image, x, y)
        nz = entry[7]
        if nz is None:  # strength == 0.0
            return 0.0, 0.0, 1.0
        z = nz[k]
        # n = (-s*gx, -s*gy, 1) * (1/|n|)，而 z = 1/|n|
        strength = self.strength
        return -strength * entry[5][k] * z, -strength * entry[6][k] * z, z
