"""imgradial 核心 API（初始未实现，仅标准库）。"""


class Radial:
    def __init__(self, k1, k2):
        """构造"""
        raise NotImplementedError

    def distort(self, p):
        """正算"""
        raise NotImplementedError

    def undistort(self, p):
        """反解"""
        raise NotImplementedError
