"""imgpersp 核心 API（初始未实现，仅标准库）。"""


class Persp:
    def __init__(self,) :
        """构造"""
        raise NotImplementedError

    def homography(self, src, dst):
        """单应"""
        raise NotImplementedError

    def warp(self, image, h):
        """重采样"""
        raise NotImplementedError
