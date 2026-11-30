"""imgbump 核心 API（初始未实现，仅标准库）。"""


class Bump:
    def __init__(self, strength):
        """构造"""
        raise NotImplementedError

    def gradient(self, image, x, y):
        """梯度"""
        raise NotImplementedError

    def normal(self, image, x, y):
        """法线"""
        raise NotImplementedError
