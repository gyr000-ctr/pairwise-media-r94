"""imgskew 核心 API（初始未实现，仅标准库）。"""


class Skew:
    def __init__(self, max_angle):
        """构造"""
        raise NotImplementedError

    def estimate(self, image):
        """角度估计"""
        raise NotImplementedError

    def deskew(self, image):
        """校正"""
        raise NotImplementedError
