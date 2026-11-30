"""imgnoisemap 核心 API（初始未实现，仅标准库）。"""


class NoiseMap:
    def __init__(self, block):
        """构造"""
        raise NotImplementedError

    def estimate(self, image):
        """噪声图"""
        raise NotImplementedError

    def sigma(self, image):
        """标量估计"""
        raise NotImplementedError
