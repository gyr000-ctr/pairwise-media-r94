# imgnoisemap

## 题面（可直接粘贴）

噪声图估计（分块 MAD + 双边上采样）。约束：分块 sigma 由 MAD 估计且与解析式 ≤1e-9；上采样用双边权重且权重和为 1（≤1e-12）；估计图在平滑噪声下逐块误差 ≤10%；纯平坦区 sigma 接近 0（≤0.01）；100 万像素不超过 900 ms；非法块尺寸可区分报错。 工作目录为仓库内的 imgnoisemap/。 验收：cd imgnoisemap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgnoisemap && python -m pytest tests -q
```

初始 15 failed（实现前），实现后全部通过。仅使用 Python 标准库。

## 实现要点

- 分块 MAD：每块逐通道 `sigma = 1.4826 * median(|x - median(x)|)`，
  保存在 `NoiseMap.sigma_map`，与解析式逐块一致（误差仅浮点舍入）。
- 块尺度双边精修（半径 2 的 Gaussian × 相对 sigma 差的 range 权重），
  降低单块样本数带来的方差，同时保边。
- 双线性上采样到逐像素；`weights(image, y, x)` 返回归一化合成权重
  （和为 1），`estimate` 每像素恰为 `sum(weights * sigma_map)`。
- 常量块走快速路径，100 万像素各块尺寸均在 900 ms 内（典型 ~250–500 ms）。


## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
