# imgpersp

## 题面（可直接粘贴）

透视校正（单应矩阵求解 + 重采样）。约束：单应从四对点用 DLT 求解且重投影误差 ≤1e-6；矩阵可逆（行列式非零）且 H 与 H·k 等价（尺度不变，≤1e-9）；校正后直线仍为直线（共线性残差 ≤1e-6）；100 万像素不超过 900 ms；非法点对可区分报错。 工作目录为仓库内的 imgpersp/。 验收：cd imgpersp && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpersp && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
