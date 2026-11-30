# imgradial

## 题面（可直接粘贴）

径向畸变校正（k1/k2 模型 + 反解）。约束：畸变模型与解析式 ≤1e-12；反解用牛顿迭代且残差 ≤1e-9；k1=k2=0 时恒等（≤1e-12）；半径 1 处不缩放（≤1e-12）；100 万像素不超过 800 ms；非法系数可区分报错。 工作目录为仓库内的 imgradial/。 验收：cd imgradial && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgradial && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
