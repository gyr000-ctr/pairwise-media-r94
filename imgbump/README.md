# imgbump

## 题面（可直接粘贴）

凹凸贴图生成（Sobel 梯度 + 强度）。约束：梯度由中心差分给出且与解析式 ≤1e-9；法线归一化后单位长度（≤1e-9）且 z 分量为正；强度 0 时法线为 (0,0,1)（≤1e-12）；强度单调影响倾角；100 万像素不超过 700 ms；非法强度可区分报错。 工作目录为仓库内的 imgbump/。 验收：cd imgbump && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbump && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
