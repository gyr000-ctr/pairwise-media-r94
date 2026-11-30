# imgskew

## 题面（可直接粘贴）

倾斜校正（Hough 角度 + 反向重采样）。约束：角度估计与真值差 ≤0.5 度；反向重采样用双线性且与解析式 ≤1e-6；旋转后图像边界不留空（环回或裁剪二选一并标记）；纯平移图像角度估计为 0（≤0.5 度）；100 万像素不超过 900 ms；非法角度范围可区分报错。 工作目录为仓库内的 imgskew/。 验收：cd imgskew && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgskew && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
