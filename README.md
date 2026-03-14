# Dream Field

一个用 PyTorch 做的微型创意项目。

它会训练一个坐标神经网络，让网络去“记住”一张由程序生成的梦境风景图：夜空、月亮、山脊、发光河流和薄雾。训练结束后会把结果导出到 `artifacts/` 目录里，包含：

- `target.ppm`：程序生成的目标图像
- `prediction.ppm`：神经网络学习后的图像

## 运行方式

在当前目录执行：

```bash
conda run -n pytorch python dream_field.py
```

如果想更快或更精细，可以调整参数：

```bash
conda run -n pytorch python dream_field.py --steps 1200 --size 192 --hidden 160
```

## 项目特点

- 只依赖 PyTorch 和 Python 标准库
- 不需要下载数据集
- 每次运行都会在固定随机种子下稳定复现结果
- 训练过程会输出 loss，并自动保存作品
