# Cosmic Forge

一个面向 RTX 4090 的 CUDA-first PyTorch 创意项目。

核心脚本是 [cosmic_forge.py](/home/u2023312335/project/learn/cosmic_forge.py)。它会在 GPU 上实时生成一批“星云夜空”图像，再训练一个 U-Net 去做去噪重建。整个流程默认打开了适合高端显卡的几项优化：

- `torch.compile`
- `bfloat16 autocast`
- `channels_last`
- `AdamW(fused=True)`
- `TF32`
- `cudnn.benchmark`
- 全程 GPU 上合成训练数据，避免 CPU 数据管线卡住 4090

## 推荐运行

先跑一个标准版：

```bash
conda run -n pytorch python cosmic_forge.py
```

如果你想更猛一点，可以直接上 4090 压力档：

```bash
conda run -n pytorch python cosmic_forge.py --steps 400 --batch-size 48 --image-size 320 --base-channels 80
```

训练输出会保存在 `artifacts/cosmic_forge/`，其中：

- `preview_step_XXXX.png`：阶段性结果
- `final_triptych.png`：左边是带噪输入，中间是模型输出，右边是真值

如果你想专门看吞吐，不想把 `torch.compile` 首次编译时间算进去，可以这样跑：

```bash
conda run -n pytorch python cosmic_forge.py --benchmark --warmup-steps 20 --steps 100
```

## 旧项目

仓库里还保留了之前的轻量作品 [dream_field.py](/home/u2023312335/project/learn/dream_field.py)，它更适合快速体验；如果目标是把 4090 跑热，优先使用 `cosmic_forge.py`。
