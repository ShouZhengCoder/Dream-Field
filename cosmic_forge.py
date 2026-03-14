import argparse
import math
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A CUDA-first PyTorch project that trains a denoiser on synthetic nebula scenes."
    )
    parser.add_argument("--steps", type=int, default=300, help="Training steps to run.")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size per step.")
    parser.add_argument("--image-size", type=int, default=256, help="Square image size.")
    parser.add_argument("--base-channels", type=int, default=64, help="Base width of the U-Net.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=12, help="Warmup steps excluded from throughput timing.")
    parser.add_argument("--sample-every", type=int, default=100, help="How often to save a preview.")
    parser.add_argument("--save-dir", type=Path, default=Path("artifacts/cosmic_forge"), help="Output directory.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Skip image export and focus on throughput numbers.",
    )
    return parser.parse_args()


def configure_cuda(seed: int) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cosmic_forge.py. Your RTX 4090 should be visible here.")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def make_coord_grid(image_size: int, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, image_size, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    rr = torch.sqrt(xx.square() + yy.square())
    return torch.stack((xx, yy, rr), dim=0)


def make_clean_batch(batch_size: int, coord_grid: torch.Tensor) -> torch.Tensor:
    device = coord_grid.device
    _, height, width = coord_grid.shape
    x = coord_grid[0].unsqueeze(0)
    y = coord_grid[1].unsqueeze(0)
    r = coord_grid[2].unsqueeze(0)

    base = torch.zeros(batch_size, 3, height, width, device=device)

    sky_top = torch.tensor([0.02, 0.04, 0.10], device=device).view(1, 3, 1, 1)
    sky_bottom = torch.tensor([0.20, 0.05, 0.18], device=device).view(1, 3, 1, 1)
    horizon = ((y + 1.0) * 0.5).unsqueeze(1)
    base = sky_bottom * (1.0 - horizon) + sky_top * horizon

    phase = torch.rand(batch_size, 1, 1, 1, device=device) * math.tau
    swirl = 0.5 + 0.5 * torch.sin(8.0 * x.unsqueeze(1) + 6.0 * y.unsqueeze(1) + phase)
    veil = 0.5 + 0.5 * torch.cos(10.0 * r.unsqueeze(1) - 3.0 * phase)

    nebula_color = torch.rand(batch_size, 3, 1, 1, device=device) * 0.7
    nebula_mask = torch.sigmoid((swirl * veil - 0.42) * 8.0)
    base = base + nebula_mask * nebula_color * 0.8

    stars = (
        torch.rand(batch_size, 1, height, width, device=device) > 0.9975
    ).float()
    star_glow = torch.nn.functional.avg_pool2d(stars, kernel_size=3, stride=1, padding=1) * 2.5
    base = base + stars * 1.5 + star_glow

    moon_x = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.6, 0.6)
    moon_y = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.15, 0.75)
    moon_r = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.10, 0.22)
    moon_dist = torch.sqrt((x.unsqueeze(1) - moon_x).square() + (y.unsqueeze(1) - moon_y).square())
    moon = torch.exp(-((moon_dist / moon_r).square()) * 3.5)
    moon_color = torch.tensor([1.0, 0.92, 0.82], device=device).view(1, 3, 1, 1)
    base = base + moon * moon_color * 0.9

    ridge_phase = torch.rand(batch_size, 1, 1, 1, device=device) * math.tau
    ridge = -0.10 + 0.14 * torch.sin(3.6 * x.unsqueeze(1) + ridge_phase)
    ridge = ridge + 0.07 * torch.sin(10.0 * x.unsqueeze(1) + 0.4 * ridge_phase)
    mountain_mask = torch.sigmoid((ridge - y.unsqueeze(1)) * 22.0)
    mountain_color = torch.rand(batch_size, 3, 1, 1, device=device) * torch.tensor(
        [0.12, 0.16, 0.20], device=device
    ).view(1, 3, 1, 1)
    base = base * (1.0 - mountain_mask) + mountain_color * mountain_mask

    return base.clamp(0.0, 1.0)


def add_noise(clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = clean.shape[0]
    device = clean.device
    noise_level = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.05, 0.22)
    gaussian = torch.randn_like(clean) * noise_level
    speckle = torch.randn(batch_size, 1, clean.shape[2], clean.shape[3], device=device) * (noise_level * 0.35)
    noisy = clean + gaussian + speckle
    return noisy.clamp(0.0, 1.0), noise_level


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)
        return self.block(x)


class CosmicUNet(nn.Module):
    def __init__(self, base_channels: int) -> None:
        super().__init__()
        self.stem = ConvBlock(4, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.mid = ConvBlock(base_channels * 8, base_channels * 8)
        self.up1 = Up(base_channels * 8, base_channels * 4, base_channels * 4)
        self.up2 = Up(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up3 = Up(base_channels * 2, base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, noise_level: torch.Tensor) -> torch.Tensor:
        noise_map = noise_level.expand(-1, 1, x.shape[2], x.shape[3])
        x = torch.cat((x, noise_map), dim=1)
        s1 = self.stem(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        x = self.down3(s3)
        x = self.mid(x)
        x = self.up1(x, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return torch.sigmoid(self.head(x))


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = (tensor.clamp(0.0, 1.0) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)


def save_preview(path: Path, noisy: torch.Tensor, pred: torch.Tensor, clean: torch.Tensor) -> None:
    tiles = [tensor_to_image(noisy[0]), tensor_to_image(pred[0]), tensor_to_image(clean[0])]
    width, height = tiles[0].size
    canvas = Image.new("RGB", (width * 3, height))
    for index, tile in enumerate(tiles):
        canvas.paste(tile, (index * width, 0))
    canvas.save(path)


def main() -> None:
    args = parse_args()
    device = configure_cuda(args.seed)
    output_dir = args.save_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    coord_grid = make_coord_grid(args.image_size, device)

    model = CosmicUNet(args.base_channels).to(device=device, memory_format=torch.channels_last)
    model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    print(
        f"config: warmup_steps={args.warmup_steps} steps={args.steps} batch_size={args.batch_size} "
        f"image_size={args.image_size} base_channels={args.base_channels}"
    )

    model.train()
    last_noisy = None
    last_clean = None
    last_pred = None

    def run_step() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal last_noisy, last_clean, last_pred
        clean = make_clean_batch(args.batch_size, coord_grid)
        noisy, noise_level = add_noise(clean)

        noisy = noisy.contiguous(memory_format=torch.channels_last)
        clean = clean.contiguous(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(noisy, noise_level)
            l1 = nn.functional.l1_loss(pred, clean)
            edge_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            edge_target = clean[:, :, 1:, :] - clean[:, :, :-1, :]
            edge_loss = nn.functional.l1_loss(edge_pred, edge_target)
            loss = l1 + edge_loss * 0.15

        loss.backward()
        optimizer.step()
        last_noisy = noisy
        last_clean = clean
        last_pred = pred.float()
        return loss, l1

    for _ in range(args.warmup_steps):
        run_step()

    torch.cuda.synchronize()
    start_time = time.perf_counter()
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    event_start.record()

    for step in range(1, args.steps + 1):
        loss, l1 = run_step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"step {step:4d}/{args.steps} loss={loss.item():.5f} l1={l1.item():.5f}")

        if not args.benchmark and (step % args.sample_every == 0 or step == args.steps):
            save_preview(
                output_dir / f"preview_step_{step:04d}.png",
                last_noisy[:1].float(),
                last_pred[:1],
                last_clean[:1].float(),
            )

    event_end.record()
    torch.cuda.synchronize()

    elapsed_ms = event_start.elapsed_time(event_end)
    wall = time.perf_counter() - start_time
    images_per_sec = args.batch_size * args.steps / (elapsed_ms / 1000.0)
    print(f"gpu_time_ms: {elapsed_ms:.2f}")
    print(f"wall_time_s: {wall:.2f}")
    print(f"throughput_images_per_sec: {images_per_sec:.2f}")

    if not args.benchmark:
        save_preview(output_dir / "final_triptych.png", last_noisy[:1].float(), last_pred[:1], last_clean[:1].float())
        print(f"saved preview to {(output_dir / 'final_triptych.png').resolve()}")


if __name__ == "__main__":
    main()
