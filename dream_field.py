import argparse
import math
from pathlib import Path

import torch
from torch import nn


def make_grid(size: int) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, size)
    xs = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def smoothstep(edge0: float, edge1: float, value: torch.Tensor) -> torch.Tensor:
    t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_target(grid: torch.Tensor) -> torch.Tensor:
    x = grid[..., 0]
    y = grid[..., 1]

    sky_top = torch.tensor([0.03, 0.06, 0.18], dtype=torch.float32)
    sky_bottom = torch.tensor([0.34, 0.16, 0.30], dtype=torch.float32)
    blend = ((y + 1.0) / 2.0).unsqueeze(-1)
    image = sky_bottom * (1.0 - blend) + sky_top * blend

    moon_dist = torch.sqrt((x - 0.42) ** 2 + (y - 0.55) ** 2)
    moon = torch.exp(-((moon_dist / 0.16) ** 2)).unsqueeze(-1)
    moon_color = torch.tensor([1.0, 0.92, 0.74], dtype=torch.float32)
    image = image + moon * moon_color * 0.9

    glow = torch.exp(-((moon_dist / 0.35) ** 2)).unsqueeze(-1)
    image = image + glow * torch.tensor([0.20, 0.15, 0.08], dtype=torch.float32)

    ridge_1 = -0.18 + 0.10 * torch.sin(2.8 * x + 0.5) + 0.06 * torch.sin(7.4 * x)
    ridge_2 = -0.45 + 0.07 * torch.sin(3.6 * x - 1.2) + 0.03 * torch.cos(10.0 * x)

    mountain_far = smoothstep(ridge_2 - 0.03, ridge_2 + 0.10, y)
    mountain_near = smoothstep(ridge_1 - 0.04, ridge_1 + 0.12, y)

    far_color = torch.tensor([0.12, 0.12, 0.22], dtype=torch.float32)
    near_color = torch.tensor([0.05, 0.08, 0.13], dtype=torch.float32)
    image = image * mountain_far.unsqueeze(-1) + far_color * (1.0 - mountain_far.unsqueeze(-1))
    image = image * mountain_near.unsqueeze(-1) + near_color * (1.0 - mountain_near.unsqueeze(-1))

    river_center = -0.65 + 0.22 * torch.sin(2.2 * x - 0.3) * torch.exp(-((x + 0.05) ** 2) / 1.8)
    river_width = 0.13 + 0.10 * (x + 1.0) / 2.0
    river_mask = 1.0 - smoothstep(river_center - river_width, river_center + river_width, y)
    shimmer = 0.5 + 0.5 * torch.sin(22.0 * x + 9.0 * y)
    river_color = torch.stack(
        (
            0.10 + 0.12 * shimmer,
            0.35 + 0.30 * shimmer,
            0.48 + 0.40 * shimmer,
        ),
        dim=-1,
    )
    image = image * (1.0 - river_mask.unsqueeze(-1)) + river_color * river_mask.unsqueeze(-1)

    mist = torch.exp(-((y + 0.28) / 0.22) ** 2).unsqueeze(-1)
    image = image + mist * torch.tensor([0.08, 0.09, 0.12], dtype=torch.float32)

    star_noise = torch.sin((x * 37.0 + y * 91.0) * math.pi)
    star_noise = star_noise * torch.sin((x * 73.0 - y * 57.0) * math.pi)
    stars = ((star_noise > 0.995) & (y > 0.05)).unsqueeze(-1)
    image = torch.where(stars, image + 0.8, image)

    return image.clamp(0.0, 1.0)


class DreamNet(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


def write_ppm(path: Path, image: torch.Tensor) -> None:
    data = (image.clamp(0.0, 1.0) * 255).to(torch.uint8).cpu()
    height, width, _ = data.shape
    with path.open("wb") as handle:
        handle.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        handle.write(data.numpy().tobytes())


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    grid = make_grid(args.size).to(device)
    target = make_target(grid).to(device)
    model = DreamNet(args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    coords = grid.reshape(-1, 2)
    pixels = target.reshape(-1, 3)

    print(f"device: {device}")
    print(f"training pixels: {coords.shape[0]}")

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(coords)
        recon_loss = nn.functional.mse_loss(prediction, pixels)

        neighbor_dx = prediction[1:] - prediction[:-1]
        smooth_loss = neighbor_dx.pow(2).mean()
        loss = recon_loss + smooth_loss * 0.002

        loss.backward()
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"step {step:4d}/{args.steps} "
                f"loss={loss.item():.6f} "
                f"recon={recon_loss.item():.6f}"
            )

    with torch.no_grad():
        final = model(coords).reshape(args.size, args.size, 3)

    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)
    write_ppm(output_dir / "target.ppm", target)
    write_ppm(output_dir / "prediction.ppm", final)

    print(f"saved target to {(output_dir / 'target.ppm').resolve()}")
    print(f"saved prediction to {(output_dir / 'prediction.ppm').resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny neural field to paint a dreamscape.")
    parser.add_argument("--size", type=int, default=160, help="Image resolution.")
    parser.add_argument("--steps", type=int, default=900, help="Training steps.")
    parser.add_argument("--hidden", type=int, default=128, help="Hidden width of the MLP.")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate.")
    parser.add_argument("--log-every", type=int, default=150, help="Logging interval.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
