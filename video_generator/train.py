import argparse
from pathlib import Path
import torch
from torch import nn
from model import DAYAVideoDenoiser, VideoConfig


def synthetic_batch(batch, channels, frames, height, width, device):
    x0 = torch.randn(batch, channels, frames, height, width, device=device)
    text = torch.randn(batch, 768, device=device)
    return x0, text


def train(steps=100, batch=2, frames=8, size=32, lr=1e-4, out='video_generator/checkpoints'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DAYAVideoDenoiser(VideoConfig()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    Path(out).mkdir(parents=True, exist_ok=True)

    model.train()
    for step in range(1, steps + 1):
        clean, text = synthetic_batch(batch, 4, frames, size, size, device)
        noise = torch.randn_like(clean)
        t = torch.rand(batch, device=device)
        alpha = (1.0 - t).view(batch, 1, 1, 1, 1)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        target = noise
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
            pred = model(noisy, t, text)
            loss = nn.functional.mse_loss(pred, target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 10 == 0:
            print(f'step={step} loss={loss.item():.5f}')
            torch.save({'model': model.state_dict(), 'step': step}, f'{out}/latest.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    args = p.parse_args()
    train(**vars(args))
