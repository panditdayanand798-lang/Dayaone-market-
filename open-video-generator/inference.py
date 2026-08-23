from __future__ import annotations

import argparse
import os
import torch
import imageio.v2 as imageio

from model import OpenVideoDiffusion, TextConditioner


def simple_tokenize(prompt: str, length: int = 32, vocab_size: int = 8192):
    # Deterministic research placeholder. Replace with a real tokenizer.
    ids = [abs(hash(word)) % vocab_size for word in prompt.lower().split()]
    ids = (ids + [0] * length)[:length]
    return torch.tensor([ids], dtype=torch.long)


def generate(prompt: str, output: str = "generated.mp4", frames: int = 8,
             height: int = 64, width: int = 64, steps: int = 20):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OpenVideoDiffusion().to(device).eval()
    text = TextConditioner().to(device).eval()

    tokens = simple_tokenize(prompt).to(device)
    with torch.no_grad():
        cond = text(tokens)
        video = torch.randn(1, 3, frames, height, width, device=device)
        # Research sampling loop. A production implementation should use a
        # calibrated diffusion scheduler and a trained checkpoint.
        for i in reversed(range(steps)):
            t = torch.full((1,), float(i) / max(steps - 1, 1), device=device)
            pred = model(video, t, cond)
            video = video - pred / steps

        video = video.clamp(-1, 1)
        video = ((video + 1) * 127.5).byte()[0]
        video = video.permute(1, 2, 3, 0).cpu().numpy()

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    imageio.mimsave(output, list(video), fps=4, codec="libx264")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--output", default="generated.mp4")
    args = parser.parse_args()
    print(generate(args.prompt, args.output))
