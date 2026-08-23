from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import OpenVideoDiffusion, TextConditioner


class VideoFolderDataset(Dataset):
    """Starter dataset interface.

    Each .pt file should contain a float tensor shaped [3, T, H, W] in [-1, 1].
    A production dataset should pair each video with a licensed text caption.
    """

    def __init__(self, root: str):
        self.files = sorted(Path(root).glob("*.pt"))
        if not self.files:
            raise RuntimeError(f"No .pt videos found in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        video = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        if video.ndim != 4:
            raise ValueError("Expected [3,T,H,W] tensor")
        caption = "video"
        return video.float().clamp(-1, 1), caption


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint", default="checkpoint.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = VideoFolderDataset(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = OpenVideoDiffusion().to(device)
    conditioner = TextConditioner().to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(conditioner.parameters()), lr=args.lr
    )

    model.train()
    conditioner.train()
    for epoch in range(args.epochs):
        for video, captions in loader:
            video = video.to(device)
            tokens = torch.zeros(video.size(0), 32, dtype=torch.long, device=device)
            cond = conditioner(tokens)
            t = torch.rand(video.size(0), device=device)
            noise = torch.randn_like(video)
            noisy = video * (1 - t[:, None, None, None, None]) + noise * t[:, None, None, None, None]
            prediction = model(noisy, t, cond)
            loss = F.mse_loss(prediction, noise - video)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(conditioner.parameters()), 1.0
            )
            optimizer.step()

        print(f"epoch={epoch + 1} loss={loss.item():.5f}")
        torch.save({"model": model.state_dict(), "text": conditioner.state_dict()}, args.checkpoint)


if __name__ == "__main__":
    main()
