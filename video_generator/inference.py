import argparse
from pathlib import Path
import torch
from model import DAYAVideoDenoiser, VideoConfig


def generate(prompt, output='outputs/sample.pt', frames=8, size=32, steps=20, checkpoint=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DAYAVideoDenoiser(VideoConfig()).to(device).eval()
    if checkpoint and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state['model'])
    # Placeholder text embedding: replace with a licensed/compatible text encoder.
    text = torch.zeros(1, 768, device=device)
    latent = torch.randn(1, 4, frames, size, size, device=device)
    with torch.no_grad():
        for i in range(steps, 0, -1):
            t = torch.full((1,), i / steps, device=device)
            noise_pred = model(latent, t, text)
            latent = latent - noise_pred / steps
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'prompt': prompt, 'latent': latent.cpu()}, output)
    print(f'Saved latent video sample to {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prompt', required=True)
    p.add_argument('--output', default='outputs/sample.pt')
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--size', type=int, default=32)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--checkpoint')
    args = p.parse_args()
    generate(**vars(args))
