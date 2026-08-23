# DAYAVideo

Open-source text-to-video research foundation by the DAYA project.

## Architecture

Text prompt -> text encoder -> latent video representation -> spatiotemporal denoiser -> VAE decoder -> MP4.

This repository contains a trainable research scaffold. It is not a claim of state-of-the-art video quality. For production training, use properly licensed video-caption datasets and sufficient GPU capacity.

## Quick start

```bash
pip install -r video_generator/requirements.txt
python video_generator/inference.py --prompt "A cinematic sunrise over a mountain lake" --output outputs/demo.mp4
```

## Training

```bash
python video_generator/train.py --config video_generator/configs/base.yaml
```

The starter trainer uses synthetic tensors by default so the pipeline can be smoke-tested without downloading a dataset. Replace the dataset adapter with licensed video-caption data for real training.

## Safety and licensing

Only train on data you have permission to use. Do not use the project to impersonate real people or create deceptive media. Add provenance/watermarking to deployed generations.
