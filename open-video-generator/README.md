# Open Video Generator

An open-source research foundation for a text-to-video model.

## What this repository contains

- `model.py` — compact spatiotemporal diffusion-style model
- `inference.py` — text-to-video inference pipeline
- `app.py` — Gradio demo UI
- `train.py` — training skeleton for licensed video datasets
- `requirements.txt` — Python dependencies
- `LICENSE` — Apache-2.0 license

This is a **research starter**, not a claim of parity with commercial video-generation systems. The model is intentionally small so the complete pipeline can be developed and tested before scaling to larger architectures.

## Architecture

Text prompt → text conditioning → temporal denoiser → video latent → frames → MP4

The design leaves room for future upgrades such as a VAE, larger temporal transformer, classifier-free guidance, LoRA fine-tuning, distributed training, and stronger text encoders.

## Run the demo

```bash
pip install -r requirements.txt
python app.py
```

## Train

Prepare a dataset you are legally permitted to use, then run:

```bash
python train.py --data ./data/videos --epochs 1
```

The default configuration is deliberately lightweight. For serious training, use a multi-GPU setup and replace the placeholder text encoder/data loader with production components.
