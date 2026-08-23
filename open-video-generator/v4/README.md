# DayaVideo V4

V4 extends the V3 research foundation toward scalable training.

## Included
- Distributed/NCCL utilities for multi-GPU training
- DDP wrapping
- Classifier-free guidance utilities
- EMA weight tracking
- Temporal consistency and motion smoothness losses

## Planned scale-up
- FSDP/ZeRO training
- gradient checkpointing and activation recomputation
- variable resolution and aspect-ratio buckets
- longer temporal windows and sequence packing
- stronger licensed text encoder
- production video VAE
- automated validation benchmarks

## Run distributed training
Use the existing V3 training entry point as the baseline and integrate `distributed.py` into your launcher. Example launcher pattern:

`torchrun --nproc_per_node=4 train_v4.py --csv data/train.csv`

This repository contains research code, not trained Sora/Veo-equivalent weights. Use only video data you are licensed to train on.
