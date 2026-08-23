import os, torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_distributed():
    if 'RANK' not in os.environ: return 0,1,False
    dist.init_process_group('nccl'); rank=dist.get_rank(); world=dist.get_world_size(); torch.cuda.set_device(rank%torch.cuda.device_count()); return rank,world,True

def wrap_ddp(model):
    if dist.is_initialized(): return DDP(model,device_ids=[torch.cuda.current_device()],find_unused_parameters=False)
    return model

def cleanup():
    if dist.is_initialized(): dist.destroy_process_group()
