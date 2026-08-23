import torch

def classifier_free_guidance(cond_pred, uncond_pred, scale=5.0):
    return uncond_pred + scale * (cond_pred - uncond_pred)

def make_condition_mask(batch, drop_prob, device):
    return (torch.rand(batch,device=device) >= drop_prob)
