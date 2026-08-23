import torch

def temporal_consistency_loss(video):
    if video.shape[2] < 2: return video.new_zeros(())
    delta=video[:,:,1:]-video[:,:,:-1]
    return delta.abs().mean()

def motion_smoothness_loss(video):
    if video.shape[2] < 3: return video.new_zeros(())
    accel=video[:,:,2:]-2*video[:,:,1:-1]+video[:,:,:-2]
    return accel.abs().mean()
