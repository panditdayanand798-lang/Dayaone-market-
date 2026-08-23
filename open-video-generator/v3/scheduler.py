import torch

class FlowMatchingScheduler:
    def sample_t(self,batch,device): return torch.rand(batch,device=device)
    def interpolate(self,clean,noise,t):
        s=t[:,None,None,None,None]
        xt=(1-s)*clean+s*noise
        target=noise-clean
        return xt,target
    @torch.no_grad()
    def step(self,model,x,t,text,dt):
        velocity=model(x,t,text)
        return x-velocity*dt
