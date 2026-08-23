import torch

class EMA:
    def __init__(self,model,decay=0.9999): self.decay=decay; self.shadow={k:v.detach().clone() for k,v in model.state_dict().items() if v.is_floating_point()}
    @torch.no_grad()
    def update(self,model):
        for k,v in model.state_dict().items():
            if k in self.shadow: self.shadow[k].mul_(self.decay).add_(v.detach(),alpha=1-self.decay)
    def copy_to(self,model):
        state=model.state_dict(); state.update(self.shadow); model.load_state_dict(state)
    def state_dict(self): return self.shadow
