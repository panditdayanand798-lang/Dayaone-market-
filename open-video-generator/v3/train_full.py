import argparse, os, torch
from torch.utils.data import DataLoader
from architecture import DayaVideoV3
from video_vae import VideoVAE
from text_encoder import TextEncoderAdapter
from scheduler import FlowMatchingScheduler
from dataset import VideoCaptionDataset, tokenize

def main(args):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=DayaVideoV3().to(device); vae=VideoVAE().to(device); text=TextEncoderAdapter().to(device); sched=FlowMatchingScheduler()
    params=list(model.parameters())+list(vae.parameters())+list(text.parameters()); opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    ds=VideoCaptionDataset(args.csv,frames=args.frames,size=args.size); dl=DataLoader(ds,batch_size=args.batch,shuffle=True,num_workers=0)
    os.makedirs(args.out,exist_ok=True); step=0
    for epoch in range(args.epochs):
        for batch in dl:
            video=batch['video'].to(device); tokens=torch.stack([tokenize(c) for c in batch['caption']]).to(device)
            recon,z=vae(video); text_h=text(tokens); noise=torch.randn_like(z); t=sched.sample_t(z.shape[0],device); xt,target=sched.interpolate(z.detach(),noise,t)
            pred=model(xt,t,text_h); flow_loss=torch.nn.functional.mse_loss(pred,target); recon_loss=torch.nn.functional.l1_loss(recon,video); loss=flow_loss+0.1*recon_loss
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); step+=1
            if step%10==0: print(f'step={step} loss={loss.item():.5f}')
            if step%args.save_every==0: torch.save({'model':model.state_dict(),'vae':vae.state_dict(),'text':text.state_dict(),'opt':opt.state_dict(),'step':step},f'{args.out}/step_{step}.pt')
    torch.save({'model':model.state_dict(),'vae':vae.state_dict(),'text':text.state_dict(),'step':step},f'{args.out}/final.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True); p.add_argument('--out',default='checkpoints_v3'); p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=1); p.add_argument('--frames',type=int,default=16); p.add_argument('--size',type=int,default=128); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--save-every',type=int,default=500); main(p.parse_args())
