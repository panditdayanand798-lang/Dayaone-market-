import argparse, torch, imageio.v2 as imageio
from architecture import DayaVideoV3
from video_vae import VideoVAE
from text_encoder import TextEncoderAdapter
from scheduler import FlowMatchingScheduler
from dataset import tokenize

@torch.no_grad()
def generate(prompt,checkpoint,out='dayavideo.mp4',steps=40,frames=8,h=32,w=32):
    device='cuda' if torch.cuda.is_available() else 'cpu'; ck=torch.load(checkpoint,map_location=device)
    model=DayaVideoV3().to(device).eval(); vae=VideoVAE().to(device).eval(); text=TextEncoderAdapter().to(device).eval(); model.load_state_dict(ck['model']); vae.load_state_dict(ck['vae']); text.load_state_dict(ck['text'])
    tokens=tokenize(prompt).unsqueeze(0).to(device); cond=text(tokens); z=torch.randn(1,4,frames,h,w,device=device); sched=FlowMatchingScheduler(); dt=1.0/steps
    for i in range(steps,0,-1): z=sched.step(model,z,torch.full((1,),i/steps,device=device),cond,dt)
    video=vae.decode(z).clamp(-1,1)[0].permute(1,2,3,0).cpu(); video=((video+1)*127.5).byte().numpy(); imageio.mimsave(out,list(video),fps=8,codec='libx264'); return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('prompt'); p.add_argument('--checkpoint',required=True); p.add_argument('--out',default='dayavideo.mp4'); a=p.parse_args(); print(generate(a.prompt,a.checkpoint,a.out))
