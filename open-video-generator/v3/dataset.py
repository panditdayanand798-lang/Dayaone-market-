import csv, os
import torch
from torch.utils.data import Dataset
import imageio.v3 as iio

class VideoCaptionDataset(Dataset):
    """CSV columns: video,caption. Only use media you have rights to train on."""
    def __init__(self,csv_path,frames=16,size=128):
        with open(csv_path,encoding='utf-8') as f: self.rows=list(csv.DictReader(f))
        self.frames=frames; self.size=size
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]; arr=iio.imread(row['video'],index=None)
        if len(arr)<self.frames: raise ValueError('video too short')
        ids=torch.linspace(0,len(arr)-1,self.frames).long().numpy(); arr=arr[ids]
        x=torch.from_numpy(arr).float()/127.5-1
        x=x.permute(3,0,1,2)
        x=torch.nn.functional.interpolate(x.permute(1,0,2,3),size=(self.size,self.size),mode='bilinear',align_corners=False).permute(1,0,2,3)
        return {'video':x,'caption':row['caption']}

def tokenize(text,vocab=32768,length=64):
    # Stable byte-level fallback for a self-contained starter.
    b=list(text.encode('utf-8'))[:length]; ids=[(v+1)%vocab for v in b]; ids += [0]*(length-len(ids)); return torch.tensor(ids)
