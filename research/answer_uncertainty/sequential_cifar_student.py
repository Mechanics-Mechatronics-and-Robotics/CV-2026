"""Train and cache paired CIFAR-10 student checkpoints."""
import argparse
import hashlib
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
STATES = [(0, 0), (1, 0)] + [(0, 1 << j) for j in range(4)] + [
    (1, 1 << j) for j in range(4)] + [(0, (1 << j) | (1 << k)) for j,k in itertools.combinations(range(4),2)]
NEXT = np.full((16, 6), -1, dtype=int)
for i,(checkpoint,mask) in enumerate(STATES):
    NEXT[i,0] = i
    for j in range(1,6):
        if (j == 1 and checkpoint) or (j > 1 and mask & (1 << (j-2))):
            continue
        candidate = (1,mask) if j == 1 else (checkpoint,mask | (1 << (j-2)))
        if candidate in STATES and checkpoint + bin(mask).count('1') < 2:
            NEXT[i,j] = STATES.index(candidate)
COST = np.array([0,.015,.01,.01,.01,.01],dtype=np.float32)
TERMINAL = (NEXT[0,1:,None] == np.arange(16)).sum(0)
assert len(STATES)==16 and (NEXT[1:6,1:]>=0).sum()==20
MASKS = np.array([[(mask >> j)&1 for j in range(4)] for mask in range(16)],dtype=np.float32)
PIXEL_MASKS = torch.from_numpy(MASKS.reshape(16,1,2,2)).repeat_interleave(16,2).repeat_interleave(16,3)


def load_data(path):
    def load(name):
        with (path/name).open("rb") as f:
            d=pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1,3,32,32), np.array(d[b"labels"])
    train=[load(f"data_batch_{i}") for i in range(1,6)]
    tx,ty=load("test_batch")
    return np.concatenate([x for x,y in train]),np.concatenate([y for x,y in train]),tx,ty


def split(y, per_class):
    rng=np.random.default_rng(2026)
    sets=[[],[],[]]
    for c in range(10):
        idx=rng.permutation(np.flatnonzero(y==c))
        for j,(start,end) in enumerate(zip(np.cumsum([0,*per_class[:-1]]),np.cumsum(per_class))):
            sets[j].extend(idx[start:end])
    return [np.array(s) for s in sets]


def view(x,mask):
    preview=F.avg_pool2d(x,4).repeat_interleave(4,2).repeat_interleave(4,3)
    return torch.cat([torch.where(mask.bool(),x,preview),mask],1)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=4
        for width in [32,64,96]:
            for _ in range(2):
                layers.extend([nn.Conv2d(channels,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU()])
                channels=width
            layers.append(nn.MaxPool2d(2))
        self.conv=nn.Sequential(*layers)
        self.embedding=nn.Sequential(nn.Flatten(),nn.Linear(96*16,128),nn.ReLU())
        self.classifier=nn.Linear(128,10)

    def forward(self,x):
        embedding=self.embedding(self.conv(x))
        return embedding,self.classifier(embedding)


def make_cache(args):
    # Smoke mode uses only training-pool images.
    torch.set_num_threads(args.threads)
    images, labels, test, test_y=load_data(args.data)
    sizes=(3000,1500,500) if not args.smoke else (100,50,20)
    student, observer, validation=split(labels,sizes)
    if args.smoke:
        test_ids=split(labels,(100,50,40))[2][np.tile(np.arange(40)>=20,10)]
        test, test_y=images[test_ids],labels[test_ids]
    indices=[observer,validation]
    eval_images=np.concatenate([images[i] for i in indices]+[test])
    eval_labels=np.concatenate([labels[i] for i in indices]+[test_y])
    train=torch.from_numpy(images[student]).float()/255
    mean=train.mean((0,2,3),keepdim=True)
    std=train.std((0,2,3),keepdim=True)
    train=(train-mean)/std
    eval_images=(torch.from_numpy(eval_images).float()/255-mean)/std
    train_y=torch.from_numpy(labels[student])
    args.cache.mkdir(parents=True,exist_ok=True)
    desc=dict(sizes=list(map(len,[student,observer,validation,test])), seeds=list(range(args.start,args.start+args.seeds)),
              split_hashes=[hashlib.sha256(i.tobytes()).hexdigest() for i in [student,observer,validation]], smoke=args.smoke,
              checkpoints=[args.early,args.epochs], device=args.device, torch=torch.__version__, numpy=np.__version__)
    (args.cache/"configuration.json").write_text(json.dumps(desc,indent=2))
    device=torch.device(args.device)
    masks=PIXEL_MASKS.to(device)
    groups=[[0],[1,2,4,8],[3,5,6,9,10,12]]
    for seed in range(args.start,args.start+args.seeds):
        file=args.cache/f"seed_{seed}.npz"
        if file.exists():
            continue
        start=time.monotonic()
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=Student().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        cache=np.empty((len(eval_labels),16,138),dtype=np.float32)
        for epoch in range(1,args.epochs+1):
            model.train()
            total=0.
            for idx in np.array_split(rng.permutation(len(student)),int(np.ceil(len(student)/128))):
                x=train[idx].to(device)
                flip=torch.from_numpy(rng.random(len(idx))<.5).to(device)
                x=torch.where(flip[:,None,None,None],x.flip(-1),x)
                count=rng.integers(3,size=len(idx))
                mask=np.zeros(len(idx),dtype=int)
                for k,g in enumerate(groups):
                    where=count==k
                    mask[where]=rng.choice(g,where.sum())
                _,logits=model(view(x,masks[mask]))
                loss=F.cross_entropy(logits,train_y[idx].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total+=float(loss.detach())*len(idx)
            print(f"student {seed} epoch {epoch}: {total/len(student):.4f} elapsed {time.monotonic()-start:.1f}s",flush=True)
            if epoch not in (args.early,args.epochs):
                continue
            checkpoint=int(epoch==args.epochs)
            model.eval()
            with torch.no_grad():
                for i,(c,mask) in enumerate(STATES):
                    if c!=checkpoint: continue
                    for offset in range(0,len(eval_images),256):
                        x=eval_images[offset:offset+256].to(device)
                        f,z=model(view(x,masks[mask].expand(len(x),-1,-1,-1)))
                        cache[offset:offset+len(x),i]=torch.cat([f,z],1).cpu().numpy()
        tmp=file.with_suffix(".partial.npz")
        np.savez(tmp,features=cache,labels=eval_labels,seconds=time.monotonic()-start,
                 split_sizes=[len(observer),len(validation),len(test)])
        tmp.replace(file)
        print(f"cached {seed} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE.parent.parent.parent/"ac-models/data/cifar-10-batches-py")
    p.add_argument("--cache",type=Path,default=HERE/"sequential_cifar_cache")
    p.add_argument("--start",type=int,default=200)
    p.add_argument("--seeds",type=int,default=10)
    p.add_argument("--early",type=int,default=8)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",default="cpu")
    p.add_argument("--smoke",action="store_true")
    make_cache(p.parse_args())
