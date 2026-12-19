"""Train and evaluate hypothesis-conditioned CIFAR-10 reveal value models."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sequential_cifar_student import HERE, NEXT, STATES, PIXEL_MASKS, split, load_data, view
from sequential_cifar_observer import make_state, fit, forecasts

VALID = NEXT[1:6, 2:] >= 0
DEPTH_VALID = NEXT[1:6, 1:] >= 0
COST = .010
MODELS = ("full", "bce", "global_rank", "global_bce")


def dataset(path, cache):
    images, labels, test, test_y = load_data(path)
    student, observer, validation = split(labels, (3000,1500,500))
    cfg = json.loads((cache/"configuration.json").read_text())
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in (student,observer,validation)]
    assert cfg["split_hashes"] == hashes and cfg["sizes"] == [30000,15000,5000,10000]
    rng = np.random.default_rng(2031)
    train, internal = [], []
    for cls in range(10):
        idx = rng.permutation(np.flatnonzero(labels[observer] == cls))
        internal.extend(idx[:300]); train.extend(idx[300:])
    indexes = dict(train=np.array(train), internal=np.array(internal),
                   val=np.arange(15000,20000), test=np.arange(20000,30000))
    y = np.concatenate([labels[observer], labels[validation], test_y])
    rgb = np.concatenate([images[observer], images[validation], test])
    train_pixels = torch.from_numpy(images[student]).float()/255
    mean = train_pixels.mean((0,2,3),keepdim=True)
    std = train_pixels.std((0,2,3),keepdim=True)
    rgb = (torch.from_numpy(rgb).float()/255-mean)/std
    return rgb,y,indexes,hashes


def reconstruct(rgb):
    return torch.stack([view(rgb,PIXEL_MASKS[m:m+1].expand(len(rgb),-1,-1,-1)) for _,m in STATES[1:6]],1)


def verify():
    r=np.array([.8,.2]);recovery=np.array([[.9,.1],[.1,.9]])
    assert np.argmax(.6*recovery@r)==0 and np.argmax(.6*recovery@r[::-1])==1
    assert np.argmax(-np.array([.3,.1]))==1
    np.testing.assert_allclose(np.array([[.8,.8],[.3,.3]])@r,np.array([[.8,.8],[.3,.3]])@r[::-1])
    x=torch.randint(0,256,(4,3,32,32)).float()
    z=x.reshape(4,3,8,4,8,4).flip((3,5)).reshape_as(x)
    for _,m in STATES[1:6]:
        mask=PIXEL_MASKS[m:m+1].expand(len(x),-1,-1,-1)
        changed=torch.where(mask.bool(),x,z)
        assert torch.equal(view(x,mask),view(changed,mask))


def sources(x,h,y,correct,indexes,seed,args):
    labels=np.broadcast_to(y[:,None],h.shape)
    target=correct[:,NEXT[1:6,1:].clip(0)].astype(np.float32)
    tr,va=indexes["train"],indexes["val"]
    rng=np.random.default_rng(seed+2031)
    folds=np.empty(len(tr),int)
    for cls in range(10):
        ii=rng.permutation(np.flatnonzero(y[tr]==cls))
        folds[ii]=np.arange(len(ii))%3
    def part(idx):
        return (x[idx].reshape(-1,x.shape[-1]),h[idx].ravel(),labels[idx].ravel(),
                target[idx].reshape(-1,5),
                np.broadcast_to(DEPTH_VALID,(len(idx),5,5)).reshape(-1,5).copy())
    result={}
    for source in ("F","G"):
        c=np.zeros((len(y),5),np.float32);r=np.zeros((len(y),5,10),np.float32)
        vals=[]
        for fold in range(3):
            predict,score=fit(*part(tr[folds!=fold]),*part(va),source,seed,args.source_epochs,"depth","cpu")
            hold=tr[folds==fold]
            c[hold],r[hold],_=forecasts(predict(x[hold]),torch.from_numpy(h[hold]),source)
            vals.append(score)
        predict,score=fit(*part(tr),*part(va),source,seed,args.source_epochs,"depth","cpu")
        remaining=np.concatenate([indexes[k] for k in ("val","internal","test")])
        c[remaining],r[remaining],_=forecasts(predict(x[remaining]),torch.from_numpy(h[remaining]),source)
        used=np.concatenate([tr,remaining])
        np.testing.assert_allclose(r[used].sum(-1),1,atol=1e-6)
        assert (np.take_along_axis(r[used],h[used,...,None],-1)==0).all()
        result[source]=dict(c=c,r=r,validation=score,fold_validation=vals)
        print(f"{seed} source {source}: {score:.5f}",flush=True)
    return result


class Response(nn.Module):
    def __init__(self,dim,local=True,direct=False,width=64):
        super().__init__()
        self.local=local; self.direct=direct
        self.conv=nn.Sequential(nn.Conv2d(4,32,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
                                nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AvgPool2d(2))
        self.global_projection=nn.Sequential(nn.Linear(dim,64),nn.ReLU())
        self.region=nn.Sequential(nn.Linear(64+64+2+4,64),nn.ReLU())
        self.register_buffer("coordinates",torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]))
        if direct:
            self.scorer=nn.Sequential(nn.Linear(64+11,width),nn.ReLU(),nn.Linear(width,1))
        else:
            self.class_embedding=nn.Embedding(10,16)
            self.query=nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Linear(64,64))
            self.scorer=nn.Sequential(nn.Linear(192,64),nn.ReLU(),nn.Linear(64,1))

    def regions(self,im,x):
        spatial=self.conv(im)
        local=spatial.reshape(-1,64,2,4,2,4).mean((3,5)).permute(0,2,3,1).reshape(-1,4,64)
        if not self.local:local=local.mean(1,keepdim=True).expand(-1,4,-1)
        g=self.global_projection(x)[:,None,:].expand(-1,4,-1)
        mask=x[:,138:142,None].transpose(1,2).expand(-1,4,-1)
        coords=self.coordinates.expand(len(x),-1,-1)
        return self.region(torch.cat([local,g,coords,mask],-1))

    def forward(self,im,x,h,c,r,y=None):
        u=self.regions(im,x)
        if self.direct:
            return self.scorer(torch.cat([u,torch.cat([c[:,None],r],-1)[:,None,:].expand(-1,4,-1)],-1)).squeeze(-1)
        # During training only the observed class column contributes to the loss.
        candidates=torch.arange(10,device=h.device)[None,:].expand(len(h),-1) if y is None else y[:,None]
        eh=self.class_embedding(h)[:,None,:].expand(-1,candidates.shape[1],-1)
        ek=self.class_embedding(candidates)
        q=self.query(torch.cat([eh,ek,ek-eh],-1))
        uu=u[:,:,None,:].expand(-1,-1,q.shape[1],-1)
        qq=q[:,None,:,:].expand(-1,4,-1,-1)
        score=self.scorer(torch.cat([uu,qq,uu*qq],-1)).squeeze(-1)
        return score if y is None else score[...,0]


def loss_fn(logits,target,valid,ranking):
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    loss=((bce*valid).sum(1)/valid.sum(1)).mean()
    if ranking:
        contrast=(target[:,:,None]>target[:,None,:])&valid[:,:,None]&valid[:,None,:]
        term=F.softplus(logits[:,None,:]-logits[:,:,None])*contrast
        loss=loss+.5*(term.sum((1,2))/contrast.sum((1,2)).clamp(min=1)).mean()
    return loss


def parameter_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_response(rgb,x,h,y,b,indexes,source,seed,args,name):
    start=time.monotonic()
    tr,va=indexes["train"],indexes["val"]
    device=torch.device(args.device)
    mu=x[tr,:,:138].reshape(-1,138).mean(0)
    sd=x[tr,:,:138].reshape(-1,138).std(0)
    sd=np.where(sd<.001,1.,sd)
    xx=x.copy();xx[:,:,:138]=(xx[:,:,:138]-mu)/sd
    torch.manual_seed(seed)
    direct=name=="direct"
    rank=name not in ("bce","global_bce")
    local=name not in ("global_rank","global_bce")
    width=64
    if direct:
        target=parameter_count(Response(x.shape[-1]))
        width=min(range(32,513),key=lambda w:abs(parameter_count(Response(x.shape[-1],direct=True,width=w))-target))
    # Re-seed after computing the matching width.
    torch.manual_seed(seed)
    model=Response(x.shape[-1],local,direct,width).to(device,memory_format=torch.channels_last)
    count=parameter_count(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(seed+9173)
    # Images are reconstructed once from observed pixels. Full hidden pixels are discarded.
    masks=PIXEL_MASKS[[m for _,m in STATES[1:6]]].to(device)
    rgb_device=rgb.to(device)
    xx_device=torch.from_numpy(xx).to(device)
    h_device=torch.from_numpy(h).to(device)
    c_device=torch.from_numpy(source["c"]).to(device)
    r_device=torch.from_numpy(source["r"]).to(device)
    y_device=torch.from_numpy(y).to(device)
    b_device=torch.from_numpy(b).to(device)
    valid_device=torch.from_numpy(VALID).to(device)
    def batch(idx):
        ids=torch.from_numpy(idx).to(device)
        image=rgb_device[ids]
        covered=view(image[:,None].expand(-1,5,-1,-1,-1).reshape(-1,3,32,32),
                     masks[None].expand(len(idx),-1,-1,-1,-1).reshape(-1,1,32,32)).contiguous(memory_format=torch.channels_last)
        return (covered,xx_device[ids].reshape(-1,xx.shape[-1]),
                h_device[ids].ravel(),c_device[ids].ravel(),r_device[ids].reshape(-1,10),
                y_device[ids,None].expand(-1,5).reshape(-1),
                b_device[ids].reshape(-1,4),valid_device[None].expand(len(idx),-1,-1).reshape(-1,4))
    best=float("inf")
    for epoch in range(args.epochs):
        model.train()
        for ids in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/64))):
            im,features,hh,c,r,yy,bb,v=batch(ids)
            logits=model(im,features,hh,c,r,yy)
            loss=loss_fn(logits,bb,v,rank)
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            total=0.
            for idx in np.array_split(va,int(np.ceil(len(va)/256))):
                im,features,hh,c,r,yy,bb,v=batch(idx)
                total+=float(loss_fn(model(im,features,hh,c,r,yy),bb,v,False))*len(idx)
        val=total/len(va)
        if val<best:
            best=val;best_epoch=epoch+1
            checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if (epoch+1)%5==0 or epoch==0:print(f"{seed} {name} epoch {epoch+1}: {val:.5f} ({time.monotonic()-start:.1f}s)",flush=True)
    model.load_state_dict(checkpoint)
    prediction={}
    with torch.no_grad():
        for split_name in ("val","internal","test"):
            ids=indexes[split_name]
            chunks=[]; uniform_chunks=[]
            for idx in np.array_split(ids,int(np.ceil(len(ids)/128))):
                im,features,hh,c,r,_,_,_=batch(idx)
                chunks.append(model(im,features,hh,c,r).sigmoid().cpu().numpy())
                if direct:
                    uniform=(1-F.one_hot(hh,10).float())/9
                    uniform_chunks.append(model(im,features,hh,c,uniform).sigmoid().cpu().numpy())
            shape=(len(ids),5,4) if direct else (len(ids),5,4,10)
            prediction[split_name]=np.concatenate(chunks).reshape(shape)
            if direct:prediction[split_name+"_uniform_input"]=np.concatenate(uniform_chunks).reshape(shape)
    return prediction,dict(validation=best,epoch=best_epoch,time=time.monotonic()-start,parameters=count,width=width)


def concat_fit(x,h,y,b,indexes,source,seed,args,uniform=False):
    tr,va=indexes["train"],indexes["val"]
    r=(1-np.eye(10,dtype=np.float32)[h])/9 if uniform else source["r"]
    features=np.concatenate([x,source["c"][...,None],r],-1)
    def part(idx):
        return (features[idx].reshape(-1,features.shape[-1]),h[idx].ravel(),
                np.broadcast_to(y[idx,None],h[idx].shape).ravel(),b[idx].reshape(-1,4),
                np.broadcast_to(VALID,(len(idx),5,4)).reshape(-1,4).copy())
    predict,val=fit(*part(tr),*part(va),"D",seed,args.epochs,"selector","cpu")
    pred={k:predict(features[indexes[k]]).sigmoid().numpy() for k in ("internal","test")}
    if not uniform:
        u=features.copy();u[...,-10:]=(1-np.eye(10,dtype=np.float32)[h])/9
        pred.update({k+"_uniform_input":predict(u[indexes[k]]).sigmoid().numpy() for k in ("internal","test")})
    return pred,val


def choose(score):
    return np.where(VALID,score,-np.inf).argmax(-1)


def mixture(response,c,r,h):
    p=r*(1-c[...,None])+np.eye(10,dtype=np.float32)[h]*c[...,None]
    return (response*p[...,None,:]).sum(-1)


def action_result(score,b,current):
    a=choose(score)
    outcome=np.take_along_axis(b,a[...,None],-1)[...,0]
    predicted=np.take_along_axis(score,a[...,None],-1)[...,0]
    return dict(choice=a.astype(np.uint8),outcome=outcome,predicted=predicted)


def group_indices(h,c,val_c):
    boundaries=np.quantile(val_c,[.2,.4,.6,.8])
    groups=(np.arange(5)[None,:]*50+h*5+np.searchsorted(boundaries,c,side="right")).ravel()
    return [np.flatnonzero(groups==g) for g in np.unique(groups)]


def perturbations(response,c,r,h,val_c,b,source_seed,n_iter):
    rng=np.random.default_rng(source_seed)
    groups=group_indices(h,c,val_c)
    flat=r.reshape(-1,10)
    original=choose(mixture(response,c,r,h))
    off=np.argsort(np.eye(10)[h],axis=-1,kind="stable")[...,:9]
    vals=np.take_along_axis(r,off,-1)
    output={}
    for mode in ("exchange","permute"):
        outcomes=np.zeros(h.shape,np.float32);changed=np.zeros(h.shape,np.float32)
        first=None;first_r=None
        for _ in range(n_iter):
            altered=r.copy()
            if mode=="exchange":
                ar=altered.reshape(-1,10)
                for group in groups:ar[group]=flat[rng.permutation(group)]
            else:
                order=np.argsort(rng.random(vals.shape),axis=-1)
                np.put_along_axis(altered,off,np.take_along_axis(vals,order,-1),-1)
            a=choose(mixture(response,c,altered,h))
            if first is None:first=a.copy();first_r=altered.copy()
            outcomes+=np.take_along_axis(b,a[...,None],-1)[...,0]/n_iter
            changed+=(a!=original)/n_iter
        output[mode]=dict(outcome=outcomes,changed=changed,choice=first,first_r=first_r,
                          singleton=sum(len(g)==1 for g in groups)/h.size)
    return output


def evaluate_seed(seed,rgb,y,indexes,args):
    start=time.monotonic()
    cached=np.load(args.cache/f"seed_{seed}.npz")
    np.testing.assert_array_equal(cached["labels"],y)
    assert cached["features"].shape==(30000,16,138)
    state,all_h=make_state(cached["features"])
    correct=all_h==y[:,None]
    x,h=state[:,1:6],all_h[:,1:6]
    b=correct[:,NEXT[1:6,2:].clip(0)].astype(np.float32)
    current=correct[:,1:6]
    belief=sources(x,h,y,correct,indexes,seed,args)
    preds={};fits={}
    for name in (*MODELS,"direct"):
        preds[name],fits[name]=fit_response(rgb,x,h,y,b,indexes,belief["F"],seed,args,name)
    for name,uniform in (("concat_learned",False),("concat_uniform",True)):
        preds[name],val=concat_fit(x,h,y,b,indexes,belief["F"],seed,args,uniform)
        fits[name]=dict(validation=val)
    summary=dict(seed=seed,fits=fits,sources={k:{j:v for j,v in s.items() if j not in ("c","r")} for k,s in belief.items()},splits={})
    arrays={}
    for split_name in ("internal","test"):
        idx=indexes[split_name];bb=b[idx];hh=h[idx];yy=y[idx];cur=current[idx]
        metrics={};outcomes={}
        prior=np.zeros((5,10,10),np.float32)
        for j in range(5):
            for k in range(10):
                loc=(h[indexes["train"],j]==k)&(y[indexes["train"]]!=k)
                count=np.bincount(y[indexes["train"]][loc],minlength=10).astype(np.float32)+1
                count[k]=0;prior[j,k]=count/count.sum()
        fixed=np.where(VALID,b[indexes["val"]].mean(0),-np.inf).argmax(1)
        baseline={"random":(bb*VALID).sum(-1)/VALID.sum(-1),"fixed":np.take_along_axis(bb,np.broadcast_to(fixed[None,:,None],(*hh.shape,1)),-1)[...,0],"stop":cur.astype(np.float32)}
        def add(name,score,certainty):
            record=action_result(score,bb,cur)
            chosen=record["outcome"]
            selected=record["choice"]
            pred=record["predicted"]
            acquire=pred-certainty>COST
            optional=np.where(acquire,chosen-COST,cur)
            metrics[name]=dict(accuracy=float(chosen.mean()),recovery=float(chosen[~cur].mean()),
                damage=float((1-chosen[cur]).mean()),after_wait=float(chosen[:,0].mean()),after_reveal=float(chosen[:,1:].mean()),
                counts=np.bincount(selected.ravel(),minlength=4).tolist(),optional_utility=float(optional.mean()),
                optional_reveal=float(acquire.mean()),predicted_gain=float((pred-certainty-COST).mean()),
                realized_gain=float((chosen-cur-COST).mean()),brier=float(np.mean((pred-chosen)**2)))
            outcomes[name]=chosen
            for key,v in record.items():arrays[f"{split_name}_{name}_{key}"]=v
            arrays[f"{split_name}_{name}_optional"]=optional.astype(np.float32)
        c=belief["F"]["c"][idx]
        for name,v in baseline.items():
            outcomes[name]=v
            metrics[name]=dict(accuracy=float(v.mean()),recovery=float(v[~cur].mean()),damage=float((1-v[cur]).mean()),
                               after_wait=float(v[:,0].mean()),after_reveal=float(v[:,1:].mean()))
            arrays[f"{split_name}_{name}_outcome"]=v
        for name in ("direct","concat_learned","concat_uniform"):
            add(name,preds[name][split_name],c)
            if name in ("direct","concat_learned"):
                control=name+"_uniform_input"
                add(control,preds[name][split_name+"_uniform_input"],c)
                metrics[control]["changed"]=float(np.mean(arrays[f"{split_name}_{name}_choice"]!=arrays[f"{split_name}_{control}_choice"]))
        metrics["concat_uniform"]["changed"]=float(np.mean(arrays[f"{split_name}_concat_learned_choice"]!=arrays[f"{split_name}_concat_uniform_choice"]))
        for model in MODELS:
            response=preds[model][split_name]
            true_score=np.take_along_axis(response,yy[:,None,None,None].repeat(5,1).repeat(4,2),-1)[...,0]
            cond=true_score[:,VALID]
            truth=bb[:,VALID]
            metrics[model+"_conditional"]=dict(brier=float(np.mean((cond-truth)**2)),
                bce=float(-np.mean(truth*np.log(cond.clip(1e-7,1))+(1-truth)*np.log((1-cond).clip(1e-7,1)))))
            for src in ("F","G"):
                c,r=belief[src]["c"][idx],belief[src]["r"][idx]
                uniform=(1-np.eye(10,dtype=np.float32)[hh])/9
                weights={"learned":r,"uniform":uniform,"prior":prior[np.arange(5)[None,:],hh]}
                oracle=r.copy();oracle[~cur]=np.eye(10,dtype=np.float32)[np.broadcast_to(yy[:,None],hh.shape)[~cur]]
                weights["true_alternative_probe"]=oracle
                prefix=f"{model}_{src}"
                for mix,weight in weights.items():add(prefix+"_"+mix,mixture(response,c,weight,hh),c)
                perturb=perturbations(response,c,r,hh,belief[src]["c"][indexes["val"]],bb,seed+8000,args.permutations)
                for mode,record in perturb.items():
                    name=prefix+"_"+mode
                    v=record["outcome"];outcomes[name]=v
                    metrics[name]=dict(accuracy=float(v.mean()),recovery=float(v[~cur].mean()),damage=float((1-v[cur]).mean()),
                        after_wait=float(v[:,0].mean()),after_reveal=float(v[:,1:].mean()),changed=float(record["changed"].mean()),singleton=record["singleton"])
                    arrays[f"{split_name}_{name}_outcome"]=v
                    if model=="full" and src=="F":
                        arrays[f"{split_name}_{name}_first_choice"]=record["choice"]
                        arrays[f"{split_name}_{name}_first_r"]=record["first_r"]
                learned=arrays[f"{split_name}_{prefix}_learned_choice"]
                for mix in ("uniform","prior","true_alternative_probe"):
                    metrics[prefix+"_"+mix]["changed"]=float(np.mean(learned!=arrays[f"{split_name}_{prefix}_{mix}_choice"]))
        for name in ("F","G"):
            arrays[f"{split_name}_{name}_r"]=belief[name]["r"][idx]
            arrays[f"{split_name}_{name}_c"]=belief[name]["c"][idx]
        arrays[f"{split_name}_responses"]=preds["full"][split_name]
        arrays[f"{split_name}_current"]=cur
        arrays[f"{split_name}_target"]=bb
        arrays[f"{split_name}_y"]=yy
        arrays[f"{split_name}_h"]=hh
        arrays[f"{split_name}_all_h"]=all_h[idx]
        arrays[f"{split_name}_ids"]=idx
        summary["splits"][split_name]=metrics
    summary["seconds"]=time.monotonic()-start
    args.out.mkdir(parents=True,exist_ok=True)
    temp=args.out/f"seed_{seed}.partial.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(args.out/f"seed_{seed}.npz")
    (args.out/f"seed_{seed}.json").write_text(json.dumps(summary,indent=2))
    print(f"{seed} done in {summary['seconds']:.1f}s",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE.parent.parent.parent/"ac-models/data/cifar-10-batches-py")
    p.add_argument("--cache",type=Path,default=HERE/"sequential_cifar_cache")
    p.add_argument("--out",type=Path,default=HERE/"hypothesis_guided_reveal_results")
    p.add_argument("--start",type=int,default=200)
    p.add_argument("--seeds",type=int,default=10)
    p.add_argument("--epochs",type=int,default=25)
    p.add_argument("--source-epochs",type=int,default=25)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--permutations",type=int,default=100)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    verify()
    rgb,y,indexes,hashes=dataset(args.data,args.cache)
    if args.smoke:
        indexes={k:v[::max(1,len(v)//100)] for k,v in indexes.items()}
    args.out.mkdir(parents=True,exist_ok=True)
    config={**vars(args),"data":str(args.data),"cache":str(args.cache),"out":str(args.out),"sizes":{k:len(v) for k,v in indexes.items()},
            "original_hashes":hashes,"split_hashes":{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in indexes.items()},
            "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__}
    (args.out/"configuration.json").write_text(json.dumps(config,indent=2))
    for seed in range(args.start,args.start+args.seeds):
        if (args.out/f"seed_{seed}.json").exists():continue
        evaluate_seed(seed,rgb,y,indexes,args)


if __name__=="__main__":main()
