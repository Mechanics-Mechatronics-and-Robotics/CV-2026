"""Fit cross-validated stopping and acquisition policies on cached student views."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sequential_cifar_student import COST, HERE, MASKS, NEXT, STATES

VARIANTS = ("D","G","F","V","J")
POLICIES = ("D","G","F","V","J-direct","J-gather")
DEPTH = np.arange(1,6)
VALID = NEXT[DEPTH,1:] >= 0
STATE_COST = np.array([c*COST[1]+bin(m).count("1")*COST[2] for c,m in STATES])


def make_state(features):
    logits=features[...,128:138]
    h=logits.argmax(-1)
    meta=np.array([list(MASKS[m])+[c] for c,m in STATES],dtype=np.float32)
    state=np.concatenate([features,np.broadcast_to(meta,(*features.shape[:-1],5)),np.eye(10,dtype=np.float32)[h]],-1)
    return state,h


def log_alternatives(z,h):
    return F.log_softmax(z.masked_fill(F.one_hot(h,10).bool(),-torch.inf),dim=-1)


def stop_loss(raw,h,y,variant):
    d,z=raw[:,0],raw[:,1:11]
    delta=(h==y).float()
    direct=F.binary_cross_entropy_with_logits(d,delta)
    if variant=="D": return direct
    categorical=F.cross_entropy(z,y)
    if variant=="G": return categorical
    if variant=="J": return (direct+categorical)/2
    if variant=="V":
        others=z.masked_fill(F.one_hot(h,10).bool(),-torch.inf).logsumexp(1)
        return F.binary_cross_entropy_with_logits(z.gather(1,h[:,None])[:,0]-others,delta)
    wrong=h!=y
    alternate=log_alternatives(z[wrong],h[wrong])
    return direct-alternate.gather(1,y[wrong,None]).sum()/len(h)


def forecasts(raw,h,variant):
    d=raw[...,0]
    z=raw[...,1:11]
    direct=torch.sigmoid(d)
    pi=z.softmax(-1)
    gather=pi.gather(-1,h[...,None])[...,0]
    r=log_alternatives(z.reshape(-1,10),h.reshape(-1)).exp().reshape_as(z)
    if variant=="D":
        r=(1-F.one_hot(h,10).float())/9
    c=direct if variant in ("D","F","J-direct") else gather
    p=r*(1-c[...,None])+F.one_hot(h,10)*c[...,None]
    return c.numpy(),r.numpy(),p.numpy()


def validate_math():
    torch.manual_seed(19)
    raw=torch.randn(10,16)
    h=torch.arange(10)
    for y in (h,(h+1)%10,torch.where(h%2==0,h,(h+1)%10)):
        c,r,p=forecasts(raw,h,"F")
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        torch.testing.assert_close(stop_loss(raw,h,y,"F"),-torch.from_numpy(p).log()[torch.arange(10),y].mean())
        uniform=raw.clone()
        uniform[:,1:11]=0
        torch.testing.assert_close(stop_loss(uniform,h,y,"F"),stop_loss(uniform,h,y,"D")+(h!=y).float().mean()*np.log(9))


class Net(nn.Module):
    def __init__(self,dim,out,width=128,layers=2):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(dim,width),nn.ReLU(),*([nn.Linear(width,width),nn.ReLU()] if layers==2 else []))
        self.head=nn.Linear(width,out)

    def forward(self,x):
        return self.head(self.trunk(x))


def fit(x,h,y,target,valid, vx,vh,vy,vt,vvalid,variant,seed,epochs,kind,device="cpu"):
    """Targets are masked per state, with equal weighting of each image/state."""
    torch.manual_seed(seed)
    out=target.shape[-1] + (11 if kind in ("root","depth") else 0)
    width=64 if kind=="selector" else 128
    model=Net(x.shape[-1],out,width,1 if kind=="selector" else 2).to(device)
    norm_count=min(138,x.shape[-1])
    mean=x[:,:norm_count].mean(0)
    std=x[:,:norm_count].std(0)
    # Near-constant ReLU units should not amplify rare activations by 1/epsilon.
    std=np.where(std<1e-3,1.,std).astype(np.float32)
    def prepared(a):
        a=a.copy()
        a[:,:norm_count]=(a[:,:norm_count]-mean)/std
        return torch.from_numpy(a).to(device)
    xx,vxx=prepared(x),prepared(vx)
    def tensor(a): return torch.as_tensor(a,device=device)
    h,y,target,valid=map(tensor,(h,y,target,valid))
    vh,vy,vt,vvalid=map(tensor,(vh,vy,vt,vvalid))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    generator=torch.Generator().manual_seed(seed+9173)
    def loss(raw,hh,yy,tt,vv):
        if kind in ("root","depth"):
            s=stop_loss(raw,hh,yy,variant)
            raw=raw[:,11:]
        else: s=0.
        element=(raw-tt).square() if kind=="root" else F.binary_cross_entropy_with_logits(raw,tt,reduction="none")
        continuation=((element*vv).sum(1)/vv.sum(1).clamp(min=1)).mean()
        return (s+continuation)/2 if kind in ("root","depth") else continuation
    best=float("inf")
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(xx),generator=generator).split(256):
            err=loss(model(xx[idx]),h[idx],y[idx],target[idx],valid[idx])
            opt.zero_grad()
            err.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            losses=[loss(model(vxx[idx]),vh[idx],vy[idx],vt[idx],vvalid[idx]).item()*len(idx)
                    for idx in torch.arange(len(vxx)).split(2048)]
            val=sum(losses)/len(vxx)
            if val<best:
                best=val
                checkpoint={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    model.cpu()
    def predict(a,hidden=False):
        shape=a.shape[:-1]
        a=a.reshape(-1,a.shape[-1]).copy()
        a[:,:norm_count]=(a[:,:norm_count]-mean)/std
        with torch.no_grad():
            feed=model.trunk if hidden else model
            return torch.cat([feed(v) for v in torch.from_numpy(a).split(4096)]).reshape(*shape,-1)
    return predict,best


def select(c,paid,valid,cost=COST):
    values=np.concatenate([c[...,None],np.where(valid,paid-cost[1:],-np.inf)],axis=-1)
    return values.argmax(-1)


def next_correct(correct):
    return correct[:,NEXT[DEPTH,1:].clip(0)].astype(np.float32)


def downstream(raw,h,correct,variant,cost=COST,restriction=None):
    c,_,_=forecasts(raw,torch.from_numpy(h[:,1:6]),variant)
    paid=raw[...,11:16].sigmoid().numpy()
    valid=VALID.copy()
    if restriction=="no_wait": valid[:,0]=False
    if restriction=="no_reveal": valid[:,1:]=False
    action=select(c,paid,valid,cost)
    dest=NEXT[DEPTH,action]
    reward=correct[np.arange(len(h))[:,None],dest]-cost[action]
    return reward.astype(np.float32),action


def trajectory(first,second,correct,cost=COST):
    n=len(first)
    row=np.arange(n)
    second=np.where(first==0,0,second)
    start=NEXT[0,first]
    dest=NEXT[start,second]
    assert (dest>=0).all()
    accuracy=correct[row,dest].astype(np.float32)
    total=cost[first]+cost[second]
    return dict(utility=accuracy-total,accuracy=accuracy,cost=total,first=first,second=second,dest=dest)


def rollout(raw,depth_raw,h,correct,root_variant,down_variant,bank=0,cost=COST,restriction=None,root_paid=None):
    c,_,_=forecasts(raw,torch.from_numpy(h[:,0]),root_variant)
    paid=raw[:,11+5*bank:16+5*bank].numpy() if root_paid is None else root_paid
    valid=np.ones(5,dtype=bool)
    if restriction=="no_wait": valid[0]=False
    if restriction=="no_reveal": valid[1:]=False
    first=select(c,paid,valid,cost)
    _,second=downstream(depth_raw,h,correct,down_variant,cost,restriction)
    return trajectory(first,second[np.arange(len(first)),np.maximum(first-1,0)],correct,cost)


def train_seed(file,args):
    start=time.monotonic()
    seed=int(file.stem.split("_")[-1])
    data=np.load(file)
    features=data["features"]
    y=data["labels"]
    ntrain,nval,ntest=data["split_sizes"]
    tr=np.arange(ntrain)
    va=np.arange(ntrain,ntrain+nval)
    te=np.arange(ntrain+nval,len(y))
    x,h=make_state(features)
    correct=h==y[:,None]
    labels=np.broadcast_to(y[:,None],h.shape)
    targets=next_correct(correct)
    fold=np.empty(ntrain,dtype=int)
    rng=np.random.default_rng(seed)
    for cls in range(10):
        ix=rng.permutation(tr[y[tr]==cls])
        fold[ix]=np.arange(len(ix))%3
    oof={}
    deployed={}
    fits={}
    def depth_fit(m,idx):
        def flatten(i):
            return (x[i,1:6].reshape(-1,x.shape[-1]),h[i,1:6].ravel(),labels[i,1:6].ravel(),
                    targets[i].reshape(-1,5),np.broadcast_to(VALID,(len(i),5,5)).reshape(-1,5))
        return fit(*flatten(idx),*flatten(va),m,seed,args.epochs,"depth",args.device)
    for m in VARIANTS:
        oof[m]=torch.zeros((ntrain,5,16))
        for f in range(3):
            predict,_=depth_fit(m,tr[fold!=f])
            oof[m][fold==f]=predict(x[tr[fold==f],1:6])
        predict,val=depth_fit(m,tr)
        deployed[m]=predict(x[:,1:6])
        fits[m]={"depth_validation":val}
        print(f"{seed} depth {m} {val:.5f}",flush=True)
    # Out-of-fold policy returns, and deployment returns on validation, are used as root labels.
    def model_name(m): return "J" if m.startswith("J-") else m
    def returns(m,idx,cost=COST,restriction=None):
        raw=oof[model_name(m)] if np.array_equal(idx,tr) else deployed[model_name(m)][idx]
        return downstream(raw,h[idx],correct[idx],m,cost,restriction)[0]
    root={}
    root_predict={}
    def fit_root(m,rt,rv,valid=None):
        valid=np.ones(rt.shape[-1],bool) if valid is None else valid
        def part(idx,tar):
            return x[idx,0],h[idx,0],y[idx],tar,np.broadcast_to(valid,tar.shape).copy()
        return fit(*part(tr,rt),*part(va,rv),m,seed,args.epochs,"root",args.device)
    for m in VARIANTS:
        choices=("J-direct","J-gather") if m=="J" else (m,)
        predict,val=fit_root(m,np.concatenate([returns(k,tr) for k in choices],1),
                             np.concatenate([returns(k,va) for k in choices],1))
        root[m]=predict(x[:,0])
        root_predict[m]=predict
        fits[m]["root_validation"]=val
        print(f"{seed} root {m} {val:.5f}",flush=True)
    results={}
    def add(name,rr,dd,variant,down=None,bank=None,cost=COST,restriction=None,paid=None):
        down=variant if down is None else down
        bank=int(down=="J-gather") if bank is None else bank
        results[name]=rollout(rr,dd,h[te],correct[te],variant,down,bank,cost,restriction,paid)
    for m in POLICIES:
        add(m,root[model_name(m)][te],deployed[model_name(m)][te],m)
    for rv,dv in (("J-direct","J-gather"),("J-gather","J-direct")):
        add(f"{rv}/{dv}",root["J"][te],deployed["J"][te],rv,dv)
    for restriction in ("no_wait","no_reveal"):
        valid=np.ones(5,bool)
        valid[0 if restriction=="no_wait" else slice(1,None)]=False
        predict,_=fit_root("J",returns("J-gather",tr,restriction=restriction),returns("J-gather",va,restriction=restriction),valid)
        add(restriction,predict(x[te,0]),deployed["J"][te],"J-gather","J-gather",0,restriction=restriction)
    # Myopic root fits only immediate correctness, then uses the learned adaptive depth policy.
    predict,_=fit_root("J",correct[tr,1:6].astype(np.float32),correct[va,1:6].astype(np.float32))
    add("myopic",predict(x[te,0]),deployed["J"][te],"J-gather",bank=0)
    # Predict all terminal correctness values before observing extra pixels.
    def open_part(idx):
        tar=correct[idx].astype(np.float32)
        return x[idx,0],h[idx,0],y[idx],tar,np.ones_like(tar)
    predict,_=fit(*open_part(tr),*open_part(va),"D",seed,args.epochs,"open",args.device)
    open_score=predict(x[te,0]).sigmoid().numpy()-STATE_COST
    dest=open_score.argmax(1)
    def terminal(name,terminal_state,accuracy=None,cost=None):
        # Pick first legal ordered path in fixed action order for a fixed terminal.
        first=np.zeros(ntest,dtype=int);second=first.copy()
        for a in range(6):
            for b in range(6):
                if a==0 and b!=0:continue
                d=NEXT[NEXT[0,a],b]
                if d<0:continue
                ii=terminal_state==d
                first[ii]=a;second[ii]=b
        results[name]=trajectory(first,second,correct[te])
    terminal("open_loop",dest)
    fixed_first=results["J-gather"]["first"]
    candidates=NEXT[NEXT[0,fixed_first]]
    candidates[fixed_first==0,1:]=-1
    best_suffix=np.where(candidates>=0,open_score[np.arange(ntest)[:,None],candidates.clip(0)],-np.inf).argmax(1)
    results["matched_open"]=trajectory(fixed_first,best_suffix,correct[te])
    for name,states in [("stop",[0]),("wait",[1]),("random_one",range(2,6)),("random_two",range(10,16)),("wait_random",range(6,10))]:
        states=list(states)
        acc=correct[te][:,states].mean(1)
        cost=np.full(ntest,STATE_COST[states].mean())
        results[name]=dict(utility=acc-cost,accuracy=acc,cost=cost)
    terminal("best_fixed",np.full(ntest,(correct[va].mean(0)-STATE_COST).argmax()))
    terminal("hindsight",(correct[te]-STATE_COST).argmax(1))
    # Confidence threshold control with fixed ordered plans selected on validation.
    confidence=torch.from_numpy(features[...,128:]).softmax(-1).numpy().max(-1)
    best=(-np.inf,None)
    for a in range(1,6):
        for b in range(1,6):
            if NEXT[a,b]<0:continue
            for threshold in np.linspace(0,1,21):
                first=np.where(confidence[va,0]>=threshold,0,a)
                terms=NEXT[0,first]
                for threshold2 in np.linspace(0,1,21):
                    second=np.where((first!=0)&(confidence[va,terms]<threshold2),b,0)
                    util=trajectory(first,second,correct[va])["utility"].mean()
                    if util>best[0]:best=(util,(a,b,threshold,threshold2))
    a,b,t1,t2=best[1]
    first=np.where(confidence[te,0]>=t1,0,a)
    second=np.where((first!=0)&(confidence[te,NEXT[0,first]]<t2),b,0)
    results["max_softmax"]=trajectory(first,second,correct[te])
    print(f"{seed} policies complete",flush=True)
    return locals()


def bins(values,val_values):
    return np.searchsorted(np.quantile(val_values,[.2,.4,.6,.8]),values,side="right")


def shuffled(values,groups,rng):
    result=values.copy()
    singleton=0
    flat_groups=groups.reshape(-1,groups.shape[-1])
    flat=result.reshape(len(flat_groups),*values.shape[groups.ndim-1:])
    _,inverse=np.unique(flat_groups,axis=0,return_inverse=True)
    for g in np.unique(inverse):
        idx=np.flatnonzero(inverse==g)
        singleton+=len(idx)==1
        flat[idx]=flat[rng.permutation(idx)]
    return result, singleton/len(flat_groups)


def finish_seed(ctx,args):
    seed=ctx["seed"]; x=ctx["x"]; h=ctx["h"]; y=ctx["y"]; correct=ctx["correct"]
    tr,va,te=(ctx[k] for k in ("tr","va","te"))
    root=ctx["root"]; deployed=ctx["deployed"]; oof=ctx["oof"]; results=ctx["results"]
    rng=np.random.default_rng(seed+4000)
    nt=len(te); n=len(tr)
    valid=VALID[:,1:]
    targets=ctx["targets"][:,:,1:]
    rows=np.arange(nt)[:,None]
    def choose_patch(scores):return np.where(valid,scores,-np.inf).argmax(-1)
    def hit(choice):return targets[te][rows,np.arange(5),choice]
    spatial={}
    scores={}
    selected={}
    spatial["random"]=np.broadcast_to((targets[te]*valid).sum(-1)/valid.sum(-1),(nt,5))
    fixed=np.where(valid,targets[va].mean(0),-np.inf).argmax(1)
    spatial["fixed"]=hit(np.broadcast_to(fixed,(nt,5)))
    confidence=ctx["confidence"]
    group=np.stack([np.broadcast_to(DEPTH,(nt,5)),h[te,1:6],bins(confidence[te,1:6],confidence[va,1:6])],-1)
    shuffle_diagnostics={}
    def store(name,score):
        scores[name]=score
        selected[name]=choose_patch(score)
        spatial[name]=hit(selected[name])
    for m in ("D","G","F"):
        store(m+"_native",deployed[m][te,:,12:16].sigmoid().numpy())
        sh=np.zeros((nt,5))
        for _ in range(args.permutations):
            choice,_=shuffled(selected[m+"_native"],group,rng)
            sh+=hit(choice)/args.permutations
        spatial[m+"_native_shuffled"]=sh
    for m in ("F","G"):
        def source(idx,raw):
            c,r,p=forecasts(raw,torch.from_numpy(h[idx,1:6]),m)
            return c,r,p
        c0,r0,_=source(tr,oof[m])
        cv,rv,_=source(va,deployed[m][va])
        ct,rt,pt=source(te,deployed[m][te])
        def selector_input(idx,c,r,mode):
            if mode=="Uniform": v=(1-np.eye(10,dtype=np.float32)[h[idx,1:6]])/9
            elif mode=="Sorted": v=np.sort(r,axis=-1)[...,::-1]
            else:v=r
            return np.concatenate([x[idx,1:6],c[...,None],v],-1).astype(np.float32)
        def part(idx,c,r,mode):
            inp=selector_input(idx,c,r,mode).reshape(-1,x.shape[-1]+11)
            return (inp,h[idx,1:6].ravel(),np.broadcast_to(y[idx,None],h[idx,1:6].shape).ravel(),
                    targets[idx].reshape(-1,4),np.broadcast_to(valid,(len(idx),5,4)).reshape(-1,4))
        for mode in ("Uniform","Learned","Sorted"):
            predict,_=fit(*part(tr,c0,r0,mode),*part(va,cv,rv,mode),"D",seed,args.epochs,"selector",args.device)
            name=m+"_"+mode
            store(name,predict(selector_input(te,ct,rt,mode)).sigmoid().numpy())
            if mode!="Learned":continue
            groups=np.stack([np.broadcast_to(DEPTH,(nt,5)),h[te,1:6],bins(ct,cv)],-1)
            for intervention in ("permuted","exchanged"):
                outcomes=np.zeros((nt,5));change=0;single=0
                for _ in range(args.permutations):
                    if intervention=="exchanged":
                        altered,sg=shuffled(rt,groups,rng)
                    else:
                        altered=rt.copy()
                        # A simpler masked permutation: draw random order of off-h values.
                        off=np.argsort((np.arange(10)==h[te,1:6,None])+rng.random(rt.shape),axis=-1)[...,:9]
                        dest=np.argsort(np.arange(10)==h[te,1:6,None],axis=-1,kind="stable")[...,:9]
                        np.put_along_axis(altered,dest,np.take_along_axis(rt,off,-1),-1)
                        sg=0.
                    choice=choose_patch(predict(selector_input(te,ct,altered,"Learned")).sigmoid().numpy())
                    outcomes+=hit(choice)/args.permutations
                    change+=np.mean(choice!=selected[name])/args.permutations
                    single+=sg/args.permutations
                spatial[name+"_"+intervention]=outcomes
                shuffle_diagnostics[name+"_"+intervention]={"changed":change,"singleton":single}
    # First-region intervention. Apply exactly one common J-gather downstream policy.
    _,common_second=downstream(deployed["J"][te],h[te],correct[te],"J-gather")
    def forced(first):
        return trajectory(first,common_second[np.arange(nt),first-1],correct[te])
    forced_results={}
    first_groups=np.stack([h[te,0],bins(confidence[te,0],confidence[va,0])],-1)
    for model in ("J","D","F","G"):
        bank=1 if model=="J" else 0
        first=root[model][te,12+5*bank:16+5*bank].numpy().argmax(1)+2
        rr=forced(first)
        rr["immediate"]=correct[te,np.array(NEXT[0,first])].astype(np.float32)
        forced_results[model]=rr
        average=np.zeros(nt)
        immediate=np.zeros(nt)
        for _ in range(args.permutations):
            shuffled_first,_=shuffled(first,first_groups,rng)
            average+=forced(shuffled_first)["utility"]/args.permutations
            immediate+=correct[te,NEXT[0,shuffled_first]]/args.permutations
        forced_results[model+"_shuffled"]=dict(utility=average,immediate=immediate)
    random=[forced(np.full(nt,a)) for a in range(2,6)]
    forced_results["random"]=dict(utility=np.mean([r["utility"] for r in random],0),immediate=correct[te,2:6].mean(1))
    _,vs=downstream(deployed["J"][va],h[va],correct[va],"J-gather")
    fixed=np.argmax([trajectory(np.full(len(va),a),vs[:,a-1],correct[va])["utility"].mean() for a in range(2,6)])+2
    forced_results["fixed"]=forced(np.full(nt,fixed))
    forced_results["fixed"]["immediate"]=correct[te,fixed].astype(np.float32)
    # Second reveal targeting on identical visited states.
    policy=results["J-gather"]
    reached=policy["first"]!=0
    paid=policy["second"]>=2
    ii=np.flatnonzero(reached & paid)
    second_matched=dict(n=int(len(ii)),chosen=float(policy["accuracy"][ii].mean()) if len(ii) else None,
        random=float(spatial["random"][ii,policy["first"][ii]-1].mean()) if len(ii) else None)
    # Continuation price refits on fixed root features.
    for factor in (.5,1.,2.):
        cost=COST*factor
        for m in POLICIES:
            model=ctx["model_name"](m)
            trunk=ctx["root_predict"][model]
            tr_h=trunk(x[tr,0],hidden=True).numpy()
            va_h=trunk(x[va,0],hidden=True).numpy()
            te_h=trunk(x[te,0],hidden=True).numpy()
            # Linear least squares over a fixed representation minimizes squared return error.
            a=np.column_stack([tr_h,np.ones(len(tr_h))])
            rt=ctx["returns"](m,tr,cost)
            coef=np.linalg.lstsq(a,rt,rcond=None)[0]
            estimated=np.column_stack([te_h,np.ones(len(te_h))])@coef
            suffix=str(factor)
            results[m+"_price_refit_"+suffix]=rollout(root[model][te],deployed[model][te],h[te],correct[te],m,m,int(m=="J-gather"),cost,root_paid=estimated)
            results[m+"_price_frozen_"+suffix]=rollout(root[model][te],deployed[model][te],h[te],correct[te],m,m,int(m=="J-gather"),cost)
    # Counterfactual offered class. Use the same continuation scores and second policy.
    logits=ctx["features"][:,0,128:]
    top=np.argsort(-logits,axis=1)[:,:2]
    gap=logits[np.arange(len(y)),top[:,0]]-logits[np.arange(len(y)),top[:,1]]
    affected=gap[te]<=np.quantile(gap[va],.25)
    offered=top[te,1]
    original=root["J"][te]
    changed_x=x[te,0].copy()
    changed_x[:,-10:]=np.eye(10)[offered]
    changed=ctx["root_predict"]["J"](changed_x)
    common_paid=original[:,16:21].numpy()
    stress={}
    def stressed(name,c):
        first=select(c,common_paid,np.ones(5,bool))
        result=forced(first.clip(1))
        util=np.where(first==0,(offered==y[te]).astype(float),result["utility"])
        stress[name]=dict(brier=float(np.mean((c[affected]-(offered[affected]==y[te][affected]))**2)),
                          utility=float(util[affected].mean()),n=int(affected.sum()))
    stressed("J-direct",changed[:,0].sigmoid().numpy())
    for m in ("J-gather","F","G"):
        rr=root[ctx["model_name"](m)][te]
        _,_,p=forecasts(rr,torch.from_numpy(h[te,0]),m)
        stressed(m,p[np.arange(nt),offered])
    # Informed direct comparator sees balanced top-two offers during training.
    def offer_part(idx):
        xx=np.repeat(x[idx,0],2,axis=0)
        hh=top[idx].ravel()
        yy=np.repeat(y[idx],2)
        xx[:,-10:]=np.eye(10)[hh]
        target=(hh==yy).astype(np.float32)[:,None]
        return xx,hh,yy,target,np.ones_like(target)
    predict,_=fit(*offer_part(tr),*offer_part(va),"D",seed,args.epochs,"open",args.device)
    stressed("direct_top_two",predict(changed_x).sigmoid().numpy()[:,0])
    # Save probabilities and calibration targets on common and visited states.
    diagnostics={}
    calibration={}
    for m in POLICIES:
        model=ctx["model_name"](m)
        c,r,p=forecasts(deployed[model][te],torch.from_numpy(h[te,1:6]),m)
        croot,_,proot=forecasts(root[model][te],torch.from_numpy(h[te,0]),m)
        cc=np.column_stack([croot,c])
        observed=correct[te,:6]
        wrong=~observed[:,1:6]
        true_prob=p[np.arange(nt)[:,None],np.arange(5),y[te,None]]
        alternative=r[np.arange(nt)[:,None],np.arange(5),y[te,None]]
        chosen=results[m]["first"]
        visited_c=cc[np.arange(nt),chosen]
        visited_y=observed[np.arange(nt),chosen]
        diagnostics[m]=dict(brier_root=float(np.mean((croot-observed[:,0])**2)),
                            brier_depth=float(np.mean((c-observed[:,1:6])**2)),
                            brier_visited=float(np.mean((visited_c-visited_y)**2)),
                            categorical_nll=float(-np.log(true_prob.clip(1e-12)).mean()),
                            alternative_nll=float(-np.log(alternative[wrong].clip(1e-12)).mean()),
                            alternative_top1=float(np.mean((r.argmax(-1)==y[te,None])[wrong])),
                            error_states=int(wrong.sum()))
        calibration[m]=dict(c=cc,correct=observed,visited_c=visited_c,visited_y=visited_y)
    # On common root states, compare predicted versus realized continuation utility.
    gain_diagnostics={}
    for m in POLICIES:
        model=ctx["model_name"](m)
        bank=int(m=="J-gather")
        c,_,_=forecasts(root[model][te],torch.from_numpy(h[te,0]),m)
        actual,_=downstream(deployed[model][te],h[te],correct[te],m)
        prediction=root[model][te,11+bank*5:16+bank*5].numpy()-COST[1:]
        gain_diagnostics[m]=dict(predicted_gain=(prediction-c[:,None]).mean(0).tolist(),
                                 observed_gain=(actual-COST[1:]-correct[te,0,None]).mean(0).tolist())
    common=root["J"][te,16:21].numpy()
    cd,_,_=forecasts(root["J"][te],torch.from_numpy(h[te,0]),"J-direct")
    cg,_,_=forecasts(root["J"][te],torch.from_numpy(h[te,0]),"J-gather")
    a=select(cd,common,np.ones(5,bool));b=select(cg,common,np.ones(5,bool))
    potential=(common-COST[1:]).argmax(1)+1
    shared=forced(potential)["utility"]-correct[te,0]
    disagreements={}
    for label,group in (("direct_stops",(a==0)&(b!=0)),("gather_stops",(b==0)&(a!=0))):
        disagreements[label]=dict(n=int(group.sum()),net_gain=float(shared[group].mean()) if group.any() else None)
    summary=dict(seed=seed,fits=ctx["fits"],student_seconds=float(ctx["data"]["seconds"]),
                 observer_seconds=time.monotonic()-ctx["start"],student_accuracy=correct[te].mean(0).tolist(),
                 student_brier=np.mean((torch.from_numpy(ctx["features"][te,:,128:]).softmax(-1).numpy()-np.eye(10)[y[te,None]])**2,axis=(0,2)).tolist(),
                 diagnostics=diagnostics,stress=stress,second_matched=second_matched,shuffle=shuffle_diagnostics,
                 gains=gain_diagnostics,disagreements=disagreements)
    def compact(traj):
        ans={k:float(np.mean(v)) for k,v in traj.items() if k in ("utility","accuracy","cost","immediate")}
        if "first" in traj:
            a,b=traj["first"],traj["second"]
            ans["depth"]=[float(np.mean((a!=0).astype(int)+(b!=0)==k)) for k in range(3)]
            ans["sequence_counts"]=np.bincount(a*6+b,minlength=36).tolist()
            ans["frequency_wait"]=float(np.mean((a==1)|(b==1)))
            ans["frequency_reveal"]=float(np.mean((a>=2)|(b>=2)))
            pre=correct[te,0]
            mid=correct[te,NEXT[0,a]]
            post=correct[te,traj["dest"]]
            ans["transitions"]=[]
            for act,from_,to_ in ((a,pre,mid),(b,mid,post)):
                for j in range(1,6):
                    take=act==j
                    ans["transitions"].append(dict(action=j,n=int(take.sum()),corrected=int((take & ~from_ & to_).sum()),spoiled=int((take & from_ & ~to_).sum())))
        return ans
    summary["policies"]={k:compact(v) for k,v in results.items()}
    summary["forced"]={k:compact(v) for k,v in forced_results.items()}
    summary["spatial"]={}
    for name,v in spatial.items():
        record=dict(accuracy=float(v.mean()),after_wait=float(v[:,0].mean()),after_reveal=float(v[:,1:].mean()))
        if name in selected:
            a=selected[name]
            before=correct[te,1:6]
            record.update(counts=np.bincount(a.ravel(),minlength=4).tolist(),
                          corrected=int(np.sum(~before & (v==1))),spoiled=int(np.sum(before & (v==0))),
                          disagreement_uniform=int(np.sum(a!=selected.get(name.split("_")[0]+"_Uniform",a))))
        summary["spatial"][name]=record
    arrays={"labels":y[te],"student_h":h[te],"student_correct":correct[te],"student_confidence":confidence[te]}
    for name,v in results.items():
        for k,val in v.items():arrays[f"policy_{name}_{k}"]=val
    for name,v in spatial.items():arrays[f"spatial_{name}"]=v
    for name,v in selected.items():arrays[f"selected_{name}"]=v
    for name,v in scores.items():arrays[f"patch_scores_{name}"]=v
    for name,v in forced_results.items():
        for k,val in v.items():arrays[f"forced_{name}_{k}"]=val
    for name,v in calibration.items():
        for k,val in v.items():arrays[f"cal_{name}_{k}"]=val
    for m in ("F","G"):
        c,r,p=forecasts(deployed[m][te],torch.from_numpy(h[te,1:6]),m)
        arrays[f"alternatives_{m}"]=r
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/f"seed_{seed}.npz",**arrays)
    (args.out/f"seed_{seed}.json").write_text(json.dumps(summary,indent=2))
    print(f"seed {seed} complete after {summary['observer_seconds']:.1f}s",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=HERE/"sequential_cifar_cache")
    p.add_argument("--out",type=Path,default=HERE/"sequential_cifar_results")
    p.add_argument("--start",type=int,default=200)
    p.add_argument("--seeds",type=int,default=10)
    p.add_argument("--epochs",type=int,default=25)
    p.add_argument("--permutations",type=int,default=100)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="cpu")
    p.add_argument("--wait-for-cache",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    validate_math()
    args.out.mkdir(parents=True,exist_ok=True)
    import platform
    import scipy
    import matplotlib
    (args.out/"configuration.json").write_text(json.dumps({**vars(args),"cache":str(args.cache),"out":str(args.out),
       "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
       "scipy":scipy.__version__,"matplotlib":matplotlib.__version__},indent=2))
    for seed in range(args.start,args.start+args.seeds):
        path=args.cache/f"seed_{seed}.npz"
        while args.wait_for_cache and not path.exists():
            time.sleep(10)
        if (args.out/f"seed_{seed}.json").exists():continue
        ctx=train_seed(path,args)
        finish_seed(ctx,args)


if __name__=="__main__":
    main()
