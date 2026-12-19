"""Report paired hypothesis-guided reveal results with diagnostic plots."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
import torch

from sequential_cifar_student import HERE, NEXT, STATES, PIXEL_MASKS, view, load_data, split
from hypothesis_guided_reveal import VALID, MODELS

CLASSES=("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")
PATCHES=("TL","TR","BL","BR")


def interval(a):
    a=np.asarray(a,dtype=float)
    if len(a)<2:return a.mean(),np.nan,np.nan
    m=a.mean(); half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return m,m-half,m+half


def fmt(x,d=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def ci_text(a):
    m,l,h=interval(a)
    return f"{fmt(m)} [{fmt(l)}, {fmt(h)}]"


def crossed(a,seed):
    a=np.array(a,dtype=np.float64)
    if a.shape[0]<2:return np.array([np.nan,np.nan])
    rng=np.random.default_rng(seed)
    boot=np.empty(2000)
    for k in range(len(boot)):
        s=rng.integers(len(a),size=len(a))
        ids=rng.integers(a.shape[1],size=a.shape[1])
        boot[k]=a[s].mean(0)[ids].mean()
    return np.quantile(boot,[.025,.975])


def outcomes(data,split,name):
    return np.stack([z[f"{split}_{name}_outcome"] for z in data])


def contrast(data,split,a,b,seed):
    d=(outcomes(data,split,a)-outcomes(data,split,b)).mean(-1)*1000
    return dict(mean=float(d.mean()),t_ci=list(interval(d.mean(1))[1:]),
                bootstrap_ci=crossed(d,seed).tolist(),per_seed=d.mean(1).tolist())


def calibration(pred,target):
    pred=np.asarray(pred).ravel();target=np.asarray(target).ravel()
    ix=np.minimum((pred*15).astype(int),14)
    n=np.bincount(ix,minlength=15)
    p=np.bincount(ix,weights=pred,minlength=15)/np.maximum(n,1)
    y=np.bincount(ix,weights=target,minlength=15)/np.maximum(n,1)
    ece=np.sum(n*abs(p-y))/len(pred)
    return p,y,n,ece


def main(args):
    results=args.results
    configs=json.loads((results/"configuration.json").read_text())
    files=sorted(results.glob("seed_*.json"))
    if not files:raise RuntimeError("No completed seeds")
    summaries=[json.loads(f.read_text()) for f in files]
    data=[np.load(f.with_suffix(".npz")) for f in files]
    seeds=[s["seed"] for s in summaries]
    ns=len(seeds)
    comparisons=[("full_F_learned","full_F_exchange"),("full_F_learned","full_F_permute"),
                 ("full_F_learned","full_F_uniform"),("full_F_learned","full_F_prior"),
                 ("full_F_learned","direct"),("full_F_learned","concat_learned"),
                 ("full_F_learned","concat_uniform"),("full_F_learned","random"),("full_F_learned","fixed"),
                 ("full_G_learned","full_G_exchange"),("full_G_learned","full_G_permute"),("full_G_learned","full_G_uniform"),
                 ("full_F_learned","full_G_learned"),("full_F_learned","bce_F_learned"),
                 ("full_F_learned","global_rank_F_learned"),("global_rank_F_learned","global_bce_F_learned"),
                 ("bce_F_learned","global_bce_F_learned")]
    comparisons.extend((m+"_"+src+"_learned",m+"_"+src+"_exchange") for m in MODELS[1:] for src in ("F","G"))
    comparisons.extend((m+"_"+src+"_learned",m+"_"+src+"_uniform") for m in MODELS[1:] for src in ("F","G"))
    all_contrasts={s:{a+" minus "+b:contrast(data,s,a,b,2031+i) for i,(a,b) in enumerate(comparisons)}
                   for s in ("internal","test")}
    def mean(split,name,key):
        values=[s["splits"][split][name].get(key) for s in summaries]
        values=[v for v in values if v is not None]
        return np.mean(values,axis=0) if values else None
    def record(split,name,key):return [s["splits"][split][name][key] for s in summaries]
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    aggregate=dict(config=configs,seeds=seeds,contrasts=all_contrasts,means={})
    lines=["# Which patch would resolve this particular confusion? — experiment report","",
           f"**Run status:** {ns} of {configs['seeds']} requested paired student seeds. "+("Training-pipeline smoke run." if configs["smoke"] else ("Short-budget pilot on the predeclared internal and official test splits." if configs.get("pilot") else "Completed evaluation on the predeclared internal and official test splits.")),
           "",f"Seeds {', '.join(map(str,seeds))}. The internal replication uses {configs['sizes']['internal']:,} images per seed, previously available to earlier observers but excluded from all new fits. The locked secondary replication uses {configs['sizes']['test']:,} official test images per seed.",
           "", "## Design and reproducibility","",
           "We reuse the frozen CIFAR-10 student at epoch 8 and epoch 20 and its cached 16 observable states. "
           "The five depth-one states each offer three or four legal final quadrant reveals. Each forced reveal costs 0.010. "
           "Training and evaluation use all first-action states per original image. Correct answers before the reveal may be spoiled. "
           "The class-conditioned network learns a separate post-reveal correctness probability for every candidate true class. "
           "Only the observed true-class column receives BCE and paired ranking supervision. "
           "The deployment score is (1−c) times the alternative-weighted recovery probability minus c times the loss probability and the reveal cost. "
           "The F and G certainty distributions are refitted and cross-fitted over three image-level folds.",
           "", "The main response model receives current visible pixels, a binary visibility mask, global embedding, logits, class and checkpoint, quadrant coordinates, and a learned ordered class-pair query. "
           "The direct spatial control sees the same visible information, certainty and alternatives. The four response variants cross local evidence and ranking loss. "
           "The absolute BCE is the validation checkpoint criterion. Alternative-weight exchanges preserve first action, predicted class and validation-defined certainty quintile. "
           "Within-state permutations retain the nine off-class weights. The hard-label probe uses the actual class only for initially wrong examples.",
           "",
           f"Fitting sizes {configs['sizes']}, {configs['epochs']} response and concatenation epochs, {configs.get('source_epochs',configs['epochs'])} belief-source epochs, AdamW learning rate 0.001 and weight decay 0.0001. "
           f"The response models train on {configs['device']} with nominal batches of 64 images × five states. "
           f"Probability and concatenation models reuse the original CPU training function (256 flattened states per batch). "
           f"Each exchange/permutation result averages {configs['permutations']} draws. Package versions Python {configs['python']}, PyTorch {configs['torch']}, NumPy {configs['numpy']}, SciPy {__import__('scipy').__version__}, Matplotlib {matplotlib.__version__}. "
           f"Recorded experiment time summed across seeds {sum(s['seconds'] for s in summaries)/60:.1f} minutes.",
           "", "Split SHA-256 hashes",""]
    lines += [f"- {k} `{v}`" for k,v in configs["split_hashes"].items()]
    lines += ["","Reproduce from repository root.","","```sh",
              f"python3 -B research/answer_uncertainty/hypothesis_guided_reveal.py --device {configs['device']} "+(f"--pilot --epochs {configs['epochs']} --source-epochs {configs.get('source_epochs',25)} --out research/answer_uncertainty/{results.name}" if configs.get("pilot") else ""),
              f"python3 -B research/answer_uncertainty/summarize_hypothesis_guided_reveal.py --results research/answer_uncertainty/{results.name}","```","",
              f"See [specification]({os.path.relpath(HERE / 'hypothesis_guided_reveal_spec.md',out)}) and [per-seed result directory]({os.path.relpath(results,out)}).",
              "", "### Training diagnostics","",
              "| Model | Parameters | Mean best epoch | Mean validation BCE | Mean seconds per seed |",
              "|---|---:|---:|---:|---:|"]
    for model in (*MODELS,"direct","concat_learned","concat_uniform"):
        records=[s["fits"][model] for s in summaries]
        avg=lambda k:np.mean([r[k] for r in records]) if k in records[0] else None
        lines.append(f"| {model} | {fmt(avg('parameters'),0)} | {fmt(avg('epoch'),1)} | {fmt(avg('validation'),5)} | {fmt(avg('time'),1)} |")
    for split in ("internal","test"):
        title="Internal replication" if split=="internal" else "Official CIFAR-10 replication"
        lines += ["",f"## {title}","",
                  "| Selector | Forced accuracy | Recovery / initial errors | Damage / initial correct | After Wait | After reveal | Optional utility | Optional reveal rate |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        names=[k for k in summaries[0]["splits"][split] if not k.endswith("_conditional")]
        aggregate["means"][split]={}
        for name in names:
            aggregate["means"][split][name]={k:float(mean(split,name,k)) for k in ("accuracy","recovery","damage")}
            fields=[mean(split,name,k) for k in ("accuracy","recovery","damage","after_wait","after_reveal","optional_utility","optional_reveal")]
            lines.append(f"| {name} | "+" | ".join(fmt(v,5) for v in fields)+" |")
        lines+=["","Forced utility equals accuracy minus 0.010. The Stop row has zero cost and supplies the always-stop utility. "
                "Optional utility includes the selected reveal cost only when its predicted gain is positive. All states, including ones where every reveal has the same correctness, enter the estimates.","",
                "| Contrast | Extra correct per 1,000 reveals [95% seed t interval] | Crossed bootstrap 95% interval |",
                "|---|---:|---:|"]
        for (a,b),r in zip(comparisons,all_contrasts[split].values()):
            lines.append(f"| {a} − {b} | {fmt(r['mean'])} [{fmt(r['t_ci'][0])}, {fmt(r['t_ci'][1])}] | [{fmt(r['bootstrap_ci'][0])}, {fmt(r['bootstrap_ci'][1])}] |")
        lines+=["","The crossed bootstrap independently resamples seeds and image IDs 2,000 times and preserves all five views per image. "
                "The seed interval conditions on the shared evaluation images. The practical target is 2 extra correct answers per thousand. "
                "Only the internal F learned-versus-exchanged comparison is primary.","",
                "| Seed | Learned − exchanged | Learned − uniform | Learned − direct |",
                "|---:|---:|---:|---:|"]
        for i,seed in enumerate(seeds):
            vals=[all_contrasts[split]["full_F_learned minus "+b]["per_seed"][i] for b in ("full_F_exchange","full_F_uniform","direct")]
            lines.append(f"| {seed} | "+" | ".join(fmt(v) for v in vals)+" |")
        cur=np.stack([z[f"{split}_current"] for z in data])
        target=np.stack([z[f"{split}_target"] for z in data]).astype(bool)
        mixed=(target & VALID).any(-1)&(~target & VALID).any(-1)
        source_r=np.stack([z[f"{split}_F_r"] for z in data])
        y=np.stack([z[f"{split}_y"] for z in data])
        alt_correct=source_r.argmax(-1)==y[...,None]
        a=outcomes(data,split,"full_F_learned")
        e=outcomes(data,split,"full_F_exchange")
        u=outcomes(data,split,"full_F_uniform")
        lines+=["",f"Matched states {cur.size:,}, initial errors {int((~cur).sum()):,}, initially correct {int(cur.sum()):,}, "
                f"states with mixed reveal outcomes {int(mixed.sum()):,}. "
                f"The leading F alternative is correct in {int((alt_correct&~cur).sum()):,} initial errors.",
                "", "| Diagnostic subgroup | States | Learned − exchanged per 1,000 | Learned − uniform per 1,000 |",
                "|---|---:|---:|---:|"]
        for label,mask in [("Initially wrong",~cur),("Initially correct",cur),("Mixed patch outcomes",mixed),
                          ("Mixed and initially wrong",mixed&~cur),("Mixed, wrong, correct leading alternative",mixed&~cur&alt_correct),
                          ("Mixed, wrong, incorrect leading alternative",mixed&~cur&~alt_correct),("Same outcomes",~mixed)]:
            lines.append(f"| {label} | {int(mask.sum()):,} | {fmt((a-e)[mask].mean()*1000 if mask.any() else None)} | {fmt((a-u)[mask].mean()*1000 if mask.any() else None)} |")
        lines+=["","The preceding subgroups use realized hidden outcomes or the true class for diagnosis. They are unavailable to a deployed selector.","",
                "| Alternative-weight intervention | Fraction of changed selections | Singleton rate | TL / TR / BL / BR fraction |",
                "|---|---:|---:|---|"]
        for name in names:
            change=mean(split,name,"changed")
            counts=mean(split,name,"counts")
            if change is None and counts is None:continue
            frac=" / ".join(fmt(v,3) for v in counts/counts.sum()) if counts is not None else "—"
            lines.append(f"| {name} | {fmt(change,4)} | {fmt(mean(split,name,'singleton'),4)} | {frac} |")
        lines+=["","| Paired comparison (F learned vs) | Correct gained | Correct lost | Unchanged | Patch disagreements |",
                "|---|---:|---:|---:|---:|"]
        for name in ("full_F_uniform","full_F_prior","direct","concat_learned"):
            other=outcomes(data,split,name)
            d=a-other
            aa=np.stack([z[f"{split}_full_F_learned_choice"] for z in data])
            bb=np.stack([z[f"{split}_{name}_choice"] for z in data])
            lines.append(f"| {name} | {int((d>0).sum()):,} | {int((d<0).sum()):,} | {int((d==0).sum()):,} | {int((aa!=bb).sum()):,} |")
        # First exchange gives paired binary counts; the aggregate mean above includes every exchange.
        first=np.stack([np.take_along_axis(z[f"{split}_target"],z[f"{split}_full_F_exchange_first_choice"][...,None],-1)[...,0] for z in data])
        first_choices=np.stack([z[f"{split}_full_F_exchange_first_choice"] for z in data])
        d=a-first
        lines.append(f"| First recorded exchange | {int((d>0).sum()):,} | {int((d<0).sum()):,} | {int((d==0).sum()):,} | {int((aa!=first_choices).sum()):,} |")
        lines+=["","| Conditional response model | Observed-class BCE | Brier |","|---|---:|---:|"]
        for model in MODELS:
            lines.append(f"| {model} | {fmt(mean(split,model+'_conditional','bce'),5)} | {fmt(mean(split,model+'_conditional','brier'),5)} |")
        lines+=["","| Model and weights | Selected forecast Brier | ECE | Predicted net gain | Realized net gain |",
                "|---|---:|---:|---:|---:|"]
        for name in ("direct","concat_learned","concat_uniform","full_F_learned","full_F_uniform","full_G_learned","bce_F_learned","global_rank_F_learned"):
            pred=np.concatenate([z[f"{split}_{name}_predicted"] for z in data])
            observed=outcomes(data,split,name)
            ece=calibration(pred,observed)[-1]
            lines.append(f"| {name} | {fmt(mean(split,name,'brier'),5)} | {fmt(ece,5)} | {fmt(mean(split,name,'predicted_gain'),5)} | {fmt(mean(split,name,'realized_gain'),5)} |")
    primary=all_contrasts["internal"]["full_F_learned minus full_F_exchange"]
    rep=all_contrasts["test"]["full_F_learned minus full_F_exchange"]
    perm=all_contrasts["internal"]["full_F_learned minus full_F_permute"]
    direct=all_contrasts["internal"]["full_F_learned minus direct"]
    concat=all_contrasts["internal"]["full_F_learned minus concat_learned"]
    supports=lambda r: np.isfinite(r["t_ci"][0]) and r["t_ci"][0]>0
    primary_yes=supports(primary) and primary["bootstrap_ci"][0]>0 and rep["mean"]>0
    identity_yes=primary_yes and supports(perm)
    architecture_yes=identity_yes and supports(direct) and supports(concat)
    lines += ["","## Interpretation","",
              f"**Primary endpoint.** The internal learning-versus-exchange gain is {fmt(primary['mean'])} [{fmt(primary['t_ci'][0])}, {fmt(primary['t_ci'][1])}] correct answers per thousand. "
              f"The locked replication difference is {fmt(rep['mean'])}. "
              +("Both internal intervals are positive and the replication has the same direction." if primary_yes else "The predeclared primary criterion is not met."),
              "",
              f"**Alternative identity.** Within-state permutation gives a difference of {fmt(perm['mean'])} per thousand. "
              +("The primary and permutation conditions support an identity-specific effect." if identity_yes else "The two required conditions leave identity-specific evidence unresolved."),
              "",
              f"**Architecture.** The full F model differs from the matched direct spatial model by {fmt(direct['mean'])} and from the concatenation model by {fmt(concat['mean'])} correct answers per thousand. "
              +("The predeclared architectural criterion is met." if architecture_yes else "The predeclared architectural improvement criterion is not met."),
              "",
              "Only the true-class column receives supervision for each image. All observed columns are supervised on images with their actual class. The remaining columns are model predictions. "
              "High alternative-class probability quality alone cannot guarantee useful action selection. The relevant quantity is the expected difference across legal regions, weighted by beliefs and the loss risk. "
              "The explicit mixture provides a controlled intervention on those weights. Changes to the weights can still change decisions through estimation errors in the class-conditioned responses.",
              "",
              "![Paired reveal effects](hypothesis_guided_reveal_effects.png)","",
              "![Recovery and damage](hypothesis_guided_reveal_recovery_damage.png)","",
              "![Selected-score calibration](hypothesis_guided_reveal_calibration.png)",""]
    if not configs["smoke"]:
        lines += ["The heatmaps below use the lowest-ID beneficial and harmful disagreements under the first recorded exchange. "
                  "Gray denotes an illegal reveal. Values are conditional recovery probabilities for the top alternatives and conditional damage for the current class.","",
                  "![Class-conditioned recovery and damage maps](hypothesis_guided_reveal_heatmaps.png)",""]
    if configs.get("pilot"):
        lines += ["### Pilot scope","","The criteria above apply to the shortened learning budget. They cannot by themselves establish performance after the full 25-epoch optimization. Compare validation convergence and effect directions before authorizing an extended experiment.",""]
    (out/"hypothesis_guided_reveal_report.md").write_text("\n".join(lines)+"\n")
    (out/"hypothesis_guided_reveal_summary.json").write_text(json.dumps(aggregate,indent=2))
    figures(data,summaries,seeds,comparisons,all_contrasts,args,configs)


def figures(data,summaries,seeds,comparisons,contrasts,args,config):
    out=args.out
    pairs=comparisons[:17]
    fig,ax=plt.subplots(figsize=(10,8),layout="constrained")
    for i,(a,b) in enumerate(pairs):
        for split,offset,color in (("internal",-.13,"#176c9e"),("test",.13,"#219174")):
            v=contrasts[split][a+" minus "+b];m=v["mean"];lo,hi=v["t_ci"]
            ax.errorbar(m,i+offset,xerr=[[m-lo],[hi-m]] if np.isfinite(lo) else None,fmt="o",color=color,
                        label=split if i==0 else None,capsize=3)
    ax.axvline(0,color="gray",lw=1);ax.axvline(2,color="#ad8a48",linestyle=":",lw=1)
    ax.set(yticks=range(len(pairs)),yticklabels=[a+" − "+b for a,b in pairs],xlabel="Additional correct answers per 1,000 reveals (95% seed t interval)",title="Paired acquisition-policy effects")
    ax.invert_yaxis();ax.legend(frameon=False);ax.grid(axis="x",alpha=.18)
    fig.savefig(out/"hypothesis_guided_reveal_effects.png",dpi=180);plt.close(fig)
    names=("random","fixed","concat_uniform","concat_learned","direct","full_F_uniform","full_F_learned","full_F_exchange","full_G_learned","bce_F_learned","global_rank_F_learned")
    fig,axes=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
    for ax,split_name in zip(axes,("internal","test")):
        for k,name in enumerate(names):
            x=np.mean([s["splits"][split_name][name]["damage"] for s in summaries])
            y=np.mean([s["splits"][split_name][name]["recovery"] for s in summaries])
            ax.scatter(x,y,label=name,s=50,marker=["o","s","^","D"][k%4],color=plt.cm.tab20(k))
        ax.set(title=split_name.capitalize(),xlabel="Damage rate (lower is better)",ylabel="Recovery rate (higher is better)")
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8,loc="center left",bbox_to_anchor=(1.02,.5),frameon=False)
    fig.savefig(out/"hypothesis_guided_reveal_recovery_damage.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for ax,split_name in zip(axes,("internal","test")):
        for name in ("direct","concat_learned","full_F_learned","full_G_learned","bce_F_learned"):
            p=np.concatenate([z[f"{split_name}_{name}_predicted"] for z in data])
            y=outcomes(data,split_name,name)
            cc,yy,n,e=calibration(p,y)
            ax.plot(cc[n>0],yy[n>0],".-",label=f"{name} · ECE {e:.3f}")
        ax.plot([0,1],[0,1],"--",color="#777",lw=1)
        ax.set(title=split_name.capitalize(),xlabel="Predicted correctness of selected reveal",ylabel="Observed correctness",xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=7,frameon=False)
    fig.savefig(out/"hypothesis_guided_reveal_calibration.png",dpi=180);plt.close(fig)
    if config["smoke"]:return
    images,labels,test,_=load_data(args.data if args.data else Path(config["data"]))
    _,observer,validation=split(labels,(3000,1500,500))
    rgb=np.concatenate([images[observer],images[validation],test])
    fig,axes=plt.subplots(2,5,figsize=(14,6.5),layout="constrained")
    cmap=plt.cm.viridis.copy();cmap.set_bad("#d9d9d9")
    for row,positive in enumerate((True,False)):
        candidates=[]
        for s,z in enumerate(data):
            a=z["internal_full_F_learned_choice"];b=z["internal_full_F_exchange_first_choice"]
            target=z["internal_target"]
            d=np.take_along_axis(target,a[...,None],-1)[...,0]-np.take_along_axis(target,b[...,None],-1)[...,0]
            for i,j in np.argwhere((a!=b)&(d>0 if positive else d<0)):
                candidates.append((int(z["internal_ids"][i]),s,int(j),int(i)))
        if not candidates:
            for ax in axes[row]:ax.axis("off")
            axes[row,0].set_title("No qualifying disagreement")
            continue
        image_id,s,j,i=min(candidates);z=data[s];state=j+1
        h=int(z["internal_h"][i,j]);y=int(z["internal_y"][i]);c=float(z["internal_F_c"][i,j])
        r=z["internal_F_r"][i,j];exchange=z["internal_full_F_exchange_first_r"][i,j]
        top=np.argsort(-r)[:2];response=z["internal_responses"][i,j]
        image=torch.from_numpy(rgb[image_id:image_id+1]).float()/255
        def display(ax,state,title):
            _,mask=STATES[state]
            ax.imshow(view(image,PIXEL_MASKS[mask:mask+1])[0,:3].permute(1,2,0))
            ax.set_title(title,fontsize=9);ax.axis("off")
        display(axes[row,0],state,f"{'Beneficial' if positive else 'Harmful'} · #{image_id}\nseed {seeds[s]}, truth {CLASSES[y]}\nstudent {CLASSES[h]}, c={c:.2f}")
        for k,cls in enumerate([*top,h]):
            ax=axes[row,k+1]
            score=response[:,cls] if cls!=h else 1-response[:,cls]
            score=np.where(VALID[j],score,np.nan).reshape(2,2)
            ax.imshow(score,vmin=0,vmax=1,cmap=cmap)
            for a in range(4):
                val=score.ravel()[a]
                if np.isfinite(val):ax.text(a%2,a//2,f"{val:.2f}",ha="center",va="center",color="white" if val<.55 else "black")
            ax.set_title(f"{CLASSES[cls]} recovery\nr={r[cls]:.2f}, exchange={exchange[cls]:.2f}" if cls!=h else "Damage given current class",fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
        a=int(z["internal_full_F_learned_choice"][i,j]);b=int(z["internal_full_F_exchange_first_choice"][i,j])
        da,db=NEXT[state,a+2],NEXT[state,b+2]
        axes[row,4].axis("off")
        axes[row,4].text(.02,.8,f"Learned: {PATCHES[a]}\n→ {CLASSES[z['internal_all_h'][i,da]]}\n\nExchanged: {PATCHES[b]}\n→ {CLASSES[z['internal_all_h'][i,db]]}",transform=axes[row,4].transAxes,va="top",fontsize=11)
    fig.savefig(out/"hypothesis_guided_reveal_heatmaps.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"hypothesis_guided_reveal_results")
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--data",type=Path,help="Override the raw CIFAR-10 batch directory when summarizing copied results.")
    main(p.parse_args())
