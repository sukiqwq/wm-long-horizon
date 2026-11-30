"""Paired frozen vs last-two-block DINO fine-tuning, with cached frozen prefix.

Uses the previous pilot's fixed split and common 500-step E0 predictor checkpoint.
The first ten DINO blocks stay frozen; their float32 outputs can be cached exactly.
No state labels enter encoder/dynamics training. Fresh probes are fit afterwards.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from rswm.pilot import Dynamics, prediction_loss, fit_readout, evaluate, save_json


class DinoTail(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.blocks = copy.deepcopy(base.blocks[-2:])
        self.norm = copy.deepcopy(base.norm)
        self.skip = 1 + base.num_register_tokens

    def forward(self, h):
        for block in self.blocks:
            h = block(h)
        return self.norm(h)[:, self.skip:]


@torch.no_grad()
def prepare(args, data, base):
    from datasets.pusht_dset import PushTDataset
    from datasets.img_transforms import default_transform
    from torchvision.transforms import Resize
    dset = PushTDataset(data_path=str(Path(args.data)/'train'), transform=default_transform(224))
    tail = DinoTail(base).cuda().eval()
    resize = Resize(196)
    max_error = 0.
    for split, records in data.items():
        for j, r in enumerate(records):
            obs, _, _, _ = dset.get_frames(r['id'], list(range(0,len(r['z'])*5,5)))
            hs=[]
            for images in obs['visual'].split(32):
                x = resize(images.cuda())
                h = base.prepare_tokens_with_masks(x)
                for block in base.blocks[:-2]:
                    h = block(h)
                # Check exact split-model equivalence against the original full encoder.
                if j == 0 and not hs:
                    expected=base.forward_features(x)['x_norm_patchtokens']
                    error=(tail(h)-expected).abs().max().item()
                    max_error=max(max_error,error)
                    torch.testing.assert_close(tail(h),expected,rtol=1e-5,atol=1e-5)
                hs.append(h.cpu())
            r['mid']=torch.cat(hs)  # float32, no lossy prefix cache
            if j%25==0:
                print(f'prefix_cache {split} {j+1}/{len(records)}',flush=True)
    save_json(Path(args.out)/'prefix_check.json',{'max_abs_error':max_error})
    return tail


@torch.no_grad()
def encode(data, tail):
    result={}
    for split, records in data.items():
        result[split]=[]
        for r in records:
            z=torch.cat([tail(h.cuda()).half().cpu() for h in r['mid'].split(32)])
            result[split].append({k:v for k,v in r.items() if k not in ('mid','z')} | {'z':z})
    return result


@torch.no_grad()
def representation_stats(data, tail):
    base=torch.cat([r['z'][::5] for r in data['val']]).float()
    h=torch.cat([r['mid'][::5] for r in data['val']])
    z=torch.cat([tail(x.cuda()).cpu() for x in h.split(64)])
    return {'relative_change':float((z-base).norm()/base.norm()),
            'frame_variance_ratio':float(z.var(dim=0).mean()/base.var(dim=0).mean()),
            'feature_norm_ratio':float(z.norm()/base.norm())}


def anchor_loss(z, reference):
    """Relative squared feature drift; the frozen reference is never optimized."""
    reference = reference.detach()
    return (z-reference).square().mean() / reference.square().mean().clamp_min(1e-8)


def train_arm(args, data, tail, warm, unfreeze, arm_out):
    torch.manual_seed(args.seed)
    model=Dynamics().cuda()
    model.load_state_dict(warm)
    tail.eval()
    if hasattr(tail, 'configure_trainable'):
        tail.configure_trainable(unfreeze)
    else:
        tail.requires_grad_(unfreeze)
    groups=[{'params':model.parameters(),'lr':5e-4}]
    if unfreeze:
        groups.append({'params':[p for p in tail.parameters() if p.requires_grad],'lr':args.encoder_lr})
    opt=torch.optim.AdamW(groups)
    records=data['train']
    windows=[(i,t) for i,r in enumerate(records) for t in range(len(r['z'])-3)]
    rng=np.random.default_rng(args.seed+1000)
    trace=[]
    started=time.monotonic()
    for step in range(args.steps):
        batch=[windows[i] for i in rng.integers(len(windows),size=8)]
        mid,p,a=[torch.stack([records[i][key][t:t+4] for i,t in batch]).cuda().float()
                 for key in ('mid','p','a')]
        with torch.set_grad_enabled(unfreeze):
            z=tail(mid.flatten(0,1)).reshape(8,4,196,384)
        seq=model.pack(z,p,a)
        pred_loss=prediction_loss(model(seq[:,:3]),seq)
        anchor=torch.zeros((),device=z.device)
        if unfreeze and args.anchor_weight > 0:
            with torch.no_grad():
                reference=tail.reference(mid.flatten(0,1)).reshape_as(z)
            anchor=anchor_loss(z,reference)
        loss=pred_loss + args.anchor_weight * anchor
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss; aborting pilot')
        opt.zero_grad(); loss.backward(); opt.step()
        trace.append({'step':step+1,'loss':loss.item(),'prediction_loss':pred_loss.item(),'anchor_loss':anchor.item(),'elapsed_seconds':time.monotonic()-started})
        if (step+1)%100==0 or step+1==args.steps:
            stat=representation_stats(data,tail)
            trace[-1].update(stat)
            print(f'arm={arm_out.name} {trace[-1]}',flush=True)
            save_json(arm_out/'training.json',trace)
    torch.save(model.state_dict(),arm_out/'dynamics.pt')
    torch.save(tail.state_dict(),arm_out/'dino_tail.pt')
    return model.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='outputs/state_adapter_pilot')
    parser.add_argument('--data',default='data/pusht_noise')
    parser.add_argument('--out',default='outputs/dino_finetune_pilot')
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--probe-steps',type=int,default=500)
    parser.add_argument('--encoder-lr',type=float,default=1e-5)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--variant',choices=['direct','lora'],default='direct')
    parser.add_argument('--rank',type=int,default=4)
    parser.add_argument('--blend',type=float,default=.1)
    parser.add_argument('--anchor-weight',type=float,default=0.)
    args=parser.parse_args()
    if args.anchor_weight < 0 or (args.anchor_weight > 0 and args.variant != 'lora'):
        parser.error('Nonnegative anchor weight is supported only for LoRA')
    torch.set_num_threads(4)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',vars(args))
    source=Path(args.source)
    data=torch.load(source/'cache.pt',weights_only=False)
    if args.smoke:
        data={k:v[:2] for k,v in data.items()}
    save_json(out/'split.json',{k:[r['id'] for r in v] for k,v in data.items()})
    warm=torch.load(source/'e0/dynamics.pt',map_location='cpu',weights_only=True)
    torch.manual_seed(args.seed)
    base=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    started=time.monotonic()
    initial=prepare(args,data,base)
    del base
    results={}
    for arm in ('frozen', 'lora' if args.variant == 'lora' else 'unfrozen'):
        arm_out=out/arm; arm_out.mkdir()
        tail=copy.deepcopy(initial)
        if arm == 'lora':
            from rswm.models.dino_lora import DualDinoLoRA
            torch.manual_seed(args.seed)
            tail=DualDinoLoRA(initial,args.rank,args.blend).cuda().eval()
            with torch.no_grad():
                sample=data['val'][0]['mid'][:2].cuda()
                torch.testing.assert_close(tail(sample),initial(sample),rtol=0,atol=0)
            save_json(arm_out/'parameters.json',{
                'trainable':sum(p.numel() for p in tail.parameters() if p.requires_grad),
                'initial_output_exactly_matches_frozen':True})
        model=train_arm(args,data,tail,warm,arm!='frozen',arm_out)
        tail.eval().requires_grad_(False)
        encoded=encode(data,tail)
        probe=fit_readout(encoded,nn.Identity().cuda(),args.probe_steps,args.seed+100)
        torch.save(probe.state_dict(),arm_out/'probe.pt')
        results[arm]=evaluate(encoded,nn.Identity().cuda(),probe,model)
        # Record validation rollout separately for model-development comparisons.
        validation=evaluate({'test':encoded['val']},nn.Identity().cuda(),probe,model)
        save_json(arm_out/'validation.json',validation)
        # evaluate(identity) reports zero adapter residual; replace with actual encoder change.
        results[arm].pop('relative_residual')
        results[arm]['representation_validation']=representation_stats(data,tail)
        results[arm]['elapsed_total_seconds']=time.monotonic()-started
        save_json(out/'results.json',results)
        print(json.dumps({arm:results[arm]}),flush=True)
        del tail,model,probe,encoded
        torch.cuda.empty_cache()
    (out/'DONE').write_text('Paired pilot complete; single seed, no causal representation-transfer claim.\n')

if __name__=='__main__':
    main()
