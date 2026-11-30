"""Small cross-environment replication: Wall H=1, stride=5, horizon=9.
Frozen DINO vs rank4/.1 LoRA vs identical LoRA + late two-step loss.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from rswm import compat
compat.setup_upstream()
from rswm.finetune_pilot import DinoTail,encode,representation_stats
from rswm.models.dino_lora import DualDinoLoRA
from rswm.eval.probe import StateProbe,STATE_SPEC
from rswm.pilot import save_json


class WallDynamics(nn.Module):
    def __init__(self,pdim):
        super().__init__()
        from models.vit import ViTPredictor
        from models.proprio import ProprioceptiveEmbedding
        self.a=ProprioceptiveEmbedding(in_chans=10,emb_dim=10)
        self.p=ProprioceptiveEmbedding(in_chans=pdim,emb_dim=10)
        self.f=ViTPredictor(num_patches=196,num_frames=1,dim=404,depth=6,heads=16,mlp_dim=2048,dropout=.1,emb_dropout=0,pool='mean')
    def pack(self,z,p,a):
        return torch.cat((z,self.p(p).unsqueeze(-2).expand(*z.shape[:-1],10),self.a(a).unsqueeze(-2).expand(*z.shape[:-1],10)),-1)
    def forward(self,z):return self.f(z.flatten(1,2)).reshape_as(z)


def wall_two_step_input(pred,seq):
    return torch.cat((pred[...,:-10],seq[:,1:2,...,-10:]),-1)


@torch.no_grad()
def cache(args,base):
    from datasets.wall_dset import WallDataset
    from datasets.img_transforms import default_transform
    from torchvision.transforms import Resize
    split=json.loads(Path('data/wall_pilot/split.json').read_text())
    if args.smoke:
        ids=split['train']
        split={'train':ids[:2],'val':ids[2:4],'test':ids[4:6]}
    ds=WallDataset(data_path='data/wall_pilot',normalize_action=False,transform=default_transform(224))
    train=torch.tensor(split['train'])
    am=ds.actions[train].mean((0,1));astd=ds.actions[train].std((0,1)).clamp_min(1e-6)
    pm=ds.proprios[train].mean((0,1));pstd=ds.proprios[train].std((0,1)).clamp_min(1e-6)
    ds.actions=(ds.actions-am)/astd;ds.proprios=(ds.proprios-pm)/pstd
    save_json(Path(args.out)/'protocol.json',{'split':split,'normalization':'train trajectories only',
        'action_mean':am.tolist(),'action_std':astd.tolist(),'proprio_mean':pm.tolist(),'proprio_std':pstd.tolist(),
        'seed':0,'history':1,'frameskip':5,'horizon':9,'units':'environment coordinates',
        'rank':4,'blend':.1,'lora_lr':1e-4,'predictor_lr':5e-4,'batch':4,
        'warm_steps':args.warm_steps,'additional_steps':args.steps,'two_step_weight':.1,'probe_steps':args.probe_steps,
        'method_parameters_fixed_before_test':True,'smoke':args.smoke})
    tail=DinoTail(base).cuda().eval();resize=Resize(196);data={}
    for splitname,ids in split.items():
        data[splitname]=[]
        for j,i in enumerate(ids):
            length=ds.get_seq_length(i)//5
            if length<10:raise ValueError('Wall trajectory too short for horizon9')
            frames=list(range(0,length*5,5));obs,_,s,_=ds.get_frames(i,frames)
            h=base.prepare_tokens_with_masks(resize(obs['visual'].cuda()))
            for b in base.blocks[:-2]:h=b(h)
            z=tail(h)
            if j==0:
                expected=base.forward_features(resize(obs['visual'].cuda()))['x_norm_patchtokens']
                torch.testing.assert_close(z,expected,rtol=0,atol=0)
            data[splitname].append({'id':i,'mid':h.cpu(),'z':z.half().cpu(),'s':s,
                'p':obs['proprio'],'a':ds.actions[i,:length*5].reshape(length,10).clone()})
            if j%25==0:print('CACHE',splitname,j+1,len(ids),flush=True)
    return data,tail


def train(data,tail,warm,method,steps,out,seed=0):
    torch.manual_seed(seed)
    model=WallDynamics(data['train'][0]['p'].shape[-1]).cuda()
    if warm is not None:model.load_state_dict(warm)
    enabled=method in ('lora','twostep')
    tail.eval()
    if enabled:tail.configure_trainable(True)
    else:tail.requires_grad_(False)
    groups=[{'params':model.parameters(),'lr':5e-4}]
    if enabled:groups.append({'params':[p for p in tail.parameters() if p.requires_grad],'lr':1e-4})
    opt=torch.optim.AdamW(groups)
    windows=[(i,t) for i,r in enumerate(data['train']) for t in range(len(r['z'])-2)]
    rng=np.random.default_rng(seed if warm is None else seed+1000)
    trace=[];start=time.monotonic()
    for step in range(steps):
        batch=[windows[i] for i in rng.integers(len(windows),size=4)]
        h,p,a=[torch.stack([data['train'][i][key][t:t+3] for i,t in batch]).cuda().float() for key in ('mid','p','a')]
        with torch.set_grad_enabled(enabled):z=tail(h.flatten(0,1)).reshape(4,3,196,384)
        seq=model.pack(z,p,a);pred=model(seq[:,:1])
        one=(pred[...,:-10]-seq[:,1:2,...,:-10].detach()).square().mean()
        two=torch.zeros_like(one)
        if method=='twostep' and step>=steps//2:
            pred2=model(wall_two_step_input(pred,seq))
            two=(pred2[...,:-10]-seq[:,2:3,...,:-10].detach()).square().mean()
        loss=one+.1*two
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (step+1)%100==0 or step+1==steps:
            row={'step':step+1,'one_step_loss':one.item(),'two_step_loss':two.item(),'seconds':time.monotonic()-start}
            trace.append(row);save_json(out/'training.json',trace);print(method,row,flush=True)
    torch.save(model.state_dict(),out/'dynamics.pt')
    return model.eval()


def probe_fit(data,steps):
    torch.manual_seed(100)
    probe=StateProbe(384,STATE_SPEC['wall'],hidden=64,patch_dim=64).cuda()
    z=torch.cat([r['z'] for r in data['train']]);s=torch.cat([r['s'] for r in data['train']]).cuda()
    vz=torch.cat([r['z'] for r in data['val']]);vs=torch.cat([r['s'] for r in data['val']]).cuda()
    probe.init_affine(s)
    opt=torch.optim.AdamW(probe.parameters(),lr=1e-3)
    best=float('inf');state=None
    for step in range(steps):
        ix=torch.randint(len(z),(64,))
        loss=(probe(z[ix].cuda().float())-probe.targets(s[ix.cuda()])).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if (step+1)%100==0 or step+1==steps:
            with torch.no_grad():
                pred=torch.cat([probe(x.cuda().float()) for x in vz.split(128)])
                val=(pred-probe.targets(vs)).square().mean().item()
            if val<best:best=val;state=copy.deepcopy(probe.state_dict())
    probe.load_state_dict(state)
    return probe.eval()


@torch.no_grad()
def evaluate(records,probe,model):
    curves={'position':[],'probe_floor':[],'repeat_last':[]}
    for r in records:
        z=r['z'][:10].cuda().float().unsqueeze(0)
        p=r['p'][:10].cuda().float().unsqueeze(0);a=r['a'][:10].cuda().float().unsqueeze(0)
        current=model.pack(z[:,:1],p[:,:1],a[:,:1]);predictions=[]
        for k in range(9):
            pred=model(current);predictions.append(pred[...,:384])
            current=torch.cat((pred[...,:-10],model.a(a[:,k+1:k+2]).unsqueeze(-2).expand(1,1,196,10)),-1)
        truth=r['s'][1:10,:2].cuda()
        curves['position'].append((probe.predict(torch.cat(predictions,1))[0]-truth).norm(dim=-1).cpu())
        curves['probe_floor'].append((probe.predict(z[:,1:])[0]-truth).norm(dim=-1).cpu())
        curves['repeat_last'].append((r['s'][0,:2].cuda()-truth).norm(dim=-1).cpu())
    curves={k:torch.stack(v) for k,v in curves.items()}
    summary={k:{str(h):{'mean':v[:,h-1].mean().item(),'std':v[:,h-1].std().item()} for h in (1,3,5,9)} for k,v in curves.items()}
    summary['mean_selected_horizons']=float(curves['position'][:,[0,2,4,8]].mean())
    return summary,curves


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='outputs/wall_lora_pilot')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--warm-steps',type=int,default=500)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--probe-steps',type=int,default=500)
    args=p.parse_args()
    if args.smoke:args.warm_steps=5;args.steps=10;args.probe_steps=5
    out=Path(args.out);out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4);torch.manual_seed(0);started=time.monotonic()
    base=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    data,initial=cache(args,base);del base
    warmdir=out/'warm';warmdir.mkdir()
    m=train(data,copy.deepcopy(initial),None,'warm',args.warm_steps,warmdir)
    warm={k:v.cpu() for k,v in m.state_dict().items()};del m
    results={}
    for method in ('frozen','lora','twostep'):
        dest=out/method;dest.mkdir()
        torch.manual_seed(0)
        tail=copy.deepcopy(initial) if method=='frozen' else DualDinoLoRA(initial,4,.1).cuda()
        model=train(data,tail,warm,method,args.steps,dest)
        tail.eval().requires_grad_(False)
        torch.save(tail.state_dict(),dest/'encoder_tail.pt')
        encoded=encode(data,tail)
        probe=probe_fit(encoded,args.probe_steps);torch.save(probe.state_dict(),dest/'probe.pt')
        result={}
        for split in ('val','test'):
            result[split],curves=evaluate(encoded[split],probe,model)
            torch.save(curves,dest/f'{split}_curves.pt')
        result['representation']=representation_stats(data,tail)
        results[method]=result;save_json(out/'results.json',results)
        (dest/'DONE').write_text('complete\n')
        print('RESULT',method,result,flush=True)
        del model,probe,tail,encoded;torch.cuda.empty_cache()
    save_json(out/'timing.json',{'seconds':time.monotonic()-started})
    (out/'DONE').write_text('All three fixed methods complete; single-seed Wall pilot.\n')

if __name__=='__main__':main()
