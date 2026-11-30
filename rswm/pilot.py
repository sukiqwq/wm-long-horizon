"""Bounded cached-feature Push-T pilot. Run with an external timeout (see launcher).

Two arms: frozen DINO vs state-supervised output adapter, frozen before dynamics.
Same upstream six-layer predictor, action/proprio encoders, seed and update count.
This pilot omits decoder, planning and the prediction-adaptation control C.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from rswm import compat
compat.setup_upstream()
from rswm.models.state_adapter import StateAdapter
from rswm.eval.probe import StateProbe, STATE_SPEC


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def split_ids(lengths, states, counts, seed):
    # Quantile strata on length and block displacement; shuffle then interleave strata.
    eligible = [i for i, n in enumerate(lengths) if n >= 115]
    if len(eligible) < sum(counts):
        raise ValueError('Not enough trajectories for disjoint h20 splits')
    rng = np.random.default_rng(seed)
    motion = np.array([float((states[i, int(lengths[i])-1, 2:4] - states[i, 0, 2:4]).norm()) for i in eligible])
    lens = np.array([lengths[i] for i in eligible])
    bins = np.digitize(lens, np.quantile(lens, [.33, .67])) * 3 + np.digitize(motion, np.quantile(motion, [.33, .67]))
    groups = [rng.permutation(np.array(eligible)[bins == b]).tolist() for b in range(9)]
    order = []
    while any(groups):
        for group in groups:
            if group:
                order.append(int(group.pop()))
    # Allocate successive strata-balanced blocks to each split, then randomize within.
    out, offset = {}, 0
    for name, count in zip(('train', 'val', 'test'), counts):
        out[name] = order[offset:offset+count]
        offset += count
    return out


@torch.no_grad()
def cache(args):
    from datasets.pusht_dset import PushTDataset
    from datasets.img_transforms import default_transform
    from models.dino import DinoV2Encoder
    from torchvision.transforms import Resize
    out = Path(args.out)
    cache_file = out / 'cache.pt'
    if cache_file.exists():
        return torch.load(cache_file, weights_only=False)
    dset = PushTDataset(data_path=str(Path(args.data) / 'train'), transform=default_transform(224))
    ids = split_ids(dset.seq_lengths, dset.states, (args.n_train, args.n_val, args.n_test), args.seed)
    save_json(out / 'split.json', {'ids': ids, 'seed': args.seed, 'min_raw_length': 115,
                                   'strata': 'length and endpoint block displacement; contact labels unavailable'})
    enc = DinoV2Encoder('dinov2_vits14', 'x_norm_patchtokens').cuda().eval()
    resize = Resize(196)  # VWorldModel: 224 // decoder_scale(16) * patch_size(14)
    result = {}
    for split, indices in ids.items():
        result[split] = []
        for j, idx in enumerate(indices):
            length = min(int(dset.seq_lengths[idx]) // 5, 50)
            frames = list(range(0, length * 5, 5))
            obs, _, state, _ = dset.get_frames(idx, frames)
            z = torch.cat([enc(resize(x.cuda())) for x in obs['visual'].split(32)]).half().cpu()
            actions = dset.actions[idx, :length*5].reshape(length, -1).clone()
            result[split].append({'id': idx, 'z': z, 'p': obs['proprio'], 'a': actions, 's': state})
            if j % 20 == 0:
                print(f'cache {split} {j+1}/{len(indices)}', flush=True)
    torch.save(result, cache_file)
    del enc
    torch.cuda.empty_cache()
    return result


def fit_readout(data, adapter, steps, seed, adapt=False):
    torch.manual_seed(seed)
    head = StateProbe(384, STATE_SPEC['pusht'], hidden=64, patch_dim=64).cuda()
    z = torch.cat([r['z'] for r in data['train']])
    s = torch.cat([r['s'] for r in data['train']]).cuda()
    head.init_affine(s)
    parameters = list(head.parameters()) + (list(adapter.parameters()) if adapt else [])
    opt = torch.optim.AdamW(parameters, lr=1e-3)
    vz = torch.cat([r['z'][::3] for r in data['val']])
    vs = torch.cat([r['s'][::3] for r in data['val']]).cuda()
    best, best_state = float('inf'), None
    for step in range(steps):
        idx = torch.randint(len(z), (64,))
        x = z[idx].cuda().float()
        y = adapter(x)
        loss = (head(y) - head.targets(s[idx.cuda()])).square().mean()
        if adapt:
            loss = loss + adapter.penalty(x)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1) % 100 == 0 or step+1 == steps:
            with torch.no_grad():
                pred = torch.cat([head(adapter(x.cuda().float())) for x in vz.split(128)])
                val = (pred-head.targets(vs)).square().mean().item()
            if val < best:
                best = val
                best_state = (copy.deepcopy(head.state_dict()), copy.deepcopy(adapter.state_dict()))
            print(f'{"adapt" if adapt else "probe"} step={step+1} val={val:.5f}', flush=True)
    head.load_state_dict(best_state[0]); adapter.load_state_dict(best_state[1])
    return head.eval()


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        from models.vit import ViTPredictor
        from models.proprio import ProprioceptiveEmbedding
        self.a = ProprioceptiveEmbedding(in_chans=10, emb_dim=10)
        self.p = ProprioceptiveEmbedding(in_chans=4, emb_dim=10)
        self.f = ViTPredictor(num_patches=196, num_frames=3, dim=404, depth=6,
                              heads=16, mlp_dim=2048, dropout=.1, emb_dropout=0, pool='mean')

    def pack(self, z, p, a):
        return torch.cat((z, self.p(p).unsqueeze(-2).expand(*z.shape[:-1],10),
                          self.a(a).unsqueeze(-2).expand(*z.shape[:-1],10)), -1)

    def forward(self, seq):
        return self.f(seq.flatten(1,2)).reshape_as(seq)


def prediction_loss(pred, seq):
    """Teacher-forced next-frame supervision; exclude action embedding channels."""
    target = seq[:, 1:, ..., :-10].detach()
    if pred[..., :-10].shape != target.shape:
        raise ValueError("Predictor/target temporal or patch alignment mismatch")
    return (pred[..., :-10] - target).square().mean()


def fit_dynamics(data, adapter, steps, seed, out):
    torch.manual_seed(seed)
    model = Dynamics().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    with torch.no_grad():
        records = [{**r, 'z': adapter(r['z'].cuda().float()).half().cpu()} for r in data['train']]
    windows = [(i, t) for i,r in enumerate(records) for t in range(len(r['z'])-3)]
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    for step in range(steps):
        batch = [windows[i] for i in rng.integers(len(windows), size=8)]
        z,p,a = [torch.stack([records[i][key][t:t+4] for i,t in batch]).cuda().float() for key in ('z','p','a')]
        seq = model.pack(z,p,a)
        pred = model(seq[:,:3])
        loss = prediction_loss(pred, seq)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite dynamics loss')
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1) % 100 == 0:
            print(f'dynamics step={step+1}/{steps} loss={loss.item():.5f} elapsed={time.monotonic()-started:.0f}s', flush=True)
    torch.save(model.state_dict(), out / 'dynamics.pt')
    return model.eval()


@torch.no_grad()
def evaluate(data, adapter, head, model):
    errors, floors, repeats = [], [], []
    residual = []
    for r in data['test']:
        z = r['z'][:23].cuda().float().unsqueeze(0)
        zz = adapter(z)
        residual.append(float((zz-z).square().mean().sqrt()/z.square().mean().sqrt()))
        p,a = [r[k][:23].cuda().float().unsqueeze(0) for k in ('p','a')]
        seq = model.pack(zz[:,:3],p[:,:3],a[:,:3])
        preds=[]
        for k in range(20):
            nxt = model(seq[:,-3:])[:,-1:]
            preds.append(nxt[...,:384])
            nxt = torch.cat((nxt[...,:-10],model.a(a[:,3+k:4+k]).unsqueeze(-2).expand(1,1,196,10)), -1)
            seq = torch.cat((seq,nxt),1)
        truth = r['s'][3:23,:5].cuda()
        last = r['s'][2,:5].cuda().expand_as(truth)
        def err(pred):
            block = (pred[:,2:4]-truth[:,2:4]).norm(dim=-1)
            agent = (pred[:,:2]-truth[:,:2]).norm(dim=-1)
            angle = torch.atan2(torch.sin(pred[:,4]-truth[:,4]),torch.cos(pred[:,4]-truth[:,4])).abs()
            return torch.stack((block,agent,angle),-1).cpu()
        errors.append(err(head.predict(torch.cat(preds,1))[0]))
        floors.append(err(head.predict(zz[:,3:23])[0]))
        repeats.append(err(last))
    output = {'n_test':len(errors), 'relative_residual':float(np.mean(residual))}
    for name, curves in [('rollout',errors),('real_frame_probe',floors),('repeat_last_state',repeats)]:
        x=torch.stack(curves)
        output[name]={str(h):{key:{'mean':x[:,h-1,j].mean().item(), 'std':x[:,h-1,j].std().item()}
                    for j,key in enumerate(('block_pos_px','agent_pos_px','angle_rad'))} for h in (1,5,10,20)}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/pusht_noise')
    parser.add_argument('--out',default='outputs/state_adapter_pilot')
    parser.add_argument('--n-train',type=int,default=200)
    parser.add_argument('--n-val',type=int,default=50)
    parser.add_argument('--n-test',type=int,default=100)
    parser.add_argument('--adapt-steps',type=int,default=500)
    parser.add_argument('--probe-steps',type=int,default=500)
    parser.add_argument('--wm-steps',type=int,default=500)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(4)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists():
        raise RuntimeError('Output already used; choose a fresh --out to avoid overwriting results')
    save_json(out/'config.json',vars(args))
    started=time.monotonic()
    data=cache(args)
    results={}
    for arm in ('e0','state_adapter'):
        arm_out=out/arm; arm_out.mkdir()
        torch.manual_seed(args.seed)
        adapter=StateAdapter().cuda() if arm=='state_adapter' else nn.Identity().cuda()
        if arm=='state_adapter':
            fit_readout(data,adapter,args.adapt_steps,args.seed,adapt=True)
        adapter.eval().requires_grad_(False)
        torch.save(adapter.state_dict(),arm_out/'adapter.pt')
        # Fresh probe, independent of adaptation head, identical initialization between arms.
        probe=fit_readout(data,adapter,args.probe_steps,args.seed+100)
        torch.save(probe.state_dict(),arm_out/'probe.pt')
        model=fit_dynamics(data,adapter,args.wm_steps,args.seed,arm_out)
        results[arm]=evaluate(data,adapter,probe,model)
        results[arm]['elapsed_total_seconds']=time.monotonic()-started
        save_json(out/'results.json',results)
        print(json.dumps({arm:results[arm]},indent=2),flush=True)
        del adapter,probe,model
        torch.cuda.empty_cache()
    (out/'DONE').write_text('Both arms completed; single-seed screening only.\n')

if __name__=='__main__':
    main()
