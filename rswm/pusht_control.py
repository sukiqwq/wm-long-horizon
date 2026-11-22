"""Bounded image-goal Push-T MPC evaluation of existing pilot checkpoints.

Goals are reached by replaying held-out validation actions in the same simulator.
No block state or probe is supplied to the planner. This is a closed-loop pilot,
not a full-data retraining or reproduction of the upstream planning budget.
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from rswm.pilot import Dynamics, save_json
from rswm.finetune_pilot import DinoTail
from rswm.models.dino_lora import DualDinoLoRA
from datasets.pusht_dset import PushTDataset, ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from datasets.img_transforms import default_transform
from env.pusht.pusht_wrapper import PushTWrapper
from env.pusht.pusht_env import pymunk_to_shapely
from torchvision.transforms import Resize


def metrics(env, goal):
    state = env._get_obs()
    angle = float(abs(np.arctan2(np.sin(state[4]-goal[4]), np.cos(state[4]-goal[4]))))
    body = env._get_goal_pose_body(goal[2:5])
    geom = pymunk_to_shapely(body, env.block.shapes)
    coverage = float(geom.intersection(pymunk_to_shapely(env.block, env.block.shapes)).area / geom.area)
    return {'success': bool(np.linalg.norm(state[:4]-goal[:4]) < 20 and angle < np.pi/9),
            'coverage': coverage, 'coverage_success': coverage >= .95,
            'block_px': float(np.linalg.norm(state[2:4]-goal[2:4])),
            'agent_px': float(np.linalg.norm(state[:2]-goal[:2])), 'angle_rad': angle}


def normalized_proprio(obs):
    return (torch.as_tensor(obs['proprio'], dtype=torch.float32).cuda()-PROPRIO_MEAN.cuda())/PROPRIO_STD.cuda()


@torch.inference_mode()
def visual(base, tail, obs):
    x = torch.from_numpy(np.asarray(obs['visual']).copy()).permute(2,0,1).float().cuda()[None]/255
    h = base.prepare_tokens_with_masks(Resize(196)(default_transform(224)(x)))
    for block in base.blocks[:-2]:
        h = block(h)
    return tail(h)[0]


@torch.inference_mode()
def costs(model, history, actions, goal):
    # History contains observed visual/proprio features and executed actions.
    n, horizon, _ = actions.shape
    seq = history[None].expand(n,-1,-1,-1).clone()
    for t in range(horizon):
        seq[:,-1,:,394:] = model.a(actions[:,t:t+1])[:,0,None,:]
        pred = model(seq)[:,-1:]
        seq = torch.cat((seq[:,1:], pred), 1)
    return ((pred[:,0,:,:384]-goal[:,:384])**2).mean((1,2)) + ((pred[:,0,:,384:394]-goal[:,384:394])**2).mean((1,2))


@torch.inference_mode()
def plan(model, history, goal, args, rng, mu):
    sigma = torch.ones_like(mu)
    best_cost = float("inf")
    best_action = None
    for _ in range(args.iterations):
        candidates = mu + sigma*torch.randn(args.samples,args.horizon,10,device=mu.device,generator=rng)
        candidates[0] = mu
        # RSWM_PLAN_FP32=1 disables the fp16 autocast (visual_bench_e2 re-runs); default unchanged.
        with torch.autocast(mu.device.type,dtype=torch.float16,enabled=mu.is_cuda and os.environ.get('RSWM_PLAN_FP32')!='1'):
            values = torch.cat([costs(model,history,chunk,goal) for chunk in candidates.split(16)])
        if not torch.isfinite(values).all():
            raise RuntimeError('Nonfinite planning cost')
        k = int(values.argmin())
        if float(values[k]) < best_cost:
            best_cost = float(values[k])
            best_action = candidates[k].clone()
        elite = candidates[values.argsort()[:max(2,args.samples//5)]]
        mu, sigma = elite.mean(0), elite.std(0).clamp_min(.05)
    return best_action if getattr(args,'return_best',False) else mu


def start(ds, idx, seed, offset=0):
    env = PushTWrapper()
    env.update_env({'shape':ds.shapes[idx]})
    obs, state = env.prepare(seed,ds.states[idx,offset].numpy())
    obses = [obs]
    # Two genuine past action chunks create the model's three-frame history.
    for t in range(10):
        obs,_,_,info = env.step((ds.actions[idx,t+offset]*ACTION_STD+ACTION_MEAN).numpy())
        if (t+1)%5 == 0: obses.append(obs)
    return env, obses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--episodes',type=int,default=8)
    p.add_argument('--cycles',type=int,default=8)
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--iterations',type=int,default=3)
    p.add_argument('--horizon',type=int,default=5)
    p.add_argument('--arms',nargs='+',default=['frozen','standard'])
    p.add_argument('--frozen-encoder-arms',nargs='+',default=['frozen','official'],help='Arms whose tail checkpoint is an ordinary frozen DinoTail')
    p.add_argument('--frozen-goal',action='store_true',help='Use frozen-reference target features for input-only encoder adaptation')
    p.add_argument('--frame-offset',type=int,default=0)
    p.add_argument('--episode-ids',nargs='+',type=int,default=None)
    p.add_argument('--checkpoint-root',default='outputs/training_variants_b4')
    p.add_argument('--return-best',action='store_true',help='Return best evaluated CEM candidate instead of elite mean')
    p.add_argument('--frozen-checkpoint',default=None,help='Override frozen dynamics.pt/tail.pt directory')
    args = p.parse_args()
    out = Path(args.out);out.mkdir(parents=True,exist_ok=False)
    if args.frame_offset<0:raise ValueError('frame-offset must be nonnegative')
    torch.set_num_threads(4)
    ds = PushTDataset(data_path='data/pusht_noise/val')
    ids = np.random.default_rng(20261120).permutation([i for i,n in enumerate(ds.seq_lengths) if n>=36+args.frame_offset and i!=3])[:args.episodes].tolist()
    if args.episode_ids is not None:
        ids=args.episode_ids
        if len(set(ids))!=len(ids) or any(i<0 or i>=len(ds.seq_lengths) or ds.seq_lengths[i]<36+args.frame_offset for i in ids):
            raise ValueError('Invalid/duplicate episode ids or insufficient sequence length')
    save_json(out/'protocol.json',vars(args)|{'ids':ids,'split':'official val (pilot training used train only); smoke episode 3 excluded',
        'goal':f'same simulator replay: initial raw frame {args.frame_offset+10}, goal raw frame {args.frame_offset+35}',
        'success':'joint agent/block xy distance <20px and wrapped angle <pi/9',
        'secondary':'block overlap >=95%; dataset image-goal task, not canonical fixed-goal benchmark',
        'checkpoints':{'default':args.checkpoint_root+'/*/step1000','frozen_override':args.frozen_checkpoint,'selection':'no control-based checkpoint selection'},
        'inference':'SDPA with fp16 predictor autocast; DINO fp32; candidate microbatch16; precision check in pusht_control_smoke/inference_check.json',
        'initial_history':'10 held-out actions executed identically for every arm',
        'budget':'5 raw actions executed then replan; horizon5 macro actions',
        'limitations':['small training checkpoints','reduced CEM search budget','one training seed']})
    base = torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    initial = DinoTail(base).cuda().eval()
    results=[];started=time.monotonic()
    for idx in ids:
        seed = 9000+idx
        goalenv,_ = start(ds,idx,seed,args.frame_offset)
        for t in range(10+args.frame_offset,35+args.frame_offset):
            goalobs,_,_,info = goalenv.step((ds.actions[idx,t]*ACTION_STD+ACTION_MEAN).numpy())
        goalstate = info['state'].copy()
        replay = metrics(goalenv,goalstate)
        assert replay['success'] and replay['coverage']>.999
        goalenv.close()
        holdenv,_=start(ds,idx,seed,args.frame_offset)
        holdtrace=[metrics(holdenv,goalstate)]
        for _ in range(args.cycles):
            for _ in range(5):holdenv.step(np.zeros(2))
            holdtrace.append(metrics(holdenv,goalstate))
        holdenv.close()
        holdpath=out/'hold_baseline.json'
        holdrows=json.loads(holdpath.read_text()) if holdpath.exists() else []
        holdrows.append({'id':idx,'trace':holdtrace,'final':holdtrace[-1]})
        save_json(holdpath,holdrows)
        for arm in args.arms:
            tick=time.monotonic()
            tail = DinoTail(base).cuda() if arm in args.frozen_encoder_arms else DualDinoLoRA(initial,4,.1).cuda()
            ckpt=Path(args.frozen_checkpoint) if arm=='frozen' and args.frozen_checkpoint else Path(args.checkpoint_root)/arm/'step1000'
            tail.load_state_dict(torch.load(ckpt/'tail.pt',weights_only=True));tail.eval().requires_grad_(False)
            model=Dynamics().cuda()
            model.load_state_dict(torch.load(ckpt/'dynamics.pt',weights_only=True));model.eval().requires_grad_(False)
            from rswm.eval.fast_attention import install
            install(model)
            env,obses=start(ds,idx,seed,args.frame_offset)
            hist=model.pack(torch.stack([visual(base,tail,o) for o in obses])[None],
                torch.stack([normalized_proprio(o) for o in obses])[None],
                torch.cat((ds.actions[idx,args.frame_offset:args.frame_offset+10].reshape(2,10),torch.zeros(1,10))).cuda()[None])[0]
            goal_tail=initial if args.frozen_goal else tail
            goal=model.pack(visual(base,goal_tail,goalobs)[None,None],normalized_proprio(goalobs)[None,None],torch.zeros(1,1,10,device='cuda'))[0,0]
            trace=[metrics(env,goalstate)];states=[env._get_obs().tolist()];executed=[]
            frames=[obses[-1]['visual']]
            rng=torch.Generator(device='cuda').manual_seed(seed)
            mu=torch.zeros(args.horizon,10,device='cuda')
            for cycle in range(args.cycles):
                mu=plan(model,hist,goal,args,rng,mu)
                action=mu[0].clone()
                hist[-1,:,394:]=model.a(action[None,None])[0,0]
                raw=(action.cpu().reshape(5,2)*ACTION_STD+ACTION_MEAN).numpy()
                for a in raw:
                    obs,_,_,info=env.step(a)
                new=model.pack(visual(base,tail,obs)[None,None],normalized_proprio(obs)[None,None],torch.zeros(1,1,10,device='cuda'))[0]
                hist=torch.cat((hist[1:],new),0)
                mu=torch.cat((mu[1:],torch.zeros_like(mu[:1])),0)
                trace.append(metrics(env,goalstate));states.append(info['state'].tolist());executed.append(raw.tolist());frames.append(obs['visual'])
                print('PROGRESS',idx,arm,cycle+1,trace[-1],flush=True)
            row={'id':idx,'arm':arm,'initial':trace[0],'final':trace[-1],
                'ever_success':any(r['success'] for r in trace[1:]),'max_coverage':max(r['coverage'] for r in trace[1:]),
                'trace':trace,'states':states,'actions':executed,'goal_state':goalstate.tolist(),
                'replay_check':replay,'seconds':time.monotonic()-tick}
            results.append(row);save_json(out/'results.json',results)
            np.savez_compressed(out/f'{idx}_{arm}_frames.npz',frames=np.stack(frames),goal=goalobs['visual'])
            print('EPISODE_DONE',idx,arm,row['seconds'],flush=True)
            env.close();del tail,model,hist,goal;torch.cuda.empty_cache()
    summary={arm:{'n':sum(r['arm']==arm for r in results),
        'final_success_rate':float(np.mean([r['final']['success'] for r in results if r['arm']==arm])),
        'ever_success_rate':float(np.mean([r['ever_success'] for r in results if r['arm']==arm])),
        'initial_success_rate':float(np.mean([r['initial']['success'] for r in results if r['arm']==arm])),
        **{k:float(np.mean([r['final'][k] for r in results if r['arm']==arm])) for k in ['coverage','coverage_success','block_px','agent_px','angle_rad']}}
        for arm in args.arms}
    save_json(out/'summary.json',summary|{'seconds':time.monotonic()-started})
    (out/'DONE').write_text('Completed all paired closed-loop episodes.\n')
    print('ALL_COMPLETE',summary,flush=True)

if __name__=='__main__':
    with torch.inference_mode():main()
