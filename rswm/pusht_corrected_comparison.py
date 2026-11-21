"""Locked frozen/continued/LoRA comparison with a deadline-aware planner."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from rswm.pusht_control import Dynamics,DinoTail,DualDinoLoRA,visual,normalized_proprio,metrics,plan,ACTION_MEAN,ACTION_STD,save_json
from rswm.pusht_independent import replay,history_actions,generate_tasks,verify_checkpoint,digest
from rswm.pusht_retention import execute_chunk,hold_trace,SOURCE
from rswm.eval.fast_attention import install


def remaining_horizon(cycle,total=10,maximum=5):
    if not 0<=cycle<total or maximum<1:raise ValueError('Invalid planning cycle or maximum horizon')
    return min(maximum,total-cycle)


def init(root):
    root.mkdir(parents=True,exist_ok=False)
    models=json.loads((SOURCE/'final_models.json').read_text())
    for spec in models.values():verify_checkpoint(spec)
    old=json.loads((SOURCE/'test.json').read_text());old['cohort']='reused'
    fresh=generate_tasks(4800000,8);fresh['cohort']='fresh'
    assert not {t['id'] for t in old['tasks']}&{t['id'] for t in fresh['tasks']}
    save_json(root/'reused.json',old);save_json(root/'fresh.json',fresh);save_json(root/'models.json',models)
    save_json(root/'protocol.json',{
        'date':'2026-11-19 America/New_York',
        'comparison':'Retained planning-selected baseline, matched frozen continuation and joint two-stage LoRA from each of2 training seeds; existing final600-update weights only',
        'training_updates':0,'models_sha256':digest(root/'models.json'),
        'task_sha256':{k:digest(root/f'{k}.json') for k in ['reused','fresh']},
        'cohorts':{'reused':'8 previously inspected tasks used to diagnose planner; historical regression comparison, not fresh evidence',
                   'fresh':'First8 eligible tasks from independent seed4800000+ using unchanged physical generator; not used for prior model/planner selection'},
        'selection':'All5 fixed checkpoints and both task cohorts locked before planning outcomes; no seed/checkpoint/threshold selection',
        'planner':{'cycles':10,'samples':64,'iterations':5,'max_horizon':5,'horizons':[5,5,5,5,5,5,4,3,2,1],
                   'executed_raw_steps_per_cycle':5,'goal_velocity':'original actual velocity','image_stop':False,'return_best':False},
        'goal_features':'Each model encodes both inputs and goals with its own encoder, as in prior natural joint-adaptation comparison',
        'primary':'Final cycle10 success: joint agent/block xy norm<20px AND wrapped angle<pi/9',
        'retention':'All arms then execute50 real raw-zero steps, with physics continuing; report endpoint success and uninterrupted retention',
        'secondary':['ever success','mean final block coverage','joint position error','block angle error'],
        'checks':['all five original-checkpoint trajectories match old fixed-horizon results through first6 cycles on reused tasks',
                  'retained baseline full deadline-aware trajectories match prior deadline probe on all8 reused tasks',
                  'checkpoint and code hashes unchanged; matched initial/goal states, search seeds and execution budgets'],
        'budget':'80 controller-task trials, no training, max2 GPUs, neverGPU2',
        'limitations':['8 unique fresh tasks, two training seeds share the same tasks; do not pool as16 independent tests',
                       'Procedural reachable image goals, not official canonical fixed-green-goal benchmark',
                       'Possible ceiling on short tasks; record continuous errors without changing difficulty after outcomes'],
        'code_sha256':{p:digest(p) for p in ['rswm/pusht_corrected_comparison.py','rswm/pusht_control.py','rswm/pusht_independent.py','rswm/pusht_retention.py','rswm/models/dino_lora.py']}
    })
    print('LOCKED',len(old['tasks']),len(fresh['tasks']),'fresh_attempts',fresh['attempts'],flush=True)


@torch.inference_mode()
def evaluate(args):
    root=Path(args.root);protocol=json.loads((root/'protocol.json').read_text());models=json.loads((root/'models.json').read_text())
    assert digest(root/'models.json')==protocol['models_sha256']
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    selected=[]
    for cohort in ['reused','fresh']:
        assert digest(root/f'{cohort}.json')==protocol['task_sha256'][cohort]
        selected.extend([(cohort,t) for t in json.loads((root/f'{cohort}.json').read_text())['tasks'][args.shard::args.shards]])
    save_json(out/'protocol.json',vars(args)|{'locked_protocol_sha256':digest(root/'protocol.json'),'tasks':[[c,t['id']] for c,t in selected]})
    originals={}
    for d in ['test_control','test_control_shard1']:
        for r in json.loads((SOURCE/d/'results.json').read_text()):originals[r['id'],r['arm']]=r
    previous_deadline={}
    for d in ['deadline0','deadline1']:
        for r in json.loads((Path('outputs/pusht_retention_diagnostic')/d/'results.json').read_text()):previous_deadline[r['id']]=r
    base=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    initial=DinoTail(base).cuda().eval().requires_grad_(False)
    rows=[];started=time.monotonic()
    for cohort,task in selected:
        genv,_,goalobs=replay(task);np.testing.assert_array_equal(genv._get_obs(),task['goal_state']);genv.close();goalstate=np.array(task['goal_state'])
        for name,spec in models.items():
            tick=time.monotonic();verify_checkpoint(spec)
            tail=DinoTail(base).cuda() if spec['kind']=='frozen' else DualDinoLoRA(initial,4,.1).cuda()
            tail.load_state_dict(torch.load(Path(spec['path'])/'tail.pt',weights_only=True));tail.eval().requires_grad_(False)
            model=Dynamics().cuda();model.load_state_dict(torch.load(Path(spec['path'])/'dynamics.pt',weights_only=True));model.eval().requires_grad_(False);install(model)
            env,obses,obs=replay(task,10)
            hist=model.pack(torch.stack([visual(base,tail,o) for o in obses])[None],torch.stack([normalized_proprio(o) for o in obses])[None],history_actions(task).cuda()[None])[0]
            goal=model.pack(visual(base,tail,goalobs)[None,None],normalized_proprio(goalobs)[None,None],torch.zeros(1,1,10,device='cuda'))[0,0]
            trace=[metrics(env,goalstate)];states=[env._get_obs().tolist()];actions=[];frames=[obs['visual']];horizons=[]
            rng=torch.Generator(device='cuda').manual_seed(task['seed']);mu=torch.zeros(5,10,device='cuda')
            for cycle in range(10):
                h=remaining_horizon(cycle);horizons.append(h)
                control=SimpleNamespace(samples=64,iterations=5,horizon=h,return_best=False)
                mu=plan(model,hist,goal,control,rng,mu[:h]);action=mu[0].clone()
                hist[-1,:,394:]=model.a(action[None,None])[0,0]
                raw=(action.cpu().reshape(5,2)*ACTION_STD+ACTION_MEAN).numpy();obs=execute_chunk(env,raw)
                new=model.pack(visual(base,tail,obs)[None,None],normalized_proprio(obs)[None,None],torch.zeros(1,1,10,device='cuda'))[0]
                hist=torch.cat((hist[1:],new),0);mu=torch.cat((mu[1:],torch.zeros_like(mu[:1])),0)
                trace.append(metrics(env,goalstate));states.append(env._get_obs().tolist());actions.append(raw.tolist());frames.append(obs['visual'])
            if cohort=='reused':
                old=originals[task['id'],name]
                np.testing.assert_array_equal(states[:7],old['states'][:7]);np.testing.assert_array_equal(actions[:6],old['actions'][:6])
                if name=='baseline':
                    old=previous_deadline[task['id']]
                    np.testing.assert_array_equal(states,old['states']);np.testing.assert_array_equal(actions,old['actions'])
            extension,extension_states=hold_trace(env,goalstate,10);env.close()
            row={'cohort':cohort,'id':task['id'],'arm':name,'trace':trace,'states':states,'actions':actions,'goal_state':goalstate.tolist(),
                'horizons':horizons,'ever_success':any(t['success'] for t in trace[1:]),'final':trace[-1],
                'extension_trace':extension,'extension_states':extension_states,'retained_throughout':all(t['success'] for t in extension),
                'seconds':time.monotonic()-tick}
            rows.append(row);save_json(out/'results.json',rows)
            np.savez_compressed(out/f'{task["id"]}_{name}_frames.npz',frames=np.stack(frames),goal=goalobs['visual'])
            print('EPISODE_DONE',cohort,task['id'],name,'final',row['final']['success'],'held',extension[-1]['success'],'coverage',round(trace[-1]['coverage'],4),'seconds',round(row['seconds'],1),flush=True)
            del model,tail,hist,goal;torch.cuda.empty_cache()
    save_json(out/'timing.json',{'seconds':time.monotonic()-started});(out/'DONE').write_text('All specified models and both task cohorts completed.\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/pusht_corrected_comparison');p.add_argument('--init',action='store_true')
    p.add_argument('--out');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2);a=p.parse_args()
    if a.init:init(Path(a.root))
    else:
        if a.out is None:p.error('--out is required for evaluation')
        evaluate(a)
if __name__=='__main__':main()
