"""Five-checkpoint comparison on prespecified physically harder image goals."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from rswm.pusht_control import Dynamics,DinoTail,DualDinoLoRA,visual,normalized_proprio,metrics,plan,ACTION_MEAN,ACTION_STD,save_json
from rswm.pusht_independent import replay,history_actions,digest,verify_checkpoint
from rswm.pusht_retention import SOURCE,execute_chunk,hold_trace
from rswm.pusht_corrected_comparison import remaining_horizon
from rswm.pusht_hard_tasks import generate,STRATA,qualifies
from rswm.eval.fast_attention import install


def check_reference(task):
    env,_,_=replay(task,10);goal=np.array(task['goal_state']);trace=[metrics(env,goal)]
    np.testing.assert_array_equal(env._get_obs(),task['history_state'])
    # Reference generator used float64 actions, unlike sampled planner actions.
    for cycle,chunk in enumerate(np.asarray(task['raw_actions'][10:]).reshape(10,5,2)):
        for action in chunk:env.step(action)
        np.testing.assert_array_equal(env._get_obs(),task['reference_states'][15+cycle*5])
        trace.append(metrics(env,goal))
    np.testing.assert_array_equal(env._get_obs(),task['goal_state'])
    assert trace[-1]['success'] and trace[-1]['coverage']>.999999
    extension,states=hold_trace(env,goal,10);env.close()
    return {'id':task['id'],'cohort':task['cohort'],'trace':trace,'extension_trace':extension,'extension_states':states,
            'final':trace[-1],'held':extension[-1]['success']}


def init(root):
    root.mkdir(parents=True,exist_ok=False)
    models=json.loads((SOURCE/'final_models.json').read_text())
    for spec in models.values():verify_checkpoint(spec)
    taskset=generate(5800000,4,progress=True)
    save_json(root/'tasks.json',taskset);save_json(root/'models.json',models)
    assert len({t['id'] for t in taskset['tasks']})==12
    references=[check_reference(t) for t in taskset['tasks']]
    save_json(root/'reference_checks.json',references)
    save_json(root/'protocol.json',{
        'date':'2026-11-19 America/New_York','training_updates':0,
        'comparison':'Same retained frozen baseline plus paired frozen-continuation and two-stage LoRA seeds0/1, existing600-step checkpoints',
        'models_sha256':digest(root/'models.json'),'tasks_sha256':digest(root/'tasks.json'),
        'reference_sha256':digest(root/'reference_checks.json'),
        'strata':STRATA,'tasks_per_stratum':4,'source':'First4 physically eligible candidates in each stratum, independent seeds5800000+, before any model scoring',
        'generator':'Random continuous pose, off-centre approach,10 mild history actions and50 smoothly bending pushing actions; real simulator rollout defines goal',
        'safety_filter':'Reference agent centres and all block vertices remain25..487; initial unsolved and block overlap<.8; no model results used',
        'difficulty':'Longer translation and/or larger rotation;50 future reference actions versus prior25, with unchanged50-action execution allowance',
        'reachability':'Saved reference action sequences reach exact goals within the same50-raw-action budget; hidden state used only for construction/filtering/scoring, never planner input',
        'planner':{'cycles':10,'samples':64,'iterations':5,'horizons':[5,5,5,5,5,5,4,3,2,1],'return_best':False,
                   'raw_actions_per_cycle':5,'goal_velocity':'actual reference endpoint velocity','image_stop':False},
        'primary':'Mean final block overlap on all12 tasks; each difficulty stratum has equal weight4/12',
        'guardrails':['Final joint agent/block xy error<20px and block angle<pi/9 success','Success after50 additional real raw-zero steps'],
        'positive_screen':'Both LoRA seeds improve mean overlap over both retained baseline and same-seed continuation, without lower final or held success counts; otherwise mixed/nonpositive, no automatic expansion',
        'secondary':['per-stratum outcomes','joint position error','block angle error','ever success','all hold checkpoints remain successful'],
        'selection':'No checkpoint, task, threshold or seed selection after controller outcomes; report both seeds and all strata including failures',
        'budget':'12 new tasks x5 checkpoints=60 control trials, max2 GPUs, no training, neverGPU2',
        'limits':['4 tasks per stratum,12 total; two training seeds share tasks, not24 independent trials',
                  'Procedural physical-difficulty strata; wall-free reference establishes reachability, not optimal path length or required contact sequence',
                  'No canonical benchmark or success-ceiling/floor guarantee; do not tune difficulty from these controller outcomes'],
        'code_sha256':{p:digest(p) for p in ['rswm/pusht_hard_tasks.py','rswm/pusht_hard_comparison.py','rswm/pusht_corrected_comparison.py',
                'rswm/pusht_control.py','rswm/pusht_independent.py','rswm/pusht_retention.py','rswm/models/dino_lora.py']}
    })
    print('LOCKED',taskset['attempts'],'candidates','reference_success',sum(r['final']['success'] for r in references),'reference_held',sum(r['held'] for r in references),flush=True)
    for t in taskset['tasks']:print('TASK',t['cohort'],t['id'],t['physical'],flush=True)


@torch.inference_mode()
def evaluate(args):
    root=Path(args.root);p=json.loads((root/'protocol.json').read_text());models=json.loads((root/'models.json').read_text())
    assert digest(root/'models.json')==p['models_sha256'] and digest(root/'tasks.json')==p['tasks_sha256']
    tasks=json.loads((root/'tasks.json').read_text())['tasks'][args.shard::args.shards]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    save_json(out/'protocol.json',vars(args)|{'locked_protocol_sha256':digest(root/'protocol.json'),'task_ids':[t['id'] for t in tasks]})
    base=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    initial=DinoTail(base).cuda().eval().requires_grad_(False);rows=[];started=time.monotonic()
    for task in tasks:
        genv,_,goalobs=replay(task,len(task['raw_actions']));np.testing.assert_array_equal(genv._get_obs(),task['goal_state']);genv.close()
        goalstate=np.array(task['goal_state'])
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
                h=remaining_horizon(cycle);horizons.append(h);control=SimpleNamespace(samples=64,iterations=5,horizon=h,return_best=False)
                mu=plan(model,hist,goal,control,rng,mu[:h]);action=mu[0].clone();hist[-1,:,394:]=model.a(action[None,None])[0,0]
                raw=(action.cpu().reshape(5,2)*ACTION_STD+ACTION_MEAN).numpy();obs=execute_chunk(env,raw)
                new=model.pack(visual(base,tail,obs)[None,None],normalized_proprio(obs)[None,None],torch.zeros(1,1,10,device='cuda'))[0]
                hist=torch.cat((hist[1:],new),0);mu=torch.cat((mu[1:],torch.zeros_like(mu[:1])),0)
                trace.append(metrics(env,goalstate));states.append(env._get_obs().tolist());actions.append(raw.tolist());frames.append(obs['visual'])
            extension,extension_states=hold_trace(env,goalstate,10);env.close()
            row={'cohort':task['cohort'],'id':task['id'],'arm':name,'trace':trace,'states':states,'actions':actions,'goal_state':goalstate.tolist(),
                 'horizons':horizons,'ever_success':any(t['success'] for t in trace[1:]),'final':trace[-1],
                 'extension_trace':extension,'extension_states':extension_states,'retained_throughout':all(t['success'] for t in extension),
                 'seconds':time.monotonic()-tick}
            rows.append(row);save_json(out/'results.json',rows)
            np.savez_compressed(out/f'{task["id"]}_{name}_frames.npz',frames=np.stack(frames),goal=goalobs['visual'])
            print('EPISODE_DONE',task['cohort'],task['id'],name,'final',row['final']['success'],'held',extension[-1]['success'],'coverage',round(trace[-1]['coverage'],4),'seconds',round(row['seconds'],1),flush=True)
            del model,tail,hist,goal;torch.cuda.empty_cache()
    save_json(out/'timing.json',{'seconds':time.monotonic()-started});(out/'DONE').write_text('All specified hard tasks and five models completed.\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='outputs/pusht_hard_comparison');p.add_argument('--init',action='store_true');p.add_argument('--out')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2);a=p.parse_args()
    if a.init:init(Path(a.root))
    else:
        if not a.out:p.error('--out required')
        evaluate(a)
if __name__=='__main__':main()
