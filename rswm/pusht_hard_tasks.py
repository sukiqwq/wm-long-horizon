"""Physical-only generator for distant and rotational reachable Push-T goals."""
import json
from pathlib import Path
import numpy as np
from rswm.pusht_control import PushTWrapper,metrics,save_json
from rswm.pusht_independent import replay


STRATA={
    'translation':{'distance':[70.,110.],'angle_deg':[0.,20.]},
    'rotation':{'distance':[20.,70.],'angle_deg':[30.,60.]},
    'combined':{'distance':[70.,110.],'angle_deg':[30.,60.]},
}


def within_walls(env):
    p=np.asarray(env.agent.position)
    if not np.all((p>=25)&(p<=487)):return False
    vertices=np.array([env.block.local_to_world(v) for shape in env.block.shapes for v in shape.get_vertices()])
    return bool(np.all((vertices>=25)&(vertices<=487)))


def candidate(seed):
    rng=np.random.default_rng(seed);centre=rng.uniform(210,302,2)
    theta=rng.uniform(-np.pi,np.pi);phi=rng.uniform(-np.pi,np.pi)
    u=np.array([np.cos(phi),np.sin(phi)]);v=np.array([-u[1],u[0]])
    offset=rng.uniform(-45,45);agent=centre+rng.uniform(105,125)*u+offset*v
    amplitude=rng.uniform(.085,.145);lateral=rng.uniform(-.035,.035)
    bend=rng.uniform(-.65,.65)
    actions=[-.035*u for _ in range(10)]
    # Gradually changing approach can induce off-centre torque; no model inputs.
    for t in range(50):
        a=bend*max(0,(t-20)/30)
        direction=-np.cos(a)*u+np.sin(a)*v
        actions.append(amplitude*direction+lateral*np.sin(np.pi*t/50)*v)
    task={'id':seed,'seed':seed,'initial_state':[*agent,*centre,theta,0.,0.],
          'raw_actions':np.array(actions).tolist(),'reference_raw_steps':50}
    env=PushTWrapper();env.update_env({'shape':'T'});env.prepare(seed,np.array(task['initial_state']))
    safe=within_walls(env);path=[env._get_obs().tolist()];start=None
    for t,a in enumerate(actions):
        env.step(a);safe=safe and within_walls(env);path.append(env._get_obs().tolist())
        if t==9:start=env._get_obs().copy()
    goal=env._get_obs().copy();assert metrics(env,goal)['success'] and metrics(env,goal)['coverage']>.999999
    env.close();env,_,_=replay(task,10);initial=metrics(env,goal);env.close()
    task.update(goal_state=goal.tolist(),history_state=start.tolist(),initial_metrics=initial,
                physical={'distance':initial['block_px'],'angle_deg':float(initial['angle_rad']*180/np.pi),
                          'wall_clear':safe,'initial_coverage':initial['coverage'],
                          'reference_agent_speed':float(np.linalg.norm(goal[5:]))},
                reference_states=path)
    return task


def qualifies(task,stratum):
    rule=STRATA[stratum];p=task['physical']
    return (p['wall_clear'] and not task['initial_metrics']['success'] and p['initial_coverage']<.8 and
            rule['distance'][0]<=p['distance']<=rule['distance'][1] and
            rule['angle_deg'][0]<=p['angle_deg']<=rule['angle_deg'][1])


def generate(seed_base,count_per_stratum=4,max_attempts=3000,progress=None):
    buckets={s:[] for s in STRATA};attempts=0
    while min(map(len,buckets.values()))<count_per_stratum and attempts<max_attempts:
        task=candidate(seed_base+attempts);attempts+=1
        for name,items in buckets.items():
            if len(items)<count_per_stratum and qualifies(task,name):
                task['cohort']=name;items.append(task);break
        if progress and attempts%25==0:print('GENERATION',attempts,{k:len(v) for k,v in buckets.items()},flush=True)
    if min(map(len,buckets.values()))<count_per_stratum:
        raise RuntimeError(f'Only { {k:len(v) for k,v in buckets.items()} } after{attempts} candidates')
    # Round-robin strata: each GPU receives two tasks per stratum when sharded by parity.
    tasks=[buckets[s][i] for i in range(count_per_stratum) for s in STRATA]
    return {'seed_base':seed_base,'attempts':attempts,'count_per_stratum':count_per_stratum,'strata':STRATA,'tasks':tasks}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed-base',type=int,default=6800000);p.add_argument('--count',type=int,default=1)
    p.add_argument('--out',default='outputs/pusht_hard_generator_smoke.json');a=p.parse_args()
    r=generate(a.seed_base,a.count,progress=True);save_json(a.out,r)
    print('GENERATOR_DONE',r['attempts'],[(t['id'],t['cohort'],t['physical']) for t in r['tasks']],flush=True)
