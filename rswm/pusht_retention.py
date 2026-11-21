"""Bounded post-hoc diagnostics for reaching versus retaining Push-T goals."""
import argparse
import json
from pathlib import Path
import numpy as np
from rswm.pusht_independent import replay, digest, checkpoint, save_json
from rswm.pusht_control import metrics

SOURCE=Path('outputs/pusht_independent_staged')


def source_rows():
    return sum([json.loads((SOURCE/d/'results.json').read_text()) for d in ['test_control','test_control_shard1']],[])


def tasks():
    return json.loads((SOURCE/'test.json').read_text())['tasks']


def execute_chunk(env, chunk):
    # Saved planner actions were float32 at execution; retain multiplication rounding.
    for action in np.asarray(chunk,dtype=np.float32):
        obs,_,done,info=env.step(action)
        assert not done, 'Environment termination semantics changed'
    return obs


def restore_row(task, row, cycle):
    env,history,obs=replay(task,10)
    np.testing.assert_array_equal(env._get_obs(),row['states'][0])
    for i,chunk in enumerate(row['actions'][:cycle]):
        obs=execute_chunk(env,chunk)
        np.testing.assert_array_equal(env._get_obs(),row['states'][i+1])
    return env,obs


def hold_trace(env, goal, cycles):
    trace=[metrics(env,goal)];states=[env._get_obs().tolist()]
    for _ in range(cycles):
        execute_chunk(env,np.zeros((5,2),dtype=np.float32))
        trace.append(metrics(env,goal));states.append(env._get_obs().tolist())
    return trace,states


def inspect(out):
    out.mkdir(parents=True,exist_ok=False)
    ts={t['id']:t for t in tasks()};rows=source_rows();hits=[];replays=[]
    save_json(out/'protocol.json',{
        'scope':'Post-hoc diagnosis on all8 previous final-test tasks, now reused development tasks; not independent confirmation',
        'source_task_sha256':digest(SOURCE/'test.json'),
        'source_results_sha256':{d:digest(SOURCE/d/'results.json') for d in ['test_control','test_control_shard1']},
        'fixed_model':checkpoint('outputs/pusht_official_checkpoint'),
        'oracle_hold':'First recorded successful macro boundary in each of40 previous runs, then execute real raw-zero actions to cycle10 and for50 additional raw steps; truth used ONLY for diagnostic stopping',
        'goal_hold':'Replay generating actions to true goal; execute50 real zero raw actions; never pause simulator/None-action',
        'training_updates':0})
    for row in rows:
        # Check ALL saved trajectories, not only successful examples.
        env,_=restore_row(ts[row['id']],row,10);env.close()
        if not row['ever_success']:continue
        first=next(i for i,v in enumerate(row['trace']) if i and v['success'])
        env,obs=restore_row(ts[row['id']],row,first)
        trace,states=hold_trace(env,np.array(row['goal_state']),10-first)
        long_trace,long_states=hold_trace(env,np.array(row['goal_state']),10)
        env.close()
        nxt=row['trace'][first+1]
        hit={'id':row['id'],'arm':row['arm'],'first_success_cycle':first,
            'goal_speed':float(np.linalg.norm(np.array(row['goal_state'])[5:])),
            'arrival_speed':float(np.linalg.norm(np.array(row['states'][first])[5:])),
            'arrival':row['trace'][first],'next_original':nxt,'original_final':row['final'],
            'hold_final':trace[-1],'hold_always_success':all(t['success'] for t in trace),
            'hold_extension_final':long_trace[-1],'hold_extension_always_success':all(t['success'] for t in long_trace),
            'hold_trace':trace,'hold_states':states,'extension_trace':long_trace,'extension_states':long_states}
        hits.append(hit);save_json(out/'arrival_holds.json',hits)
    for task in ts.values():
        env,_,obs=replay(task);trace,states=hold_trace(env,np.array(task['goal_state']),10);env.close()
        replays.append({'id':task['id'],'goal_speed':float(np.linalg.norm(np.array(task['goal_state'])[5:])),
            'hold_trace':trace,'hold_states':states,'final':trace[-1],'always_success':all(t['success'] for t in trace)})
    save_json(out/'reference_goal_holds.json',replays)
    summary={'previous_runs_replayed_exactly':len(rows),'arrivals':len(hits),
        'original_retained':sum(r['original_final']['success'] for r in hits),
        'oracle_hold_retained':sum(r['hold_final']['success'] for r in hits),
        'oracle_hold_extension_retained':sum(r['hold_extension_final']['success'] for r in hits),
        'reference_goal_hold_retained':sum(r['final']['success'] for r in replays),
        'goal_speed_range':[min(r['goal_speed'] for r in replays),max(r['goal_speed'] for r in replays)],
        'arms':{arm:{'arrivals':sum(r['arm']==arm for r in hits),
                    'retained':sum(r['arm']==arm and r['hold_final']['success'] for r in hits)}
                for arm in sorted({r['arm'] for r in rows})}}
    save_json(out/'replay_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    (out/'REPLAY_DONE').write_text('All40 original trajectories reproduced exactly; physical hold counterfactuals completed.\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='outputs/pusht_retention_diagnostic');a=p.parse_args();inspect(Path(a.out))
if __name__=='__main__':main()
