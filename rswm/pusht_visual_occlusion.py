"""Bounded paired visual-occlusion pilot; physics and dynamics predictor stay fixed."""
import argparse,copy,hashlib,json,time,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image,ImageDraw
from torchvision.transforms import Resize
from rswm.pilot import Dynamics,save_json
from rswm.pusht_control import DinoTail,DualDinoLoRA,visual,normalized_proprio,metrics,plan,ACTION_MEAN,ACTION_STD
from rswm.pusht_independent import replay,history_actions,checkpoint,verify_checkpoint,digest
from rswm.pusht_hard_tasks import generate
from rswm.pusht_hard_comparison import check_reference
from rswm.pusht_corrected_comparison import remaining_horizon
from rswm.pusht_retention import execute_chunk,hold_trace
from rswm.eval.fast_attention import install
from rswm.visual_occlusion import make_spec,apply,fraction,ContextResidualHead
from datasets.pusht_dset import PushTDataset
from datasets.img_transforms import default_transform

ROOT=Path('outputs/pusht_visual_occlusion')
LEVELS=['clean','mild','strong'];ARMS=['baseline','head','lora'];STEPS=400;BATCH=8;LR=3e-4
CODE=['rswm/pusht_visual_occlusion.py','rswm/visual_occlusion.py','rswm/pusht_control.py','rswm/pusht_independent.py',
      'rswm/pusht_hard_tasks.py','rswm/pusht_hard_comparison.py','rswm/pusht_corrected_comparison.py',
      'rswm/pusht_retention.py','rswm/models/dino_lora.py','rswm/eval/fast_attention.py']

def init():
    ROOT.mkdir(parents=True,exist_ok=False)
    protocol={'question':'Does a small readout or internal LoRA recover planning under static partial visual occlusion?',
      'setup_revision':'V1 requested40 val trajectories but local val has21; stopped before training. Use first20 val trajectories; preserve V1 setup archive.',
      'source':checkpoint('outputs/pusht_official_checkpoint'),'arms':ARMS,'levels':LEVELS,
      'task_selection':'First2 per unchanged physical stratum from seed12800000; six new tasks, no model outcome selection',
      'occluder':'Static noncolliding opaque T; nested20%/40% initial block pixel masks. Never tracks object. Same pixels across models.',
      'goal':'Clean goal image encoded by original frozen DINO for ALL arms; proprioception unchanged.',
      'target':'Frozen original DINO features of paired CLEAN training images; no physical state labels in training.',
      'adaptation':'Only head or LoRA trained. Same original dynamics predictor and goal encoder frozen throughout.',
      'head':'Local+3x3 mean+global mean patch features -> rank8 GELU ->384 residual;12,288 weights; blend.1',
      'lora':'Rank4 Q/V in last2 blocks, frozen reference blend.1;12,288 weights; B=0 initially',
      'training':{'trajectories':200,'frames_each':2,'val_trajectories':20,'levels':LEVELS,'steps':STEPS,'batch':BATCH,'lr':LR,
                  'optimizer':'AdamW,weight_decay.01','seed':0,'batch_seed':7361,'mode':'FP32 eval-mode tail, no dropout',
                  'selection':'Fixed final400; no hyperparameter/checkpoint selection on control results'},
      'planner':{'samples':64,'iterations':5,'cycles':10,'raw_per_cycle':5,'horizons':[5,5,5,5,5,5,4,3,2,1],'hold_raw':50},
      'primary':'Per-arm mean final block overlap and paired degradation clean->mild/strong on six shared fresh tasks',
      'guards':'Final/held joint xy<20px and angle<20deg success; also report overlap>=.95; clean-task regressions',
      'screen':'A method is promising only if both occluded-level mean overlaps exceed baseline and final successes are not lower; report clean regression separately. One-seed pilot, not robust confirmation.',
      'budget':'One GPU0, memory cap20%,400 updates per adapter,54 controls,external1800-second run timeout',
      'limits':['Artificial opaque image-plane occluder; not a second physical T','Clean target image; noisy-goal setting not tested',
                'Single adapter training seed and six tasks; repeated levels are paired observations',
                'Nominal occlusion calibrated at initial state; realized fractions vary with motion and are logged',
                'Parameter/update matching does not equalize FLOPs or model function classes','Frozen-feature recovery objective, not prior joint dynamics fine-tuning'],
      'code_sha256':{p:digest(p) for p in CODE}}
    save_json(ROOT/'prespecified.json',protocol)
    tasks=generate(12800000,2,progress=True)
    previous=set()
    for f in Path('outputs').glob('*/tasks.json'):
        if f.parent==ROOT:continue
        if f.parent==Path('outputs/pusht_visual_occlusion_setup_v1'):
            assert not (f.parent/'controls.json').exists()
            assert not (f.parent/'head').exists() and not (f.parent/'lora').exists()
            assert tasks==json.loads(f.read_text()),'Setup retry must use identical tasks'
            continue
        x=json.loads(f.read_text());ts=x.get('tasks',[]) if isinstance(x,dict) else x
        if isinstance(ts,list):previous.update(t['id'] for t in ts if isinstance(t,dict) and 'id'in t)
    assert not previous&{t['id'] for t in tasks['tasks']}
    refs=[check_reference(t) for t in tasks['tasks']];assert all(r['held'] for r in refs)
    panels=[];layouts={};evidence=[]
    for task in tasks['tasks']:
        env,history,obs=replay(task,10);start=obs['visual'];images=[x['visual'].copy() for x in history]
        for j,a in enumerate(task['raw_actions'][10:]):
            o,_,_,_=env.step(np.asarray(a))
            if (j+1)%5==0:images.append(o['visual'].copy())
        env.close()
        spec=None
        for attempt in range(100):
            candidate=make_spec(start,task['id']+40000000+attempt*100000)
            strong=[fraction(im,candidate,'strong') for im in images]
            if max(strong)<=.70 and np.mean(strong)>=.08:spec=candidate;break
        if spec is None:raise RuntimeError('No bounded static occluder for task')
        layouts[str(task['id'])]=spec
        record={'id':task['id'],'occlusion':{lv:[fraction(im,spec,lv) for im in images] for lv in LEVELS},'layout_attempt':attempt}
        evidence.append(record)
        # Replay the same actions while rendering overlays; physical states must stay exact.
        env,_,o=replay(task,10)
        for j,a in enumerate(task['raw_actions'][10:]):
            before=env._get_obs().copy();apply(o['visual'],spec,'strong')
            np.testing.assert_array_equal(before,env._get_obs())
            o,_,_,_=env.step(np.asarray(a));np.testing.assert_array_equal(env._get_obs(),task['reference_states'][11+j])
        env.close()
        panels.append((task,start,images[-1],spec))
    sheet=Image.new('RGB',(4*224,6*252),'white');d=ImageDraw.Draw(sheet)
    for row,(task,start,goal,spec) in enumerate(panels):
        for col,lv in enumerate(LEVELS):
            sheet.paste(Image.fromarray(apply(start,spec,lv)),(col*224,row*252+24))
            d.text((col*224+5,row*252+5),f"{task['cohort']} {task['id']} {lv}",fill='black')
        sheet.paste(Image.fromarray(goal),(672,row*252+24));d.text((677,row*252+5),'Clean goal',fill='black')
    sheet.save(ROOT/'occlusion_preview.png')
    save_json(ROOT/'tasks.json',tasks);save_json(ROOT/'layouts.json',layouts)
    save_json(ROOT/'reference_checks.json',refs);save_json(ROOT/'occlusion_reference.json',evidence)
    save_json(ROOT/'protocol.json',protocol|{'prespecified_sha256':digest(ROOT/'prespecified.json'),
       'tasks_sha256':digest(ROOT/'tasks.json'),'layouts_sha256':digest(ROOT/'layouts.json'),
       'reference_sha256':digest(ROOT/'reference_checks.json'),'render_physics_invariance':True})
    print('INIT_DONE',len(tasks['tasks']),'fresh tasks; paired render/physics invariance passed',flush=True)


def verify():
    p=json.loads((ROOT/'protocol.json').read_text());verify_checkpoint(p['source'])
    for f,key in [('prespecified.json','prespecified_sha256'),('tasks.json','tasks_sha256'),('layouts.json','layouts_sha256'),('reference_checks.json','reference_sha256')]:assert digest(ROOT/f)==p[key]
    for f,h in p['code_sha256'].items():assert digest(f)==h,f
    return p


@torch.no_grad()
def prefix(base,images):
    x=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2).float()/255
    x=Resize(196)(default_transform(224)(x));h=base.prepare_tokens_with_masks(x)
    for b in base.blocks[:-2]:h=b(h)
    return h


@torch.no_grad()
def cache(base,tail):
    result={};audits={};ids={};beg=time.monotonic()
    for split,n in [('train',200),('val',20)]:
        ds=PushTDataset(data_path='data/pusht_noise/'+split)
        selected=[i for i,l in enumerate(ds.seq_lengths) if l>=30][:n];assert len(selected)==n
        ids[split]=selected;hs=[];targets=[];labels=[];fractions=[];buffer=[];cleanbuf=[];labelbuf=[]
        def flush():
            if not buffer:return
            h=prefix(base,buffer);clean=prefix(base,cleanbuf);z=tail(clean)
            hs.append(h.cpu());targets.append(z.cpu());labels.extend(labelbuf)
            buffer.clear();cleanbuf.clear();labelbuf.clear()
        for k,i in enumerate(selected):
            obs,_,_,_=ds.get_frames(i,[10,int(ds.seq_lengths[i])//2])
            imgs=obs['visual'].permute(0,2,3,1).mul(255).round().byte().numpy()
            for frame,im in enumerate(imgs):
                spec=make_spec(im,51000000+(0 if split=='train' else 1000000)+i*13+frame)
                for li,lv in enumerate(LEVELS):
                    buffer.append(apply(im,spec,lv));cleanbuf.append(im);labelbuf.append(li)
                    fractions.append(fraction(im,spec,lv))
                if len(buffer)>=12:flush()
            if (k+1)%40==0:print('CACHE',split,k+1,'/',n,'seconds',round(time.monotonic()-beg,1),flush=True)
        flush();result[split]={'h':torch.cat(hs),'target':torch.cat(targets),'level':torch.tensor(labels)}
        torch.save(result[split],ROOT/f'cache_{split}.pt')
        audits[split]={'images':n*2,'examples':len(labels),'mean_occlusion':float(np.mean(fractions))}
    save_json(ROOT/'training_data.json',{'ids':ids,'audit':audits,'seconds':time.monotonic()-beg,'no_physical_labels_used':True})
    return result


def tensor_hash(module):
    h=hashlib.sha256()
    for name,t in module.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def validation(tail,data):
    sums=np.zeros(3);counts=np.zeros(3)
    for start in range(0,len(data['h']),16):
        target=data['target'][start:start+16].cuda();out=tail(data['h'][start:start+16].cuda())
        losses=(out-target).square().mean((1,2)).cpu().numpy();lv=data['level'][start:start+16].numpy()
        for i,v in zip(lv,losses):sums[i]+=v;counts[i]+=1
    return {LEVELS[i]:float(sums[i]/counts[i]) for i in range(3)}


def train(arm,initial,data):
    torch.manual_seed(0)
    model=(ContextResidualHead(copy.deepcopy(initial)) if arm=='head' else DualDinoLoRA(initial,4,.1)).cuda().eval()
    params=[p for p in model.parameters() if p.requires_grad];n=sum(p.numel() for p in params);assert n==12288
    reference_hash=tensor_hash(model.reference);fixed_before={k:t.detach().clone() for k,t in model.named_parameters() if not t.requires_grad}
    h=data['val']['h'][:4].cuda()
    with torch.no_grad():assert torch.equal(model(h),initial(h))
    initial_scores=validation(model,data['val']);opt=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
    rng=np.random.default_rng(7361);trace=[];order=hashlib.sha256();beg=time.monotonic()
    for step in range(1,STEPS+1):
        idx=rng.integers(len(data['train']['h']),size=BATCH);order.update(idx.tobytes())
        h=data['train']['h'][idx].cuda();y=data['train']['target'][idx].cuda()
        loss=(model(h)-y).square().mean();assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%100==0:
            row={'step':step,'loss':float(loss.detach()),'seconds':time.monotonic()-beg};trace.append(row);print('TRAIN',arm,row,flush=True)
    assert tensor_hash(model.reference)==reference_hash
    for k,t in model.named_parameters():
        if k in fixed_before:assert torch.equal(t,fixed_before[k]),k
    final=validation(model,data['val']);out=ROOT/arm;out.mkdir()
    torch.save(model.state_dict(),out/'tail.pt')
    record={'parameters':n,'steps':STEPS,'lr':LR,'initial':initial_scores,'final':final,'trace':trace,
      'batch_hash':order.hexdigest(),'reference_unchanged':True,'all_nontrainable_weights_unchanged':True,
      'seconds':time.monotonic()-beg,'checkpoint_sha256':digest(out/'tail.pt')}
    save_json(out/'training.json',record);print('TRAIN_DONE',arm,final,flush=True)
    return model.requires_grad_(False),record


@torch.inference_mode()
def controls(base,initial,tails,model):
    tasks=json.loads((ROOT/'tasks.json').read_text())['tasks'];layouts=json.loads((ROOT/'layouts.json').read_text())
    rows=[];beg=time.monotonic()
    for task in tasks:
        spec=layouts[str(task['id'])];goalenv,_,goalobs=replay(task,len(task['raw_actions']));goalstate=np.asarray(task['goal_state']);goalenv.close()
        goal=model.pack(visual(base,initial,goalobs)[None,None],normalized_proprio(goalobs)[None,None],torch.zeros(1,1,10,device='cuda'))[0,0]
        for level in LEVELS:
            for arm in ARMS:
                tail=tails[arm];env,history,obs=replay(task,10);start=env._get_obs().copy();np.testing.assert_array_equal(start,task['history_state'])
                def rendered(o):return dict(o,visual=apply(o['visual'],spec,level))
                seen=[rendered(o) for o in history]
                hist=model.pack(torch.stack([visual(base,tail,o) for o in seen])[None],torch.stack([normalized_proprio(o) for o in history])[None],history_actions(task).cuda()[None])[0]
                trace=[metrics(env,goalstate)];states=[start.tolist()];actions=[];frames=[seen[-1]['visual']];fractions=[fraction(obs['visual'],spec,level)];tick=time.monotonic()
                rng=torch.Generator(device='cuda').manual_seed(task['seed']);mu=torch.zeros(5,10,device='cuda')
                for cycle in range(10):
                    h=remaining_horizon(cycle)
                    mu=plan(model,hist,goal,SimpleNamespace(samples=64,iterations=5,horizon=h,return_best=False),rng,mu[:h]);action=mu[0].clone()
                    hist[-1,:,394:]=model.a(action[None,None])[0,0]
                    raw=(action.cpu().reshape(5,2)*ACTION_STD+ACTION_MEAN).numpy();obs=execute_chunk(env,raw);seen=rendered(obs)
                    new=model.pack(visual(base,tail,seen)[None,None],normalized_proprio(obs)[None,None],torch.zeros(1,1,10,device='cuda'))[0]
                    hist=torch.cat((hist[1:],new),0);mu=torch.cat((mu[1:],torch.zeros_like(mu[:1])),0)
                    trace.append(metrics(env,goalstate));states.append(env._get_obs().tolist());actions.append(raw.tolist());frames.append(seen['visual']);fractions.append(fraction(obs['visual'],spec,level))
                extension,extstates=hold_trace(env,goalstate,10);env.close()
                row={'id':task['id'],'cohort':task['cohort'],'level':level,'arm':arm,'trace':trace,'states':states,'actions':actions,
                   'goal_state':goalstate.tolist(),'final':trace[-1],'held':extension[-1], 'hold_trace':extension,
                   'occluded_fractions':fractions,'seconds':time.monotonic()-tick}
                rows.append(row);save_json(ROOT/'controls.json',rows)
                np.savez_compressed(ROOT/'frames'/f"{task['id']}_{level}_{arm}.npz",frames=np.stack(frames),goal=goalobs['visual'])
                print('CONTROL',len(rows),'/54',task['id'],level,arm,'overlap',round(row['final']['coverage'],4),'success',row['final']['success'],'seconds',round(row['seconds'],1),flush=True)
    save_json(ROOT/'control_timing.json',{'seconds':time.monotonic()-beg})
    return rows


def summarize(rows,training):
    verify();assert len(rows)==len({(r['id'],r['level'],r['arm']) for r in rows})==54
    groups={};paired={};ids=sorted({r['id'] for r in rows});assert len(ids)==6
    for lv in LEVELS:
        groups[lv]={}
        for arm in ARMS:
            rr=[r for r in rows if r['level']==lv and r['arm']==arm];assert len(rr)==6
            groups[lv][arm]={'overlap':float(np.mean([r['final']['coverage'] for r in rr])),
              'success':sum(r['final']['success'] for r in rr),'held_success':sum(r['held']['success'] for r in rr),
              'coverage95':sum(r['final']['coverage_success'] for r in rr),
              'mean_realized_occlusion':float(np.mean([np.mean(r['occluded_fractions']) for r in rr]))}
        paired[lv]={}
        for arm in ['head','lora']:
            gains=[]
            for tid in ids:
                get=lambda a:next(r for r in rows if (r['id'],r['level'],r['arm'])==(tid,lv,a))
                gains.append(100*(get(arm)['final']['coverage']-get('baseline')['final']['coverage']))
            paired[lv][arm]={'mean_gain_pp':float(np.mean(gains)),'per_task_gain_pp':dict(zip(map(str,ids),gains))}
    passed={a:all(paired[lv][a]['mean_gain_pp']>0 and groups[lv][a]['success']>=groups[lv]['baseline']['success'] for lv in ['mild','strong']) for a in ['head','lora']}
    result={'groups':groups,'paired_vs_baseline':paired,'promising_screen':passed,'training':training,
      'limits':json.loads((ROOT/'protocol.json').read_text())['limits']}
    save_json(ROOT/'results.json',result)
    assert training['head']['batch_hash']==training['lora']['batch_hash']
    for r in rows:
        assert len(r['states'])==len(r['trace'])==11 and np.asarray(r['actions']).shape==(10,5,2)
        assert np.isfinite(r['states']).all() and np.isfinite(r['actions']).all()
        with np.load(ROOT/'frames'/f"{r['id']}_{r['level']}_{r['arm']}.npz") as f:assert len(f['frames'])==11
    save_json(ROOT/'verification.json',{'completed_controls':54,'fresh_tasks':6,'code_input_checkpoint_hashes_verified':True,
      'paired_physics_render_invariance':True,'equal_trainable_parameters':12288,'identical_training_batches':True,
      'frozen_predictor_unchanged':True,'frozen_reference_and_nontrainable_weights_unchanged':True,
      'frame_archives_checked':54,'training_seed_count':1})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.6));x=np.arange(3)
    for j,a in enumerate(ARMS):
        vals=[100*groups[lv][a]['overlap'] for lv in LEVELS];xx=x+(j-1)*.24
        ax.bar(xx,vals,width=.23,label=a)
        for q,lv,v in zip(xx,LEVELS,vals):ax.text(q,v+1,f"{groups[lv][a]['success']}/6",ha='center',fontsize=9)
    ax.set_xticks(x,['Clean','Mild (20% at start)','Strong (40% at start)']);ax.set_ylabel('Mean final block overlap (%)');ax.set_ylim(0,108);ax.legend();ax.grid(axis='y',alpha=.2)
    ax.set_title('Same physics and frozen predictor; six paired tasks, one training seed')
    fig.tight_layout();fig.savefig(ROOT/'comparison.png',dpi=150);plt.close(fig)
    lines=['视觉T遮挡小实验完成：6个新任务×3视觉条件×3模型=54次控制。','物理任务与预测器固定；目标图清晰；两种适配器各400步、12,288个参数。']
    for lv in LEVELS:
        lines.append(lv+': '+'；'.join(f"{a} 重合度{100*groups[lv][a]['overlap']:.2f}%，成功{groups[lv][a]['success']}/6" for a in ARMS))
    lines+=['初筛结果:'+str(passed),'这是单训练seed探索；不是稳定泛化结论。完整条件和限制见protocol.json。']
    (ROOT/'summary_zh.txt').write_text('\n'.join(lines)+'\n');(ROOT/'DONE').write_text('All training,54 controls,hash/physics audits and summary completed.\n')
    print('ALL_DONE',json.dumps(groups),flush=True)


def run():
    p=verify();torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.20)
    torch.manual_seed(0);np.random.seed(0);beg=time.monotonic();(ROOT/'frames').mkdir()
    base=torch.hub.load('facebookresearch/dinov2','dinov2_vits14').cuda().eval().requires_grad_(False)
    initial=DinoTail(base).cuda().eval().requires_grad_(False);initial.load_state_dict(torch.load(Path(p['source']['path'])/'tail.pt',weights_only=True))
    data=cache(base,initial);torch.save(data,ROOT/'feature_cache.pt')
    baseline_scores=validation(initial,data['val']);save_json(ROOT/'baseline_validation.json',baseline_scores)
    tails={'baseline':initial};training={}
    for arm in ['head','lora']:tails[arm],training[arm]=train(arm,initial,data)
    del data
    model=Dynamics().cuda().eval().requires_grad_(False);model.load_state_dict(torch.load(Path(p['source']['path'])/'dynamics.pt',weights_only=True));install(model)
    frozen_hash=tensor_hash(model);rows=controls(base,initial,tails,model);assert tensor_hash(model)==frozen_hash
    summarize(rows,training);save_json(ROOT/'timing.json',{'seconds':time.monotonic()-beg,'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved()})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['init','run']);a=ap.parse_args()
    try:init() if a.command=='init' else run()
    except Exception:
        if ROOT.exists():(ROOT/'FAILED.txt').write_text(traceback.format_exc())
        raise
if __name__=='__main__':main()
