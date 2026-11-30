"""visual_bench_bisim_v3 analysis (one training seed): the split-learning-rate arms joint_split / bisim_split / bisim_split_norho next to
frozen / head / lora / e2pred of visual_bench_random (baseline_reference), predft_lowlr of visual_bench_predft_lowlr (lowlr_reference), joint
of visual_bench_predft (joint_reference) and bisim / bisim_norho v2 of visual_bench_bisim_v2 (bisim_v2_reference); same training seed, same
tasks / layouts / precision (not re-run).

    python scripts/analyze_visual_bench_bisim_v3.py --config configs/experiment/visual_bench_bisim_v3_s0.yaml --other outputs/visual_bench_bisim_v3_s1

Writes report_zh.txt, benchmark_table.csv, paired_bisim.json, analysis.json, comparison.png, ratio_trace.png into the run root. Facts only.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rswm.visual_bench import settings, checked
from rswm.visual_bench_compare import tasks_equivalent

NAMES = {'clean': '干净', 'static_t': '静态T遮挡', 'moving_t': '移动T遮挡', 'clutter': '相似物干扰',
         'texture': '背景纹理', 'blur': '模糊', 'composed': '组合干扰（训练未见组合）', 'random_t': '随机游走T遮挡'}
EN = {'clean': 'Clean', 'static_t': 'Static T', 'moving_t': 'Moving T', 'clutter': 'Clutter', 'texture': 'Texture', 'blur': 'Blur', 'composed': 'Composed', 'random_t': 'Random-walk T'}
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred', 'predft_lowlr': 'predft_lowlr', 'joint': 'joint', 'bisim_v2': 'bisim v2', 'bisim_norho_v2': 'bisim_norho v2',
          'joint_split': 'joint_split', 'bisim_split': 'bisim_split', 'bisim_split_norho': 'bisim_split_norho'}
ENARM = {'baseline': 'frozen', 'head': 'head', 'lora': 'lora', 'e2pred': 'e2pred', 'predft_lowlr': 'predft_lowlr', 'joint': 'joint', 'bisim_v2': 'bisim_v2', 'bisim_norho_v2': 'bisim_norho_v2',
         'joint_split': 'joint_split', 'bisim_split': 'bisim_split', 'bisim_split_norho': 'bisim_split_norho'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100', 'predft_lowlr': '#9b59b6', 'joint': '#5d6d7e', 'bisim_v2': '#e8a0a0', 'bisim_norho_v2': '#f2c6d0',
          'joint_split': '#1f3a5f', 'bisim_split': '#c0392b', 'bisim_split_norho': '#e67e9f'}
REF_ARMS = ['baseline', 'head', 'lora', 'e2pred']
ARMS = ['joint_split', 'bisim_split', 'bisim_split_norho']
DELTAS = [('joint_split', 'baseline'), ('bisim_split', 'joint_split'), ('bisim_split_norho', 'joint_split'), ('bisim_split', 'bisim_split_norho'),
          ('bisim_split', 'baseline'), ('bisim_split_norho', 'baseline'), ('joint_split', 'predft_lowlr'), ('joint_split', 'joint'),
          ('bisim_split', 'bisim_v2'), ('bisim_split_norho', 'bisim_norho_v2'), ('joint_split', 'head'), ('bisim_split', 'head')]


def load_rows(root):
    rows = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    return {(r['id'], r['condition'], r['arm']): r for r in rows}, rows


def nan(q, k):
    return q.get(k, float('nan'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--other', default=None, help='root of the other seed (task identity check)')
    args = ap.parse_args()
    c, root = settings(args.config)
    checked(c, root)
    arms = c['arms']; assert arms == ARMS, arms
    assert int(c['bisim'].get('version', 1)) == 2 and 'predictor_lr' in c, c
    assert (root/'DONE').exists() and not [f for f in root.glob('FAILED*.txt') if f.stat().st_mtime > (root/'DONE').stat().st_mtime]
    reference = Path(c['baseline_reference']); lowlr_root = Path(c['lowlr_reference']); joint_root = Path(c['joint_reference']); v2_root = Path(c['bisim_v2_reference'])
    index, rows = load_rows(root); rindex, rrows = load_rows(reference); lindex, lrows = load_rows(lowlr_root); jindex, jrows = load_rows(joint_root); v2index, v2rows = load_rows(v2_root)
    conditions = c['pusht_conditions']; ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)*len(arms)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    for rr in (rrows, lrows, jrows, v2rows):
        assert sorted({r['precision'] for r in rr}) == ['fp32']
    cfg = {n: json.loads((p/'protocol.json').read_text())['settings'] for n, p in (('reference', reference), ('lowlr', lowlr_root), ('joint', joint_root), ('v2', v2_root))}
    ref_arms = [a for a in REF_ARMS if a in cfg['reference']['arms']]
    assert cfg['lowlr']['arms'] == ['predft'] and 'joint' in cfg['joint']['arms'] and cfg['v2']['arms'] == ['bisim', 'bisim_norho'] and int(cfg['v2']['bisim'].get('version', 1)) == 2
    tasks_all = json.loads((root/'pusht/tasks.json').read_text())
    checks = {'task_ids': ids, 'task_seed': c['task_seed'], 'reference': str(reference), 'lowlr_reference': str(lowlr_root), 'joint_reference': str(joint_root), 'bisim_v2_reference': str(v2_root)}
    for n, p in (('reference', reference), ('lowlr_reference', lowlr_root), ('joint_reference', joint_root), ('v2_reference', v2_root)):
        checks[f'tasks_equivalent_to_{n}'] = tasks_equivalent(tasks_all, json.loads((p/'pusht/tasks.json').read_text()))
        checks[f'layouts_identical_to_{n}'] = (root/'pusht/layouts.json').read_text() == (p/'pusht/layouts.json').read_text()
    checks.update({'same_training_seed': all(c['training_seed'] == x['training_seed'] for x in cfg.values()),
                   'train_conditions_identical': all(c['train_conditions'] == x['train_conditions'] for x in cfg.values()),
                   'same_batch_seed_steps_batch_as_v2_and_joint': all((c['batch_seed'], c['steps'], c['batch']) == (x['batch_seed'], x['steps'], x['batch']) for x in (cfg['v2'], cfg['joint'])),
                   'encoder_lr_equals_v2_lr': float(c['lr']) == float(cfg['v2']['lr']), 'predictor_lr_equals_lowlr_lr': float(c['predictor_lr']) == float(cfg['lowlr']['lr']),
                   'lowlr_steps': cfg['lowlr']['steps'], 'bisim_config': c['bisim'], 'bisim_config_equals_v2': c['bisim'] == cfg['v2']['bisim'], 'reference_arms': ref_arms,
                   'lr': c['lr'], 'predictor_lr': c['predictor_lr']})
    assert all(checks[k] for k in checks if k.startswith(('layouts_identical', 'same_', 'train_conditions', 'encoder_lr', 'predictor_lr_equals', 'bisim_config_equals')))
    if args.other and (Path(args.other)/'pusht/tasks.json').exists():
        checks['tasks_equivalent_to_other_seed'] = tasks_equivalent(tasks_all, json.loads((Path(args.other)/'pusht/tasks.json').read_text()))
    result = json.loads((root/'results.json').read_text())['pusht']
    extra = ['predft_lowlr', 'joint', 'bisim_v2', 'bisim_norho_v2']
    all_arms = ref_arms + extra + arms
    values = {v: {} for v in conditions}
    for v in conditions:
        for a in ref_arms:
            values[v][a] = np.array([100*rindex[i, v, a]['final']['coverage'] for i in ids])
        values[v]['predft_lowlr'] = np.array([100*lindex[i, v, 'predft']['final']['coverage'] for i in ids])
        values[v]['joint'] = np.array([100*jindex[i, v, 'joint']['final']['coverage'] for i in ids])
        values[v]['bisim_v2'] = np.array([100*v2index[i, v, 'bisim']['final']['coverage'] for i in ids])
        values[v]['bisim_norho_v2'] = np.array([100*v2index[i, v, 'bisim_norho']['final']['coverage'] for i in ids])
        for a in arms:
            values[v][a] = np.array([100*index[i, v, a]['final']['coverage'] for i in ids])
            np.testing.assert_allclose(result[v][a]['mean_overlap'], values[v][a].mean(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(result[v]['baseline']['mean_overlap'], values[v]['baseline'].mean(), atol=1e-9, rtol=0)
    seconds = {a: float(np.mean([r['seconds'] for r in rows if r['arm'] == a])) for a in arms}
    train = {}
    for a in arms:
        r = json.loads((root/'pusht'/a/'training.json').read_text())
        train[a] = {k: r[k] for k in ('trace', 'ratio_trace', 'lambda_calibration', 'steps', 'parameters', 'batch_sha256', 'objective', 'checkpoint_sha256', 'tail_sha256', 'bisim_proj_sha256') if k in r}
        assert r['objective']['optimizer'].get('split_learning_rates') is True, a
        train[a]['optimizer'] = r['objective']['optimizer']
    bisim_arms = [a for a in arms if 'lambda_calibration' in train[a]]
    lam = {a: train[a]['lambda_calibration']['lambda'] for a in bisim_arms}
    src = {a: 'this_run' for a in arms} | {a: str(reference) for a in ref_arms} | {'predft_lowlr': str(lowlr_root), 'joint': str(joint_root), 'bisim_v2': str(v2_root), 'bisim_norho_v2': str(v2_root)}
    lines = [f'bisimulation 臂 v3 joint_split / bisim_split / bisim_split_norho（拆分学习率：预测器 LoRA + LayerNorm lr {c["predictor_lr"]:g}，编码器 DualDinoLoRA + 投影头 lr {c["lr"]:g}；结构、λ 校准、VC-Reg、训练混合、{c["steps"]} 步与 bisim v2 相同；fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}）：PushT {len(ids)} 任务、{len(conditions)} 个视觉条件；'
             f'{[LABELS[a] for a in ref_arms]} 引用 {reference}，predft_lowlr 引用 {lowlr_root}（lr {cfg["lowlr"]["lr"]:g}、{cfg["lowlr"]["steps"]} 步），joint 引用 {joint_root}，bisim / bisim_norho v2 引用 {v2_root}（同任务、同 layout、同训练 seed、同精度，不重跑）',
             f'本次 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。',
             f'bisim 超参（v2 同款）：{c["bisim"]}；校准得到 λ = ' + ', '.join(f'{a} {lam[a]:.3g}' for a in bisim_arms) + '（规则：第 1 步 batch 上更新前 预测损失 / L_bisim，取 2 位有效数字；batch 内配对）。', '',
             'PushT平均最终块重合度%，越高越好：',
             '条件 | '+' | '.join(LABELS[a] for a in all_arms)+' | '+' | '.join(f'{LABELS[a]}改善任务' for a in all_arms if a != 'baseline')]
    table, paired, grid = [], {}, {}
    for v in conditions:
        paired[v] = {}; grid[v] = {a: float(values[v][a].mean()) for a in all_arms}
        counts = []
        for a in all_arms:
            gain = values[v][a]-values[v]['baseline']
            paired[v][a] = {'mean': grid[v][a], 'mean_gain_vs_frozen': float(gain.mean()), 'improved': int((gain > 0).sum()), 'per_task_gain_vs_frozen': dict(zip(map(str, ids), gain.tolist()))}
            table.append({'environment': 'pusht', 'condition': v, 'arm': ENARM[a], 'mean': grid[v][a], 'gain_vs_baseline': float(gain.mean()), 'improved': int((gain > 0).sum()), 'n': len(ids),
                          'precision': 'fp32', 'training_seed': c['training_seed'], 'source': src[a]})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        for x, y in DELTAS:
            if x in all_arms and y in all_arms:
                d = values[v][x]-values[v][y]
                paired[v][f'{x}_minus_{y}'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in all_arms)+' | '+' | '.join(counts))
    deltas = [(x, y) for x, y in DELTAS if x in all_arms and y in all_arms]
    per_task_keys = ['joint_split_minus_baseline', 'bisim_split_minus_joint_split', 'bisim_split_norho_minus_joint_split', 'bisim_split_minus_bisim_split_norho']
    lines += ['', '逐任务差（百分点；正 = 前者更高）：', '条件 | '+' | '.join(f'{ENARM[x]}−{ENARM[y]} 均值 (任务数>0)' for x, y in deltas)+' | 逐任务 joint_split−frozen | 逐任务 bisim_split−joint_split | 逐任务 bisim_split_norho−joint_split | 逐任务 bisim_split−bisim_split_norho']
    for v in conditions:
        cells = [f"{paired[v][f'{x}_minus_{y}']['mean']:+.2f} ({paired[v][f'{x}_minus_{y}']['improved']}/{len(ids)})" for x, y in deltas]
        lines.append(NAMES[v]+' | '+' | '.join(cells) + ''.join(' | ' + ' '.join(f'{x:+.1f}' for x in paired[v][k]['per_task'].values()) for k in per_task_keys))
    rj = json.loads((joint_root/'pusht/joint/training.json').read_text()); jtrace = {e['step']: e for e in rj['trace']}
    rl = json.loads((lowlr_root/'pusht/predft/training.json').read_text()); ltrace = {e['step']: e for e in rl['trace']}
    train['joint'] = {k: rj[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in rj}
    train['predft_lowlr'] = {k: rl[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in rl}
    v2map = {'bisim_split': 'bisim', 'bisim_split_norho': 'bisim_norho'}
    for a in arms:
        r = json.loads((root/'pusht'/a/'training.json').read_text())
        train[a]['validation_clean_target_mse_initial_mean'] = float(np.mean(list(r['initial'].values())))
        train[a]['validation_clean_target_mse_final_mean'] = float(np.mean(list(r['final'].values())))
        cc = r['collapse_check']
        train[a]['collapse_check'] = {k: v for k, v in cc.items() if k != 'ratios'} | {'mean_ratio': {k: v['mean_ratio'] for k, v in cc['ratios'].items()},
                                                                                    'min_ratio': {k: v['min_ratio'] for k, v in cc['ratios'].items()}}
        train[a]['same_batch_stream_as_joint'] = r['batch_sha256'] == rj['batch_sha256']
        pr = r['parameters']; groups = r['objective']['optimizer']['groups']
        head = (f"{a} 训练（{pr['trainable_total']} 可训参数：预测器 LoRA {pr['predictor']['lora']} + LayerNorm {pr['predictor']['layernorm']} @ lr {groups[0]['lr']:g} + 编码器 LoRA {pr['encoder']}"
                + (f" + 投影头 {pr['bisim_projection']}" if pr['bisim_projection'] else '') + f" @ lr {groups[1]['lr']:g}；{r['steps']} 步；batch 流与 joint 相同：{train[a]['same_batch_stream_as_joint']}）：")
        if a in bisim_arms:
            r2 = json.loads((v2_root/'pusht'/v2map[a]/'training.json').read_text()); t2 = {e['step']: e for e in r2['trace']}
            train[a+'_v2'] = {k: r2[k] for k in ('trace', 'ratio_trace', 'lambda_calibration', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256', 'tail_sha256') if k in r2}
            train[a]['same_batch_stream_as_v2'] = r['batch_sha256'] == r2['batch_sha256']
            cal = r['lambda_calibration']; cal2 = r2['lambda_calibration']
            rjs = json.loads((root/'pusht/joint_split/training.json').read_text()); js = {e['step']: e for e in rjs['trace']}
            lines += ['', head,
                      f"λ 校准（第 0 步，更新前，batch 内配对）：预测损失 {cal['prediction_loss_step0']:.4f}，L_bisim {cal['bisim_loss_step0']:.4f}，原始比 {cal['raw_ratio']:.4g} → λ = {cal['lambda']:.3g}（v2 同 seed：λ = {cal2['lambda']:.3g}，L_bisim {cal2['bisim_loss_step0']:.4f}）；"
                      f"λ·L_bisim / 预测损失 = {cal['ratio_lambda_bisim_to_prediction_step0']:.3f}；VC 两项之和 / 预测损失 = {cal['ratio_vc_to_prediction_step0']:.3f}；d(h(z),h(z')) {cal['z_dist_step0']:.3f}，d_T {cal['transition_step0']:.3f}。",
                      'step | 预测损失 本臂 / joint_split / bisim v2 / joint | 同 batch 冻结预测器 | L_bisim | λ·L_bisim | λ·L_bisim/预测损失 | d(h(z),h(z\')) | γ·d_T | VC 方差 | VC 协方差 | VC/预测损失 | 相对残差 本臂 / joint_split / v2 | 干净验证预测损失 本臂 / joint_split / bisim v2 / joint | 干净验证冻结 | 验证"干扰→干净"MSE | 帧间方差比 最小(条件) | 记忆配对数']
            for e in r['trace']:
                q = jtrace.get(e['step'], {}); q2 = t2.get(e['step'], {}); qs = js.get(e['step'], {})
                fv = e['frame_variance_ratio_mean']; kmin = min(fv, key=fv.get)
                lines.append(f"{e['step']} | {e['prediction_loss']:.4f} / {nan(qs, 'prediction_loss'):.4f} / {nan(q2, 'prediction_loss'):.4f} / {nan(q, 'prediction_loss'):.4f} | {e['prediction_loss_frozen_same_batch']:.4f} | {e['bisim_loss']:.4f} | {e['lambda_bisim_loss']:.4f} | {e['ratio_lambda_bisim_to_prediction']:.3f} | "
                             f"{e['bisim_z_dist']:.4f} | {e['bisim_target']:.4f} | {e['vc_var_loss']:.4f} | {e['vc_cov_reg']:.4f} | {e['ratio_vc_to_prediction']:.3f} | {e['relative_residual']:.4f} / {nan(qs, 'relative_residual'):.4f} / {nan(q2, 'relative_residual'):.4f} | "
                             f"{e['val_clean_prediction_loss']:.4f} / {nan(qs, 'val_clean_prediction_loss'):.4f} / {nan(q2, 'val_clean_prediction_loss'):.4f} / {nan(q, 'val_clean_prediction_loss'):.4f} | {e['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f} | {e['validation_clean_target_mse_mean']:.4f} | {fv[kmin]:.3f} ({kmin}) | {e['pairs_from_memory']}")
            lines.append('每 50 步 λ·L_bisim / 预测损失（VC / 预测损失）：' + '，'.join(f"{e['step']}: {e['ratio_lambda_bisim_to_prediction']:.2f} ({e['ratio_vc_to_prediction']:.2f})" for e in r['ratio_trace']))
            lines.append('v2 同 seed 每 50 步 λ·L_bisim / 预测损失：' + '，'.join(f"{e['step']}: {e['ratio_lambda_bisim_to_prediction']:.2f}" for e in r2['ratio_trace']))
        else:
            lines += ['', head, 'step | 预测损失 本臂 / joint / predft_lowlr | 同 batch 冻结预测器 | 相对残差 本臂 / joint | 干净验证预测损失 本臂 / joint / predft_lowlr | 干净验证冻结 | 验证"干扰→干净"MSE']
            for e in r['trace']:
                q = jtrace.get(e['step'], {}); ql = ltrace.get(e['step'], {})
                lines.append(f"{e['step']} | {e['prediction_loss']:.4f} / {nan(q, 'prediction_loss'):.4f} / {nan(ql, 'prediction_loss'):.4f} | {e['prediction_loss_frozen_same_batch']:.4f} | {e['relative_residual']:.4f} / {nan(q, 'relative_residual'):.4f} | "
                             f"{e['val_clean_prediction_loss']:.4f} / {nan(q, 'val_clean_prediction_loss'):.4f} / {nan(ql, 'val_clean_prediction_loss'):.4f} | {e['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f} | {e['validation_clean_target_mse_mean']:.4f}")
        lines.append(f"{a} 塌缩检查（{c['pusht_val']} 条验证轨迹，适配特征帧间方差 / 冻结特征帧间方差，< {cc['threshold']} 标红）：" + ', '.join(f'{k} {v:.3f}' for k, v in train[a]['collapse_check']['mean_ratio'].items())
                     + ('；**标红：'+', '.join(cc['flagged_conditions'])+'**' if cc['flag_red'] else '；未标红。')
                     + f" 验证集干扰输入→干净特征 MSE 均值 {train[a]['validation_clean_target_mse_initial_mean']:.4f} → {train[a]['validation_clean_target_mse_final_mean']:.4f}（不优化此量）。")
    lines += ['', '每次 control 平均用时（秒）：'+', '.join(f'{LABELS[a]} {seconds[a]:.1f}' for a in arms)+'。',
              'PushT表格是重合度，不是成功率。预测器在适应期间处于 eval 模式（dropout 关）。',
              '仅一个训练种子（本文件）；PushT只有6个独立任务。均值提升不能替代独立复验；seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    analysis = {'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds, 'tasks': checks, 'training': train, 'lambda': lam,
                'grid': grid, 'arms_this_run': arms, 'reference_arms': ref_arms, 'extra_reference_arms': extra, 'train_conditions': c['train_conditions']}
    (root/'paired_bisim.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps(analysis, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, 4.8))
    x = np.arange(len(conditions)); width = .8/len(all_arms)
    for j, a in enumerate(all_arms):
        ax.bar(x+(j-(len(all_arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label=ENARM[a] + ('' if a in arms else ' (ref)'), color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=6, frameon=False, loc='upper right', fontsize=8)
    ax.set_title(f'PushT, 6 tasks, fp32, training seed {c["training_seed"]}: split-lr arms (this run) vs predft_lowlr, joint, bisim v2 and the visual_bench_random arms; one seed', fontsize=9)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for a in bisim_arms:
        rt = train[a]['ratio_trace']; col = COLORS[a]
        axes[0].plot([e['step'] for e in rt], [e['ratio_lambda_bisim_to_prediction'] for e in rt], marker='o', ms=3, lw=1.5, color=col, label=f'{a}  lambda*L_bisim / prediction')
        axes[0].plot([e['step'] for e in rt], [e['ratio_vc_to_prediction'] for e in rt], marker='s', ms=3, lw=1.5, ls='--', color=col, label=f'{a}  VC / prediction')
        rt2 = train[a+'_v2']['ratio_trace']
        axes[0].plot([e['step'] for e in rt2], [e['ratio_lambda_bisim_to_prediction'] for e in rt2], marker='o', ms=2, lw=1, ls=':', color=col, label=f'{v2map[a]} v2  lambda*L_bisim / prediction')
    for a in arms:
        axes[1].plot([e['step'] for e in train[a]['trace']], [e['val_clean_prediction_loss'] for e in train[a]['trace']], marker='o', ms=3, lw=1.5, color=COLORS[a], label=a)
    axes[1].plot([e['step'] for e in rj['trace']], [e['val_clean_prediction_loss'] for e in rj['trace']], marker='o', ms=3, lw=1.2, color=COLORS['joint'], label='joint (ref)')
    axes[1].plot([e['step'] for e in rl['trace']], [e['val_clean_prediction_loss'] for e in rl['trace']], marker='o', ms=3, lw=1.2, color=COLORS['predft_lowlr'], label='predft_lowlr (ref)')
    axes[1].plot([e['step'] for e in train['bisim_split_v2']['trace']], [e['val_clean_prediction_loss'] for e in train['bisim_split_v2']['trace']], marker='o', ms=3, lw=1, ls=':', color=COLORS['bisim_v2'], label='bisim v2 (ref)')
    axes[1].axhline(rj['trace'][0]['val_clean_prediction_loss_frozen_predictor_frozen_features'], color=COLORS['baseline'], lw=1, label='frozen')
    axes[0].set_xlabel('step'); axes[0].set_ylabel('loss ratio'); axes[0].set_title('split-lr bisim arms: loss ratios every 50 steps (v2 dotted)', fontsize=9)
    axes[1].set_xlabel('step'); axes[1].set_ylabel('clean validation prediction loss'); axes[1].set_yscale('log'); axes[1].set_title('clean validation prediction loss', fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=7, frameon=False)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(root/'ratio_trace.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
