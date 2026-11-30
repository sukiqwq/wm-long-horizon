"""visual_bench_bisim analysis (one training seed): bisim / bisim_norho of this run next to frozen / head / lora / e2pred of
visual_bench_random (baseline_reference) and joint of visual_bench_predft (joint_reference), same training seed, same tasks /
layouts / precision (not re-run). Tasks are compared with rswm.visual_bench_compare (definition exact, derived floats atol 1e-6).

    python scripts/analyze_visual_bench_bisim.py --config configs/experiment/visual_bench_bisim_s0.yaml --other outputs/visual_bench_bisim_s1

Writes report_zh.txt, benchmark_table.csv, paired_bisim.json, analysis.json, comparison.png into the run root. Facts only; the
pre-registered rules are applied in notes/hypotheses.md.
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
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred', 'joint': 'joint', 'bisim': 'bisim', 'bisim_norho': 'bisim_norho'}
ENARM = {'baseline': 'frozen', 'head': 'head', 'lora': 'lora', 'e2pred': 'e2pred', 'joint': 'joint', 'bisim': 'bisim', 'bisim_norho': 'bisim_norho'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100', 'joint': '#5d6d7e', 'bisim': '#c0392b', 'bisim_norho': '#e67e9f'}
REF_ARMS = ['baseline', 'head', 'lora', 'e2pred']
DELTAS = [('bisim', 'baseline'), ('bisim_norho', 'baseline'), ('bisim', 'joint'), ('bisim_norho', 'joint'), ('bisim', 'bisim_norho'),
          ('bisim', 'head'), ('bisim_norho', 'head'), ('bisim', 'e2pred'), ('bisim_norho', 'e2pred')]


def load_rows(root):
    rows = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    return {(r['id'], r['condition'], r['arm']): r for r in rows}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--other', default=None, help='root of the other seed (task identity check)')
    args = ap.parse_args()
    c, root = settings(args.config)
    checked(c, root)
    arms = c['arms']; assert arms == ['bisim', 'bisim_norho'], arms
    assert (root/'DONE').exists() and not [f for f in root.glob('FAILED*.txt') if f.stat().st_mtime > (root/'DONE').stat().st_mtime]
    reference = Path(c['baseline_reference']); joint_root = Path(c['joint_reference'])
    index, rows = load_rows(root); rindex, rrows = load_rows(reference); jindex, jrows = load_rows(joint_root)
    conditions = c['pusht_conditions']; ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)*len(arms)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    assert sorted({r['precision'] for r in rrows}) == ['fp32'] and sorted({r['precision'] for r in jrows}) == ['fp32']
    rc = json.loads((reference/'protocol.json').read_text())['settings']; jc = json.loads((joint_root/'protocol.json').read_text())['settings']
    ref_arms = [a for a in REF_ARMS if a in rc['arms']]; assert 'joint' in jc['arms']
    tasks_all = json.loads((root/'pusht/tasks.json').read_text())
    checks = {'task_ids': ids, 'task_seed': c['task_seed'], 'reference': str(reference), 'joint_reference': str(joint_root),
              'tasks_equivalent_to_reference': tasks_equivalent(tasks_all, json.loads((reference/'pusht/tasks.json').read_text())),
              'tasks_equivalent_to_joint_reference': tasks_equivalent(tasks_all, json.loads((joint_root/'pusht/tasks.json').read_text())),
              'layouts_identical_to_reference': (root/'pusht/layouts.json').read_text() == (reference/'pusht/layouts.json').read_text(),
              'layouts_identical_to_joint_reference': (root/'pusht/layouts.json').read_text() == (joint_root/'pusht/layouts.json').read_text(),
              'same_training_seed': c['training_seed'] == rc['training_seed'] == jc['training_seed'],
              'train_conditions_identical': c['train_conditions'] == rc['train_conditions'] == jc['train_conditions'],
              'same_batch_seed_lr_steps_as_joint': (c['batch_seed'], c['lr'], c['steps'], c['batch']) == (jc['batch_seed'], jc['lr'], jc['steps'], jc['batch']),
              'bisim_config': c['bisim'], 'reference_arms': ref_arms}
    assert checks['layouts_identical_to_reference'] and checks['layouts_identical_to_joint_reference'] and checks['same_training_seed'] and checks['train_conditions_identical']
    if args.other and (Path(args.other)/'pusht/tasks.json').exists():
        checks['tasks_equivalent_to_other_seed'] = tasks_equivalent(tasks_all, json.loads((Path(args.other)/'pusht/tasks.json').read_text()))
    result = json.loads((root/'results.json').read_text())['pusht']
    all_arms = ref_arms + ['joint'] + arms
    values = {v: {} for v in conditions}
    for v in conditions:
        for a in ref_arms:
            values[v][a] = np.array([100*rindex[i, v, a]['final']['coverage'] for i in ids])
        values[v]['joint'] = np.array([100*jindex[i, v, 'joint']['final']['coverage'] for i in ids])
        for a in arms:
            values[v][a] = np.array([100*index[i, v, a]['final']['coverage'] for i in ids])
            np.testing.assert_allclose(result[v][a]['mean_overlap'], values[v][a].mean(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(result[v]['baseline']['mean_overlap'], values[v]['baseline'].mean(), atol=1e-9, rtol=0)
    seconds = {a: float(np.mean([r['seconds'] for r in rows if r['arm'] == a])) for a in arms}
    lines = [f'bisimulation 臂 bisim / bisim_norho（JEPA-Bisim 训练信号；fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}）：PushT {len(ids)} 任务、{len(conditions)} 个视觉条件；'
             f'{[LABELS[a] for a in ref_arms]} 引用 {reference}，joint 引用 {joint_root}（同任务、同 layout、同训练 seed、同精度，不重跑）',
             f'本次 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。',
             f'bisim 超参：{c["bisim"]}（γ、λ、VC 目标、记忆缓冲区、比较集大小均为参考代码默认值）。', '',
             'PushT平均最终块重合度%，越高越好：',
             '条件 | '+' | '.join(LABELS[a] for a in all_arms)+' | '+' | '.join(f'{LABELS[a]}改善任务' for a in all_arms if a != 'baseline')]
    table, paired, grid = [], {}, {}
    for v in conditions:
        paired[v] = {}; grid[v] = {a: float(values[v][a].mean()) for a in all_arms}
        counts = []
        for a in all_arms:
            gain = values[v][a]-values[v]['baseline']
            paired[v][a] = {'mean': grid[v][a], 'mean_gain_vs_frozen': float(gain.mean()), 'improved': int((gain > 0).sum()), 'per_task_gain_vs_frozen': dict(zip(map(str, ids), gain.tolist()))}
            table.append({'environment': 'pusht', 'condition': v, 'arm': a, 'mean': grid[v][a], 'gain_vs_baseline': float(gain.mean()), 'improved': int((gain > 0).sum()), 'n': len(ids),
                          'precision': 'fp32', 'training_seed': c['training_seed'], 'source': 'this_run' if a in arms else (str(joint_root) if a == 'joint' else str(reference))})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        for x, y in DELTAS:
            if x in all_arms and y in all_arms:
                d = values[v][x]-values[v][y]
                paired[v][f'{x}_minus_{y}'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in all_arms)+' | '+' | '.join(counts))
    deltas = [(x, y) for x, y in DELTAS if x in all_arms and y in all_arms]
    lines += ['', '逐任务差（百分点；正 = 前者更高）：', '条件 | '+' | '.join(f'{ENARM[x]}−{ENARM[y]} 均值 (任务数>0)' for x, y in deltas)+' | 逐任务 bisim−frozen | 逐任务 bisim_norho−frozen | 逐任务 bisim−joint']
    for v in conditions:
        cells = [f"{paired[v][f'{x}_minus_{y}']['mean']:+.2f} ({paired[v][f'{x}_minus_{y}']['improved']}/{len(ids)})" for x, y in deltas]
        lines.append(NAMES[v]+' | '+' | '.join(cells)+' | '+' '.join(f'{x:+.1f}' for x in paired[v]['bisim_minus_baseline']['per_task'].values())
                     + ' | ' + ' '.join(f'{x:+.1f}' for x in paired[v]['bisim_norho_minus_baseline']['per_task'].values())
                     + ' | ' + ' '.join(f'{x:+.1f}' for x in paired[v]['bisim_minus_joint']['per_task'].values()))
    train = {}
    rj = json.loads((joint_root/'pusht/joint/training.json').read_text()); jtrace = {e['step']: e for e in rj['trace']}
    train['joint'] = {k: rj[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in rj}
    for a in arms:
        r = json.loads((root/'pusht'/a/'training.json').read_text())
        train[a] = {k: r[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'objective', 'checkpoint_sha256', 'tail_sha256') if k in r}
        train[a]['validation_clean_target_mse_initial_mean'] = float(np.mean(list(r['initial'].values())))
        train[a]['validation_clean_target_mse_final_mean'] = float(np.mean(list(r['final'].values())))
        cc = r['collapse_check']
        train[a]['collapse_check'] = {k: v for k, v in cc.items() if k != 'ratios'} | {'mean_ratio': {k: v['mean_ratio'] for k, v in cc['ratios'].items()},
                                                                                    'min_ratio': {k: v['min_ratio'] for k, v in cc['ratios'].items()}}
        train[a]['same_batch_stream_as_joint'] = r['batch_sha256'] == rj['batch_sha256']
        lines += ['', f"{a} 训练（{r['parameters']['trainable_total']} 可训参数：预测器 LoRA {r['parameters']['predictor']['lora']} + LayerNorm {r['parameters']['predictor']['layernorm']} + 编码器 LoRA {r['parameters']['encoder']}；{r['steps']} 步；"
                  f"batch 流与 joint 相同：{train[a]['same_batch_stream_as_joint']}）：",
                  'step | 预测损失 本臂 / joint | 同 batch 冻结预测器 | L_bisim（平方项） | d(z,z\') | γ·d(T,T\') | VC 方差项 | VC 协方差项 | 相对残差 本臂 / joint | 干净验证预测损失 本臂 / joint | 干净验证冻结 | 验证"干扰→干净"MSE | 帧间方差比 最小(条件) | 记忆配对数']
        for e in r['trace']:
            q = jtrace.get(e['step'], {})
            fv = e['frame_variance_ratio_mean']; kmin = min(fv, key=fv.get)
            lines.append(f"{e['step']} | {e['prediction_loss']:.4f} / {q.get('prediction_loss', float('nan')):.4f} | {e['prediction_loss_frozen_same_batch']:.4f} | {e['bisim_loss']:.4f} | {e['bisim_z_dist']:.4f} | {e['bisim_target']:.4f} | "
                         f"{e['vc_var_loss']:.4f} | {e['vc_cov_reg']:.4f} | {e['relative_residual']:.4f} / {q.get('relative_residual', float('nan')):.4f} | {e['val_clean_prediction_loss']:.4f} / {q.get('val_clean_prediction_loss', float('nan')):.4f} | "
                         f"{e['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f} | {e['validation_clean_target_mse_mean']:.4f} | {fv[kmin]:.3f} ({kmin}) | {e['pairs_from_memory']}")
        lines.append(f"{a} 塌缩检查（{c['pusht_val']} 条验证轨迹，适配特征帧间方差 / 冻结特征帧间方差，< {cc['threshold']} 标红）：" + ', '.join(f'{k} {v:.3f}' for k, v in train[a]['collapse_check']['mean_ratio'].items())
                     + ('；**标红：'+', '.join(cc['flagged_conditions'])+'**' if cc['flag_red'] else '；未标红。')
                     + f" 验证集干扰输入→干净特征 MSE 均值 {train[a]['validation_clean_target_mse_initial_mean']:.4f} → {train[a]['validation_clean_target_mse_final_mean']:.4f}（不优化此量）。")
    lines += ['', '每次 control 平均用时（秒）：'+', '.join(f'{LABELS[a]} {seconds[a]:.1f}' for a in arms)+'。',
              'PushT表格是重合度，不是成功率。预测器在适应期间处于 eval 模式（dropout 关）。',
              '仅一个训练种子（本文件）；PushT只有6个独立任务。均值提升不能替代独立复验；seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    analysis = {'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds, 'tasks': checks, 'training': train,
                'grid': grid, 'arms_this_run': arms, 'reference_arms': ref_arms, 'train_conditions': c['train_conditions']}
    (root/'paired_bisim.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps(analysis, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.4))
    x = np.arange(len(conditions)); width = .8/len(all_arms)
    for j, a in enumerate(all_arms):
        ax.bar(x+(j-(len(all_arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label=ENARM[a] + ('' if a in arms else ' (ref)'), color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=len(all_arms), frameon=False, loc='upper right', fontsize=8)
    ax.set_title(f'PushT, 6 tasks, fp32, training seed {c["training_seed"]}: bisim / bisim_norho (this run) vs joint (visual_bench_predft) and the visual_bench_random arms; one seed', fontsize=9)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
