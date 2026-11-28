"""visual_bench_bisim_v2 analysis (one training seed): the corrected bisim / bisim_norho arms (projection head, token-mean L_bisim,
calibrated lambda) next to the v1 arms (bisim_v1_reference), frozen / head / lora / e2pred of visual_bench_random (baseline_reference)
and joint of visual_bench_predft (joint_reference), same training seed, same tasks / layouts / precision (not re-run).

    python scripts/analyze_visual_bench_bisim_v2.py --config configs/experiment/visual_bench_bisim_v2_s0.yaml --other outputs/visual_bench_bisim_v2_s1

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
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred', 'joint': 'joint', 'bisim_v1': 'bisim v1', 'bisim_norho_v1': 'bisim_norho v1', 'bisim': 'bisim v2', 'bisim_norho': 'bisim_norho v2'}
ENARM = {'baseline': 'frozen', 'head': 'head', 'lora': 'lora', 'e2pred': 'e2pred', 'joint': 'joint', 'bisim_v1': 'bisim_v1', 'bisim_norho_v1': 'bisim_norho_v1', 'bisim': 'bisim_v2', 'bisim_norho': 'bisim_norho_v2'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100', 'joint': '#5d6d7e', 'bisim_v1': '#e8a0a0', 'bisim_norho_v1': '#f2c6d0', 'bisim': '#c0392b', 'bisim_norho': '#e67e9f'}
REF_ARMS = ['baseline', 'head', 'lora', 'e2pred']
DELTAS = [('bisim', 'baseline'), ('bisim_norho', 'baseline'), ('bisim', 'joint'), ('bisim_norho', 'joint'), ('bisim', 'bisim_v1'), ('bisim_norho', 'bisim_norho_v1'),
          ('bisim', 'bisim_norho'), ('bisim', 'head'), ('bisim_norho', 'head'), ('bisim', 'e2pred'), ('bisim_norho', 'e2pred')]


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
    assert int(c['bisim'].get('version', 1)) == 2, c['bisim']
    assert (root/'DONE').exists() and not [f for f in root.glob('FAILED*.txt') if f.stat().st_mtime > (root/'DONE').stat().st_mtime]
    reference = Path(c['baseline_reference']); joint_root = Path(c['joint_reference']); v1_root = Path(c['bisim_v1_reference'])
    index, rows = load_rows(root); rindex, rrows = load_rows(reference); jindex, jrows = load_rows(joint_root); v1index, v1rows = load_rows(v1_root)
    conditions = c['pusht_conditions']; ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)*len(arms)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    for rr in (rrows, jrows, v1rows):
        assert sorted({r['precision'] for r in rr}) == ['fp32']
    rc = json.loads((reference/'protocol.json').read_text())['settings']; jc = json.loads((joint_root/'protocol.json').read_text())['settings']
    v1c = json.loads((v1_root/'protocol.json').read_text())['settings']
    ref_arms = [a for a in REF_ARMS if a in rc['arms']]; assert 'joint' in jc['arms'] and v1c['arms'] == arms and int(v1c['bisim'].get('version', 1)) == 1
    tasks_all = json.loads((root/'pusht/tasks.json').read_text())
    checks = {'task_ids': ids, 'task_seed': c['task_seed'], 'reference': str(reference), 'joint_reference': str(joint_root), 'bisim_v1_reference': str(v1_root),
              'tasks_equivalent_to_reference': tasks_equivalent(tasks_all, json.loads((reference/'pusht/tasks.json').read_text())),
              'tasks_equivalent_to_joint_reference': tasks_equivalent(tasks_all, json.loads((joint_root/'pusht/tasks.json').read_text())),
              'tasks_equivalent_to_v1_reference': tasks_equivalent(tasks_all, json.loads((v1_root/'pusht/tasks.json').read_text())),
              'layouts_identical_to_reference': (root/'pusht/layouts.json').read_text() == (reference/'pusht/layouts.json').read_text(),
              'layouts_identical_to_joint_reference': (root/'pusht/layouts.json').read_text() == (joint_root/'pusht/layouts.json').read_text(),
              'layouts_identical_to_v1_reference': (root/'pusht/layouts.json').read_text() == (v1_root/'pusht/layouts.json').read_text(),
              'same_training_seed': c['training_seed'] == rc['training_seed'] == jc['training_seed'] == v1c['training_seed'],
              'train_conditions_identical': c['train_conditions'] == rc['train_conditions'] == jc['train_conditions'] == v1c['train_conditions'],
              'same_batch_seed_lr_steps_as_joint': (c['batch_seed'], c['lr'], c['steps'], c['batch']) == (jc['batch_seed'], jc['lr'], jc['steps'], jc['batch']),
              'same_batch_seed_lr_steps_as_v1': (c['batch_seed'], c['lr'], c['steps'], c['batch']) == (v1c['batch_seed'], v1c['lr'], v1c['steps'], v1c['batch']),
              'bisim_config': c['bisim'], 'bisim_v1_config': v1c['bisim'], 'reference_arms': ref_arms}
    assert all(checks[k] for k in checks if k.startswith(('layouts_identical', 'same_', 'train_conditions')))
    if args.other and (Path(args.other)/'pusht/tasks.json').exists():
        checks['tasks_equivalent_to_other_seed'] = tasks_equivalent(tasks_all, json.loads((Path(args.other)/'pusht/tasks.json').read_text()))
    result = json.loads((root/'results.json').read_text())['pusht']
    v1_arms = ['bisim_v1', 'bisim_norho_v1']
    all_arms = ref_arms + ['joint'] + v1_arms + arms
    values = {v: {} for v in conditions}
    for v in conditions:
        for a in ref_arms:
            values[v][a] = np.array([100*rindex[i, v, a]['final']['coverage'] for i in ids])
        values[v]['joint'] = np.array([100*jindex[i, v, 'joint']['final']['coverage'] for i in ids])
        for a in arms:
            values[v][a+'_v1'] = np.array([100*v1index[i, v, a]['final']['coverage'] for i in ids])
            values[v][a] = np.array([100*index[i, v, a]['final']['coverage'] for i in ids])
            np.testing.assert_allclose(result[v][a]['mean_overlap'], values[v][a].mean(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(result[v]['baseline']['mean_overlap'], values[v]['baseline'].mean(), atol=1e-9, rtol=0)
    seconds = {a: float(np.mean([r['seconds'] for r in rows if r['arm'] == a])) for a in arms}
    train = {}
    for a in arms:
        r = json.loads((root/'pusht'/a/'training.json').read_text())
        train[a] = {k: r[k] for k in ('trace', 'ratio_trace', 'lambda_calibration', 'steps', 'parameters', 'batch_sha256', 'objective', 'checkpoint_sha256', 'tail_sha256', 'bisim_proj_sha256') if k in r}
    lam = {a: train[a]['lambda_calibration']['lambda'] for a in arms}
    lines = [f'bisimulation 臂 v2 bisim / bisim_norho（JEPA-Bisim 训练信号，修正版：投影头 Linear(384,{c["bisim"]["proj_dim"]})+LayerNorm、距离只在投影输出上、L_bisim 对 batch 与 patch 取均值、λ 第 0 步校准；fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}）：PushT {len(ids)} 任务、{len(conditions)} 个视觉条件；'
             f'{[LABELS[a] for a in ref_arms]} 引用 {reference}，joint 引用 {joint_root}，v1 两臂引用 {v1_root}（同任务、同 layout、同训练 seed、同精度，不重跑）',
             f'本次 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。',
             f'bisim v2 超参：{c["bisim"]}；校准得到 λ = ' + ', '.join(f'{a} {lam[a]:.3g}' for a in arms) + '（规则：第 1 步 batch 上更新前 预测损失 / L_bisim，取 2 位有效数字；batch 内配对）。', '',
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
                          'precision': 'fp32', 'training_seed': c['training_seed'], 'source': 'this_run' if a in arms else (str(joint_root) if a == 'joint' else (str(v1_root) if a in v1_arms else str(reference)))})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        for x, y in DELTAS:
            if x in all_arms and y in all_arms:
                d = values[v][x]-values[v][y]
                paired[v][f'{x}_minus_{y}'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in all_arms)+' | '+' | '.join(counts))
    deltas = [(x, y) for x, y in DELTAS if x in all_arms and y in all_arms]
    lines += ['', '逐任务差（百分点；正 = 前者更高）：', '条件 | '+' | '.join(f'{ENARM[x]}−{ENARM[y]} 均值 (任务数>0)' for x, y in deltas)+' | 逐任务 bisim_v2−frozen | 逐任务 bisim_norho_v2−frozen | 逐任务 bisim_v2−joint | 逐任务 bisim_v2−bisim_v1']
    for v in conditions:
        cells = [f"{paired[v][f'{x}_minus_{y}']['mean']:+.2f} ({paired[v][f'{x}_minus_{y}']['improved']}/{len(ids)})" for x, y in deltas]
        lines.append(NAMES[v]+' | '+' | '.join(cells) + ''.join(' | ' + ' '.join(f'{x:+.1f}' for x in paired[v][k]['per_task'].values())
                                                               for k in ('bisim_minus_baseline', 'bisim_norho_minus_baseline', 'bisim_minus_joint', 'bisim_minus_bisim_v1')))
    rj = json.loads((joint_root/'pusht/joint/training.json').read_text()); jtrace = {e['step']: e for e in rj['trace']}
    train['joint'] = {k: rj[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in rj}
    for a in arms:
        r = json.loads((root/'pusht'/a/'training.json').read_text()); r1 = json.loads((v1_root/'pusht'/a/'training.json').read_text())
        t1 = {e['step']: e for e in r1['trace']}
        train[a+'_v1'] = {k: r1[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256', 'tail_sha256') if k in r1}
        train[a]['validation_clean_target_mse_initial_mean'] = float(np.mean(list(r['initial'].values())))
        train[a]['validation_clean_target_mse_final_mean'] = float(np.mean(list(r['final'].values())))
        cc = r['collapse_check']
        train[a]['collapse_check'] = {k: v for k, v in cc.items() if k != 'ratios'} | {'mean_ratio': {k: v['mean_ratio'] for k, v in cc['ratios'].items()},
                                                                                    'min_ratio': {k: v['min_ratio'] for k, v in cc['ratios'].items()}}
        train[a]['same_batch_stream_as_joint'] = r['batch_sha256'] == rj['batch_sha256']; train[a]['same_batch_stream_as_v1'] = r['batch_sha256'] == r1['batch_sha256']
        cal = r['lambda_calibration']; pr = r['parameters']
        lines += ['', f"{a} v2 训练（{pr['trainable_total']} 可训参数：预测器 LoRA {pr['predictor']['lora']} + LayerNorm {pr['predictor']['layernorm']} + 编码器 LoRA {pr['encoder']} + 投影头 {pr['bisim_projection']}；{r['steps']} 步；"
                  f"batch 流与 joint / v1 相同：{train[a]['same_batch_stream_as_joint']} / {train[a]['same_batch_stream_as_v1']}）：",
                  f"λ 校准（第 0 步，更新前，batch 内配对）：预测损失 {cal['prediction_loss_step0']:.4f}，L_bisim {cal['bisim_loss_step0']:.4f}，原始比 {cal['raw_ratio']:.4g} → λ = {cal['lambda']:.3g}，"
                  f"λ·L_bisim / 预测损失 = {cal['ratio_lambda_bisim_to_prediction_step0']:.3f}；VC 两项之和 / 预测损失 = {cal['ratio_vc_to_prediction_step0']:.3f}（VC 方差 {cal['vc_var_step0']:.4f}、协方差 {cal['vc_cov_step0']:.4f}）；d(h(z),h(z')) {cal['z_dist_step0']:.3f}，d_T {cal['transition_step0']:.3f}。",
                  'step | 预测损失 v2 / v1 / joint | 同 batch 冻结预测器 | L_bisim v2（token 均值） | λ·L_bisim | λ·L_bisim/预测损失 | d(h(z),h(z\')) | γ·d_T | VC 方差 | VC 协方差 | VC/预测损失 | 相对残差 v2 / v1 / joint | 干净验证预测损失 v2 / v1 / joint | 干净验证冻结 | 验证"干扰→干净"MSE | 帧间方差比 最小(条件) | 记忆配对数']
        for e in r['trace']:
            q = jtrace.get(e['step'], {}); q1 = t1.get(e['step'], {})
            fv = e['frame_variance_ratio_mean']; kmin = min(fv, key=fv.get)
            lines.append(f"{e['step']} | {e['prediction_loss']:.4f} / {q1.get('prediction_loss', float('nan')):.4f} / {q.get('prediction_loss', float('nan')):.4f} | {e['prediction_loss_frozen_same_batch']:.4f} | {e['bisim_loss']:.4f} | {e['lambda_bisim_loss']:.4f} | {e['ratio_lambda_bisim_to_prediction']:.3f} | "
                         f"{e['bisim_z_dist']:.4f} | {e['bisim_target']:.4f} | {e['vc_var_loss']:.4f} | {e['vc_cov_reg']:.4f} | {e['ratio_vc_to_prediction']:.3f} | {e['relative_residual']:.4f} / {q1.get('relative_residual', float('nan')):.4f} / {q.get('relative_residual', float('nan')):.4f} | "
                         f"{e['val_clean_prediction_loss']:.4f} / {q1.get('val_clean_prediction_loss', float('nan')):.4f} / {q.get('val_clean_prediction_loss', float('nan')):.4f} | {e['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f} | {e['validation_clean_target_mse_mean']:.4f} | {fv[kmin]:.3f} ({kmin}) | {e['pairs_from_memory']}")
        lines.append('每 50 步 λ·L_bisim / 预测损失（VC / 预测损失）：' + '，'.join(f"{e['step']}: {e['ratio_lambda_bisim_to_prediction']:.2f} ({e['ratio_vc_to_prediction']:.2f})" for e in r['ratio_trace']))
        lines.append(f"{a} v2 塌缩检查（{c['pusht_val']} 条验证轨迹，适配特征帧间方差 / 冻结特征帧间方差，< {cc['threshold']} 标红）：" + ', '.join(f'{k} {v:.3f}' for k, v in train[a]['collapse_check']['mean_ratio'].items())
                     + ('；**标红：'+', '.join(cc['flagged_conditions'])+'**' if cc['flag_red'] else '；未标红。')
                     + f" 验证集干扰输入→干净特征 MSE 均值 {train[a]['validation_clean_target_mse_initial_mean']:.4f} → {train[a]['validation_clean_target_mse_final_mean']:.4f}（不优化此量）。")
    lines += ['', '每次 control 平均用时（秒）：'+', '.join(f'{LABELS[a]} {seconds[a]:.1f}' for a in arms)+'。',
              'PushT表格是重合度，不是成功率。预测器在适应期间处于 eval 模式（dropout 关）。',
              '仅一个训练种子（本文件）；PushT只有6个独立任务。均值提升不能替代独立复验；seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    analysis = {'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds, 'tasks': checks, 'training': train, 'lambda': lam,
                'grid': grid, 'arms_this_run': arms, 'reference_arms': ref_arms, 'v1_arms': v1_arms, 'train_conditions': c['train_conditions']}
    (root/'paired_bisim.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps(analysis, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 4.6))
    x = np.arange(len(conditions)); width = .8/len(all_arms)
    for j, a in enumerate(all_arms):
        ax.bar(x+(j-(len(all_arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label=ENARM[a] + ('' if a in arms else ' (ref)'), color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=5, frameon=False, loc='upper right', fontsize=8)
    ax.set_title(f'PushT, 6 tasks, fp32, training seed {c["training_seed"]}: bisim v2 (this run) vs bisim v1, joint and the visual_bench_random arms; one seed', fontsize=9)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, col in zip(arms, ('#c0392b', '#e67e9f')):
        rt = train[a]['ratio_trace']
        axes[0].plot([e['step'] for e in rt], [e['ratio_lambda_bisim_to_prediction'] for e in rt], marker='o', ms=3, lw=1.5, color=col, label=f'{ENARM[a]}  lambda*L_bisim / prediction')
        axes[0].plot([e['step'] for e in rt], [e['ratio_vc_to_prediction'] for e in rt], marker='s', ms=3, lw=1.5, ls='--', color=col, label=f'{ENARM[a]}  VC / prediction')
        axes[1].plot([e['step'] for e in train[a]['trace']], [e['val_clean_prediction_loss'] for e in train[a]['trace']], marker='o', ms=3, lw=1.5, color=col, label=f'{ENARM[a]} (v2)')
        axes[1].plot([e['step'] for e in train[a+'_v1']['trace']], [e['val_clean_prediction_loss'] for e in train[a+'_v1']['trace']], marker='o', ms=3, lw=1, ls=':', color=col, label=f'{a} v1')
    axes[1].plot([e['step'] for e in rj['trace']], [e['val_clean_prediction_loss'] for e in rj['trace']], marker='o', ms=3, lw=1.5, color='#5d6d7e', label='joint')
    axes[1].axhline(rj['trace'][0]['val_clean_prediction_loss_frozen_predictor_frozen_features'], color='#2a78d6', lw=1, label='frozen')
    axes[0].set_xlabel('step'); axes[0].set_ylabel('loss ratio'); axes[0].set_title('bisim v2: loss ratios every 50 steps', fontsize=9)
    axes[1].set_xlabel('step'); axes[1].set_ylabel('clean validation prediction loss'); axes[1].set_yscale('log'); axes[1].set_title('clean validation prediction loss: v2 vs v1 vs joint', fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=7, frameon=False)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(root/'ratio_trace.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
