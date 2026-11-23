"""visual_bench_random_mild analysis (one training seed): five re-trained arms (frozen, head, lora, e2pred, predft) on clean and
random_t_mild. Writes report_zh.txt, benchmark_table.csv, paired_mild.json, analysis.json, comparison.png (facts only).

    python scripts/analyze_visual_bench_random_mild.py --config configs/experiment/visual_bench_random_mild_s0.yaml --other outputs/visual_bench_random_mild_s1
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rswm.visual_bench import settings, checked

NAMES = {'clean': '干净', 'random_t_mild': '随机游走T遮挡（σ 减半）', 'random_t': '随机游走T遮挡'}
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred', 'predft': 'predft'}
EN = {'clean': 'Clean', 'random_t_mild': 'Random-walk T (sigma/2)', 'random_t': 'Random-walk T'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100', 'predft': '#9b4dca'}
DELTAS = [('head', 'baseline'), ('lora', 'baseline'), ('e2pred', 'baseline'), ('predft', 'baseline'), ('e2pred', 'lora'), ('predft', 'lora')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True); ap.add_argument('--other', default=None)
    args = ap.parse_args()
    c, root = settings(args.config)
    checked(c, root)
    assert (root/'DONE').exists() and not list(root.glob('FAILED*.txt'))
    rows = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    index = {(r['id'], r['condition'], r['arm']): r for r in rows}
    arms, conditions = c['arms'], c['pusht_conditions']
    ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)*len(arms)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    result = json.loads((root/'results.json').read_text())['pusht']
    deltas = [(x, y) for x, y in DELTAS if x in arms and y in arms]
    tasks = json.loads((root/'pusht/tasks.json').read_text())['tasks']
    checks = {'task_ids': ids, 'task_seed': c['task_seed']}
    for name, p in [('reference_random', Path(f'outputs/visual_bench_random_s{c["training_seed"]}')), ('other_seed', Path(args.other) if args.other else None)]:
        if p is not None and (p/'pusht/tasks.json').exists():
            checks[f'tasks_identical_to_{name}'] = json.loads((p/'pusht/tasks.json').read_text())['tasks'] == tasks
            checks[f'layouts_identical_to_{name}'] = (p/'pusht/layouts.json').read_text() == (root/'pusht/layouts.json').read_text()
    seconds = {a: float(np.mean([r['seconds'] for r in rows if r['arm'] == a])) for a in arms}
    walk = json.loads((root/'pusht/random_t_preview/walk.json').read_text()) if (root/'pusht/random_t_preview/walk.json').exists() else {}
    lines = [f'可修版 random_t（random_t_mild = σ 减半；fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}，{c["steps"]} 步）：PushT {len(ids)} 任务、{len(conditions)} 个条件、{len(arms)} 臂',
             f'全部 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。',
             ('预览 episode 的 σ（px/步）：' + ', '.join(f"{k} {v['sigma_px_per_step']:.2f}（scale {v['sigma_scale']}）" for k, v in walk.items())) if walk else '', '',
             'PushT平均最终块重合度%，越高越好：',
             '条件 | '+' | '.join(LABELS[a] for a in arms)+' | '+' | '.join(f'{LABELS[a]}改善任务' for a in arms if a != 'baseline')]
    table, paired, grid = [], {}, {}
    for v in conditions:
        values = {a: np.array([100*index[i, v, a]['final']['coverage'] for i in ids]) for a in arms}
        paired[v] = {}; grid[v] = {a: float(values[a].mean()) for a in arms}
        counts = []
        for a in arms:
            gain = values[a]-values['baseline']
            np.testing.assert_allclose(result[v][a]['mean_overlap'], values[a].mean(), atol=1e-9, rtol=0)
            paired[v][a] = {'mean': grid[v][a], 'mean_gain_vs_frozen': float(gain.mean()), 'improved': int((gain > 0).sum()), 'per_task_gain_vs_frozen': dict(zip(map(str, ids), gain.tolist()))}
            table.append({'environment': 'pusht', 'condition': v, 'arm': a, 'mean': grid[v][a], 'gain_vs_baseline': float(gain.mean()), 'improved': int((gain > 0).sum()), 'n': len(ids), 'precision': 'fp32', 'training_seed': c['training_seed']})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        for x, y in deltas:
            d = values[x]-values[y]
            paired[v][f'{x}_minus_{y}'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in arms)+' | '+' | '.join(counts))
    lines += ['', '逐任务差（百分点；正 = 前者更高）：', '条件 | '+' | '.join(f'{x}−{y if y != "baseline" else "frozen"} 均值 (任务数>0) | 逐任务' for x, y in deltas)]
    for v in conditions:
        lines.append(NAMES[v]+' | '+' | '.join(f"{paired[v][f'{x}_minus_{y}']['mean']:+.2f} ({paired[v][f'{x}_minus_{y}']['improved']}/{len(ids)}) | " + ' '.join(f'{t:+.1f}' for t in paired[v][f'{x}_minus_{y}']['per_task'].values()) for x, y in deltas))
    train = {}
    for a in arms:
        f = root/'pusht'/a/'training.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        train[a] = {k: r[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in r}
        train[a]['validation_clean_target_mse_initial_mean'] = float(np.mean(list(r['initial'].values())))
        train[a]['validation_clean_target_mse_final_mean'] = float(np.mean(list(r['final'].values())))
        if 'collapse_check' in r:
            cc = r['collapse_check']; train[a]['collapse_check'] = {k: v for k, v in cc.items() if k != 'ratios'} | {'mean_ratio': {k: v['mean_ratio'] for k, v in cc['ratios'].items()}}
    lines.append('')
    for a in ('head', 'lora'):
        if a in train:
            lines.append(f"{LABELS[a]} 验证集干扰输入→干净特征 MSE 均值 {train[a]['validation_clean_target_mse_initial_mean']:.4f} → {train[a]['validation_clean_target_mse_final_mean']:.4f}；最后训练损失 {train[a]['trace'][-1]['loss']:.4f}（step {train[a]['trace'][-1]['step']}）。")
    if 'e2pred' in train:
        t = train['e2pred']['trace'][-1]; cc = train['e2pred']['collapse_check']
        lines.append(f"e2pred 训练：step {t['step']} 预测损失 {t['prediction_loss']:.4f}（同 batch 冻结特征 {t['prediction_loss_frozen_same_batch']:.4f}），相对残差 {t['relative_residual']:.4f}；验证集干扰输入→干净特征 MSE 均值 "
                     f"{train['e2pred']['validation_clean_target_mse_initial_mean']:.4f} → {train['e2pred']['validation_clean_target_mse_final_mean']:.4f}；塌缩检查 " + ', '.join(f'{k} {v:.3f}' for k, v in cc['mean_ratio'].items()) + ('；**标红**' if cc['flag_red'] else '；未标红。'))
    if 'predft' in train:
        t = train['predft']['trace'][-1]
        lines.append(f"predft 训练：step {t['step']} 预测损失 {t['prediction_loss']:.4f}（同 batch 冻结预测器 {t['prediction_loss_frozen_same_batch']:.4f}），干净验证预测损失 {t['val_clean_prediction_loss']:.4f}（冻结预测器 {t['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f}）；可训参数 {train['predft']['parameters']['trainable_total']}。")
    lines += ['', '每次 control 平均用时（秒）：'+', '.join(f'{LABELS[a]} {seconds[a]:.1f}' for a in arms)+'。',
              'PushT表格是重合度，不是成功率。仅一个训练种子（本文件）；PushT只有6个独立任务。seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    (root/'paired_mild.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps({'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds,
                                                  'tasks': checks, 'training': train, 'grid': grid, 'walk_preview': walk, 'steps': c['steps'], 'train_conditions': c['train_conditions']}, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(conditions)); width = .8/len(arms)
    for j, a in enumerate(arms):
        ax.bar(x+(j-(len(arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label='frozen' if a == 'baseline' else a, color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions]); ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=len(arms), frameon=False, loc='upper right', fontsize=8)
    ax.set_title(f'PushT, 6 tasks, fp32, clean + random_t_mild mix, {c["steps"]} steps, training seed {c["training_seed"]} (one seed, no error bars)', fontsize=10)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
