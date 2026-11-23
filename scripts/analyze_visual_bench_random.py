"""Per-seed analysis of a visual_bench_random run (visual_bench_e2 + the random_t condition in training and evaluation).

Derived from scripts/analyze_visual_bench_e2.py; the side-by-side reference is the visual_bench_e2 run of the SAME training
seed (same tasks, layouts, planner, precision and adapter recipe; the only difference is the training mix, which now contains
random_t as a sixth condition with the same share as the others).

Writes into the run root: report_zh.txt (same layout as the teammate's pilot report, plus the e2pred column and the
visual_bench_e2 numbers of the same seed side by side), benchmark_table.csv, paired_e2pred.json (per-task e2pred - frozen and
e2pred - lora), analysis.json (task/layout identity checks, training diagnostics, collapse check), comparison.png.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rswm.visual_bench import settings, checked
from rswm.pusht_hard_tasks import generate

NAMES = {'clean': '干净', 'static_t': '静态T遮挡', 'moving_t': '移动T遮挡', 'clutter': '相似物干扰',
         'texture': '背景纹理', 'blur': '模糊', 'composed': '组合干扰（训练未见组合）', 'random_t': '随机游走T遮挡'}
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred'}
EN = {'clean': 'Clean', 'static_t': 'Static T', 'moving_t': 'Moving T', 'clutter': 'Clutter', 'texture': 'Texture', 'blur': 'Blur', 'composed': 'Composed', 'random_t': 'Random-walk T'}
ENARM = {'baseline': 'frozen', 'head': 'head', 'lora': 'lora', 'e2pred': 'e2pred'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100'}  # dataviz reference palette, slots 1-4


def load_rows(root):
    rows = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    return {(r['id'], r['condition'], r['arm']): r for r in rows}, rows


def task_checks(c, root, reference, other):
    tasks = json.loads((root/'pusht/tasks.json').read_text())['tasks']
    ids = [t['id'] for t in tasks]
    out = {'task_ids': ids, 'task_seed': c['task_seed']}
    # The teammate committed only results.json / paired_audit.json (no tasks.json): compare the task ids used there.
    ref_ids = None
    pa = reference/'paired_audit.json'
    if pa.exists():
        p = json.loads(pa.read_text())
        ref_ids = sorted({int(i) for v in p['pusht'].values() for a in v.values() for i in a['per_task_gain']})
        out['teammate_task_ids'] = ref_ids
        out['task_ids_match_teammate'] = sorted(ids) == ref_ids
    # Initial / goal states of the teammate's run are not in his committed files; the generator is deterministic in
    # task_seed, so regenerate and compare our saved tasks against a fresh generation (same seed) instead.
    fresh = generate(c['task_seed'], c['tasks_per_stratum'])['tasks']
    out['regenerated_tasks_identical'] = all(f['id'] == t['id'] and f['initial_state'] == t['initial_state'] and
                                             f['goal_state'] == t['goal_state'] and f['history_state'] == t['history_state']
                                             for f, t in zip(fresh, tasks))
    if (reference/'pusht/tasks.json').exists():
        rt = json.loads((reference/'pusht/tasks.json').read_text())['tasks']
        out['tasks_identical_to_reference'] = rt == tasks
        rl = json.loads((reference/'pusht/layouts.json').read_text()); ol = json.loads((root/'pusht/layouts.json').read_text())
        out['layouts_identical_to_reference_except_walk_seed'] = {k: {kk: vv for kk, vv in v.items() if kk != 'walk_seed'} for k, v in ol.items()} == rl
    if other is not None and (other/'pusht/tasks.json').exists():
        ot = json.loads((other/'pusht/tasks.json').read_text())['tasks']
        out['tasks_identical_to_other_seed'] = ot == tasks
        out['layouts_identical_to_other_seed'] = (other/'pusht/layouts.json').read_text() == (root/'pusht/layouts.json').read_text()
    return out


def training_summary(root, arms):
    out = {}
    for arm in arms:
        f = root/'pusht'/arm/'training.json'
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        s = {'batch_sha256': r['batch_sha256'], 'parameters': r['parameters'], 'steps': r['steps'],
             'validation_clean_target_mse_initial_mean': float(np.mean(list(r['initial'].values()))),
             'validation_clean_target_mse_final_mean': float(np.mean(list(r['final'].values()))),
             'validation_initial': r['initial'], 'validation_final': r['final']}
        if arm == 'e2pred':
            s['trace'] = r['trace']
            s['collapse_check'] = {k: v for k, v in r['collapse_check'].items() if k != 'ratios'} | {
                'mean_ratio': {k: v['mean_ratio'] for k, v in r['collapse_check']['ratios'].items()},
                'min_ratio': {k: v['min_ratio'] for k, v in r['collapse_check']['ratios'].items()}}
            s['objective'] = r['objective']
        out[arm] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--reference', default=None, help='visual_bench_e2 run of the same training seed (default outputs/visual_bench_e2_s<seed>)')
    ap.add_argument('--other', default=None, help='root of the other seed (task identity check)')
    args = ap.parse_args()
    c, root = settings(args.config)
    checked(c, root)
    assert (root/'DONE').exists() and not list(root.glob('FAILED*.txt'))
    reference = Path(args.reference or f'outputs/visual_bench_e2_s{c["training_seed"]}')
    ref = json.loads((reference/'results.json').read_text())['pusht'] if (reference/'results.json').exists() else {}
    index, rows = load_rows(root)
    arms, conditions = c['arms'], c['pusht_conditions']
    ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)*len(arms)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    result = json.loads((root/'results.json').read_text())['pusht']
    seconds = {a: float(np.mean([r['seconds'] for r in rows if r['arm'] == a])) for a in arms}
    cols = ' | '.join(LABELS[a] for a in arms)
    lines = [f'视觉干扰适配 + random_t 条件（fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}）：PushT {len(ids)} 任务、{len(conditions)} 个视觉条件、{len(arms)} 臂',
             f'全部 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。',
             '这是自建小规模测试套件；同一环境的多种视觉条件不是多个独立任务环境。Wall 本次未跑。', '',
             'PushT平均最终块重合度%，越高越好（训练混合含 random_t 的重训适配器）：',
             '条件 | '+cols+' | '+' | '.join(f'{LABELS[a]}改善任务' for a in arms if a != 'baseline')]
    table, paired, grid = [], {}, {}
    for v in conditions:
        values = {a: np.array([100*index[i, v, a]['final']['coverage'] for i in ids]) for a in arms}
        paired[v] = {}; grid[v] = {}
        counts = []
        for a in arms:
            gain = values[a]-values['baseline']
            np.testing.assert_allclose(result[v][a]['mean_overlap'], values[a].mean(), atol=1e-9, rtol=0)
            paired[v][a] = {'mean': float(values[a].mean()), 'mean_gain_vs_frozen': float(gain.mean()), 'improved': int((gain > 0).sum()),
                            'per_task_gain_vs_frozen': dict(zip(map(str, ids), gain.tolist()))}
            grid[v][a] = float(values[a].mean())
            table.append({'environment': 'pusht', 'condition': v, 'arm': a, 'mean': float(values[a].mean()), 'gain_vs_baseline': float(gain.mean()),
                          'improved': int((gain > 0).sum()), 'n': len(ids), 'precision': 'fp32', 'training_seed': c['training_seed'],
                          'e2_same_seed_mean': ref.get(v, {}).get(a, {}).get('mean_overlap')})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        if 'e2pred' in arms and 'lora' in arms:
            d = values['e2pred']-values['lora']
            paired[v]['e2pred_minus_lora'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{values[a].mean():.2f}' for a in arms)+' | '+' | '.join(counts))
    if ref:
        lines += ['', f'对照：visual_bench_e2 同一训练 seed（{reference}）的同一指标；任务、layout、规划器、精度、适配器结构和训练步数都相同，',
                  '唯一差异来源是训练混合（本次多了 random_t，六种条件等比例；e2 为五种）。random_t 列 e2 没有。',
                  '条件 | '+' | '.join(f'{LABELS[a]} 本次' for a in arms)+' | '+' | '.join(f'{LABELS[a]} e2' for a in arms)+' | '+' | '.join(f'{LABELS[a]} 本次−e2' for a in arms)]
        sidebyside = {}
        for v in conditions:
            if v in ref:
                sidebyside[v] = {a: {'random': grid[v][a], 'e2': ref[v][a]['mean_overlap'], 'diff': grid[v][a]-ref[v][a]['mean_overlap']} for a in arms if a in ref[v]}
                lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in arms)+' | '+' | '.join(f'{ref[v][a]["mean_overlap"]:.2f}' for a in arms)+' | '+' | '.join(f'{grid[v][a]-ref[v][a]["mean_overlap"]:+.2f}' for a in arms))
    else:
        sidebyside = {}
    if 'e2pred' in arms:
        lines += ['', 'e2pred 逐任务差（百分点；正 = e2pred 更高）：', '条件 | e2pred−frozen 均值 | 任务数(e2pred>frozen) | e2pred−lora 均值 | 任务数(e2pred>lora) | 逐任务 e2pred−frozen | 逐任务 e2pred−lora']
        for v in conditions:
            pf, pl = paired[v]['e2pred'], paired[v]['e2pred_minus_lora']
            lines.append(f"{NAMES[v]} | {pf['mean_gain_vs_frozen']:+.2f} | {pf['improved']}/{len(ids)} | {pl['mean']:+.2f} | {pl['improved']}/{len(ids)} | "
                         + ' '.join(f'{x:+.1f}' for x in pf['per_task_gain_vs_frozen'].values())+' | '+' '.join(f'{x:+.1f}' for x in pl['per_task'].values()))
    train = training_summary(root, [a for a in arms if a != 'baseline'])
    if 'e2pred' in train:
        t = train['e2pred']; last = t['trace'][-1]
        cc = t['collapse_check']
        lines += ['', f"e2pred 训练：最后一次记录(step {last['step']}) 预测损失 {last['prediction_loss']:.4f}（同 batch 冻结特征 {last['prediction_loss_frozen_same_batch']:.4f}），"
                  f"相对残差 {last['relative_residual']:.4f}，残差惩罚 {last['residual_penalty']:.5f}；验证集干扰输入→干净特征 MSE 均值 "
                  f"{t['validation_clean_target_mse_initial_mean']:.4f} → {t['validation_clean_target_mse_final_mean']:.4f}（e2pred 不优化这个量）。",
                  f"塌缩检查（{c['pusht_val']} 条验证轨迹，适配特征帧间方差 / 冻结特征帧间方差，< {cc['threshold']} 标红）：" + ', '.join(f'{k} {v:.3f}' for k, v in cc['mean_ratio'].items())
                  + ('；**标红：'+', '.join(cc['flagged_conditions'])+'**' if cc['flag_red'] else '；未标红。')]
        for a in ('head', 'lora'):
            if a in train:
                lines.append(f"{LABELS[a]} 验证集干扰输入→干净特征 MSE 均值 {train[a]['validation_clean_target_mse_initial_mean']:.4f} → {train[a]['validation_clean_target_mse_final_mean']:.4f}。")
    lines += ['', '每次 control 平均用时（秒）：'+', '.join(f'{LABELS[a]} {seconds[a]:.1f}' for a in arms)+'。',
              'PushT表格是重合度，不是成功率。位姿容差成功与>=95%重合度成功分别保存在results.json。',
              '干扰在训练时分别出现，组合干扰未一起出现；移动遮挡（正弦）未进训练，随机游走遮挡进了训练（单帧例子按其帧序号取游走位置，e2pred 的 4 帧窗口沿同一游走）。',
              '视觉变化不保证更难，应比较同模型的干净/干扰结果；未增加难度的条件也完整保留。',
              '仅一个训练种子（本文件）；PushT只有6个独立任务。均值提升不能替代独立复验；seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    other = Path(args.other) if args.other else None
    analysis = {'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds,
                'tasks': task_checks(c, root, reference, other), 'training': train, 'grid': grid, 'side_by_side_e2': sidebyside,
                'train_conditions': c['train_conditions'], 'reference': str(reference)}
    (root/'paired_e2pred.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps(analysis, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(conditions)); width = .8/len(arms)
    for j, a in enumerate(arms):
        ax.bar(x+(j-(len(arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label=ENARM[a], color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=len(arms), frameon=False, loc='upper right')
    ax.set_title(f'PushT, 6 tasks, fp32 planning, training mix with random_t, training seed {c["training_seed"]}; higher is better (one seed, no error bars)', fontsize=10)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
