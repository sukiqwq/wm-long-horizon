"""visual_bench_predft_lowlr analysis (one training seed): the diagnostic arm predft_lowlr (predft with lr 3e-5, 100 steps; arm
name `predft` in the run) next to frozen / head / lora / e2pred of visual_bench_random (baseline_reference) and the predft of
visual_bench_predft (lr 3e-4, 400 steps) with the same training seed. Tasks are compared with rswm.visual_bench_compare.

    python scripts/analyze_visual_bench_predft_lowlr.py --config configs/experiment/visual_bench_predft_lowlr_s0.yaml \
        --predft outputs/visual_bench_predft_s0 --other outputs/visual_bench_predft_lowlr_s1

Writes report_zh.txt, benchmark_table.csv, paired_lowlr.json, analysis.json, comparison.png into the run root. Facts only.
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
LABELS = {'baseline': '冻结基线', 'head': '小适配头', 'lora': 'LoRA', 'e2pred': 'e2pred', 'predft': 'predft', 'predft_lowlr': 'predft_lowlr'}
ENARM = {'baseline': 'frozen', 'head': 'head', 'lora': 'lora', 'e2pred': 'e2pred', 'predft': 'predft', 'predft_lowlr': 'predft_lowlr'}
COLORS = {'baseline': '#2a78d6', 'head': '#eb6834', 'lora': '#1baf7a', 'e2pred': '#eda100', 'predft': '#9b4dca', 'predft_lowlr': '#c0392b'}
REF_ARMS = ['baseline', 'head', 'lora', 'e2pred']
DELTAS = [('predft_lowlr', 'baseline'), ('predft_lowlr', 'predft'), ('predft', 'baseline'), ('predft_lowlr', 'head'), ('predft_lowlr', 'lora'), ('predft_lowlr', 'e2pred')]


def load_rows(root):
    rows = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    return {(r['id'], r['condition'], r['arm']): r for r in rows}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--predft', required=True, help='root of the visual_bench_predft run with the same training seed (lr 3e-4, 400 steps)')
    ap.add_argument('--other', default=None, help='root of the other seed (task identity check)')
    args = ap.parse_args()
    c, root = settings(args.config)
    checked(c, root)
    assert c['arms'] == ['predft']
    assert (root/'DONE').exists() and not [f for f in root.glob('FAILED*.txt') if f.stat().st_mtime > (root/'DONE').stat().st_mtime]
    reference = Path(c['baseline_reference']); predft_root = Path(args.predft)
    index, rows = load_rows(root); rindex, rrows = load_rows(reference); pindex, prows = load_rows(predft_root)
    conditions = c['pusht_conditions']; ids = sorted({r['id'] for r in rows})
    assert len(rows) == len(ids)*len(conditions)
    precisions = sorted({r['precision'] for r in rows}); assert precisions == ['fp32'], precisions
    assert sorted({r['precision'] for r in rrows}) == ['fp32'] and sorted({r['precision'] for r in prows}) == ['fp32']
    rc = json.loads((reference/'protocol.json').read_text())['settings']; pc = json.loads((predft_root/'protocol.json').read_text())['settings']
    ref_arms = [a for a in REF_ARMS if a in rc['arms']]
    tasks_all = json.loads((root/'pusht/tasks.json').read_text())
    checks = {'task_ids': ids, 'task_seed': c['task_seed'], 'reference': str(reference), 'predft_run': str(predft_root),
              'tasks_equivalent_to_reference': tasks_equivalent(tasks_all, json.loads((reference/'pusht/tasks.json').read_text())),
              'tasks_equivalent_to_predft_run': tasks_equivalent(tasks_all, json.loads((predft_root/'pusht/tasks.json').read_text())),
              'layouts_identical_to_reference': (root/'pusht/layouts.json').read_text() == (reference/'pusht/layouts.json').read_text(),
              'layouts_identical_to_predft_run': (root/'pusht/layouts.json').read_text() == (predft_root/'pusht/layouts.json').read_text(),
              'same_training_seed': c['training_seed'] == rc['training_seed'] == pc['training_seed'],
              'train_conditions_identical': c['train_conditions'] == rc['train_conditions'] == pc['train_conditions'],
              'predft_run_hyper': {'lr': pc['lr'], 'steps': pc['steps']}, 'this_run_hyper': {'lr': c['lr'], 'steps': c['steps']},
              'same_batch_seed': c['batch_seed'] == pc['batch_seed'], 'reference_arms': ref_arms}
    assert checks['layouts_identical_to_reference'] and checks['layouts_identical_to_predft_run'] and checks['same_training_seed'] and checks['train_conditions_identical']
    if args.other and (Path(args.other)/'pusht/tasks.json').exists():
        checks['tasks_equivalent_to_other_seed'] = tasks_equivalent(tasks_all, json.loads((Path(args.other)/'pusht/tasks.json').read_text()))
    result = json.loads((root/'results.json').read_text())['pusht']
    all_arms = ref_arms + ['predft', 'predft_lowlr']
    values = {v: {} for v in conditions}
    for v in conditions:
        for a in ref_arms:
            values[v][a] = np.array([100*rindex[i, v, a]['final']['coverage'] for i in ids])
        values[v]['predft'] = np.array([100*pindex[i, v, 'predft']['final']['coverage'] for i in ids])
        values[v]['predft_lowlr'] = np.array([100*index[i, v, 'predft']['final']['coverage'] for i in ids])
        np.testing.assert_allclose(result[v]['predft']['mean_overlap'], values[v]['predft_lowlr'].mean(), atol=1e-9, rtol=0)
        np.testing.assert_allclose(result[v]['baseline']['mean_overlap'], values[v]['baseline'].mean(), atol=1e-9, rtol=0)
    seconds = float(np.mean([r['seconds'] for r in rows]))
    lines = [f'诊断臂 predft_lowlr（predft 的 lr 3e-4 → {c["lr"]:g}、步数 400 → {c["steps"]}，其余相同；fp32 规划，训练 seed {c["training_seed"]}，训练混合 {c["train_conditions"]}）：PushT {len(ids)} 任务、{len(conditions)} 个视觉条件；'
             f'{[LABELS[a] for a in ref_arms]} 引用 {reference}，predft（lr {pc["lr"]:g}、{pc["steps"]} 步）引用 {predft_root}（同任务、同 layout、同训练 seed、同精度，不重跑）',
             f'本次 {len(rows)} 次 PushT 闭环规划完成，输入/权重哈希已核对；precision = {precisions[0]}（RSWM_PLAN_FP32=1）。', '',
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
                          'precision': 'fp32', 'training_seed': c['training_seed'], 'source': 'this_run' if a == 'predft_lowlr' else (str(predft_root) if a == 'predft' else str(reference))})
            if a != 'baseline':
                counts.append(f'{(gain > 0).sum()}/{len(ids)}')
        for x, y in DELTAS:
            if x in all_arms and y in all_arms:
                d = values[v][x]-values[v][y]
                paired[v][f'{x}_minus_{y}'] = {'mean': float(d.mean()), 'improved': int((d > 0).sum()), 'per_task': dict(zip(map(str, ids), d.tolist()))}
        lines.append(NAMES[v]+' | '+' | '.join(f'{grid[v][a]:.2f}' for a in all_arms)+' | '+' | '.join(counts))
    deltas = [(x, y) for x, y in DELTAS if x in all_arms and y in all_arms]
    lines += ['', '逐任务差（百分点；正 = 前者更高）：', '条件 | '+' | '.join(f'{ENARM[x]}−{ENARM[y]} 均值 (任务数>0)' for x, y in deltas)+' | 逐任务 predft_lowlr−frozen | 逐任务 predft_lowlr−predft']
    for v in conditions:
        cells = [f"{paired[v][f'{x}_minus_{y}']['mean']:+.2f} ({paired[v][f'{x}_minus_{y}']['improved']}/{len(ids)})" for x, y in deltas]
        lines.append(NAMES[v]+' | '+' | '.join(cells)+' | '+' '.join(f'{x:+.1f}' for x in paired[v]['predft_lowlr_minus_baseline']['per_task'].values())
                     + ' | ' + ' '.join(f'{x:+.1f}' for x in paired[v]['predft_lowlr_minus_predft']['per_task'].values()))
    r = json.loads((root/'pusht/predft/training.json').read_text()); rp = json.loads((predft_root/'pusht/predft/training.json').read_text())
    train = {'predft_lowlr': {k: r[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'objective', 'checkpoint_sha256') if k in r},
             'predft': {k: rp[k] for k in ('trace', 'steps', 'parameters', 'batch_sha256', 'checkpoint_sha256') if k in rp}}
    lines += ['', f"predft_lowlr 训练（{r['parameters']['trainable_total']} 可训参数：预测器 LoRA {r['parameters']['predictor']['lora']} + LayerNorm {r['parameters']['predictor']['layernorm']}；{r['steps']} 步，lr {c['lr']:g}；predft 同列为 {predft_root} 的 trace）：",
              'step | 训练预测损失 lowlr / predft | 同 batch 冻结预测器 | 干净验证预测损失 lowlr / predft | 干净验证冻结预测器+冻结特征']
    ptrace = {e['step']: e for e in rp['trace']}
    for e in r['trace']:
        q = ptrace.get(e['step'])
        lines.append(f"{e['step']} | {e['prediction_loss']:.4f} / {q['prediction_loss'] if q else float('nan'):.4f} | {e['prediction_loss_frozen_same_batch']:.4f} | "
                     f"{e['val_clean_prediction_loss']:.4f} / {q['val_clean_prediction_loss'] if q else float('nan'):.4f} | {e['val_clean_prediction_loss_frozen_predictor_frozen_features']:.4f}")
    same_batch = r['trace'][0]['prediction_loss_frozen_same_batch'] == (ptrace.get(r['trace'][0]['step']) or {}).get('prediction_loss_frozen_same_batch')
    lines += ['', f"batch 流与 predft 相同（step {r['trace'][0]['step']} 的同 batch 冻结预测器损失逐位相同）：{same_batch}；batch_sha256 覆盖全部步数，步数不同时必然不同，不用于此判断。",
              f'每次 control 平均用时（秒）：{seconds:.1f}。', 'PushT表格是重合度，不是成功率。预测器在适应期间处于 eval 模式（dropout 关）；编码器特征与冻结基线逐位相同。',
              '仅一个训练种子（本文件）；PushT只有6个独立任务。seed 0 与 seed 1 分开看，不合并。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    analysis = {'training_seed': c['training_seed'], 'precision': precisions[0], 'controls': len(rows), 'mean_seconds_per_control': seconds, 'tasks': checks, 'training': train,
                'grid': grid, 'arms_this_run': ['predft_lowlr'], 'reference_arms': ref_arms, 'train_conditions': c['train_conditions'], 'same_batch_stream_as_predft_first_trace_step': same_batch}
    (root/'paired_lowlr.json').write_text(json.dumps(paired, indent=1)+'\n')
    (root/'analysis.json').write_text(json.dumps(analysis, indent=1)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 4.4))
    x = np.arange(len(conditions)); width = .8/len(all_arms)
    for j, a in enumerate(all_arms):
        ax.bar(x+(j-(len(all_arms)-1)/2)*width, [grid[v][a] for v in conditions], width*.9, label=ENARM[a] + ('' if a == 'predft_lowlr' else ' (ref)'), color=COLORS[a], linewidth=0)
    ax.set_xticks(x, [EN[v] for v in conditions], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel('Final block overlap (%)'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(ncol=len(all_arms), frameon=False, loc='upper right', fontsize=8)
    ax.set_title(f'PushT, 6 tasks, fp32, training seed {c["training_seed"]}: predft_lowlr (lr {c["lr"]:g}, {c["steps"]} steps; this run) vs predft (lr {pc["lr"]:g}, {pc["steps"]} steps) and the visual_bench_random arms; one seed', fontsize=9)
    fig.tight_layout(); fig.savefig(root/'comparison.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
