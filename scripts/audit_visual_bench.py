"""Recompute saved physical metrics and write complete per-condition benchmark tables."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from rswm.visual_bench import settings, checked, contact_sheet
from rswm.pusht_independent import digest


def main():
    c, root = settings()
    assert (root/'DONE').exists()
    assert not list(root.glob('FAILED*.txt'))
    checked(c, root)
    tasks = json.loads((root/'pusht/tasks.json').read_text())['tasks']
    by_id = {t['id']: t for t in tasks}
    push = sum([json.loads((root/'pusht'/f'controls_{i}.json').read_text()) for i in range(2)], [])
    lookup = {(r['id'], r['condition'], r['arm']): r for r in push}
    expected = {(i, v, a) for i in by_id for v in c['pusht_conditions'] for a in c['arms']}
    assert set(lookup) == expected and len(push) == len(expected) == 126
    first_frames, goals = {}, {}
    for r in push:
        task = by_id[r['id']]
        np.testing.assert_array_equal(r['states'][0], task['history_state'])
        np.testing.assert_array_equal(r['goal_state'], task['goal_state'])
        assert len(r['states']) == len(r['trace']) == 11
        assert np.asarray(r['actions']).shape == (10, 5, 2)
        s, g = np.asarray(r['states'][-1]), np.asarray(r['goal_state'])
        angle = abs(np.arctan2(np.sin(s[4]-g[4]), np.cos(s[4]-g[4])))
        assert r['final']['success'] == bool(np.linalg.norm(s[:4]-g[:4]) < 20 and angle < np.pi/9)
        assert r['final']['coverage_success'] == (r['final']['coverage'] >= .95)
        shard = next(j for j, t in enumerate(tasks) if t['id'] == r['id']) % 2
        file = root/'pusht'/f'frames_{shard}'/f"{r['id']}_{r['condition']}_{r['arm']}.npz"
        with np.load(file) as f:
            assert f['frames'].shape == (11, 224, 224, 3)
            key = (r['id'], r['condition'])
            if key in first_frames:
                np.testing.assert_array_equal(f['frames'][0], first_frames[key])
            else:
                first_frames[key] = f['frames'][0].copy()
            if r['id'] in goals:
                np.testing.assert_array_equal(f['goal'], goals[r['id']])
            else:
                goals[r['id']] = f['goal'].copy()
    wall = json.loads((root/'wall/controls.json').read_text())
    curves = torch.load(root/'wall/curves.pt', map_location='cpu', weights_only=True)
    truth = curves['truth'].numpy()
    assert truth.shape == (c['wall_test'], 10, 2)
    assert np.isfinite(truth).all()
    wall_ids = curves['ids']; id_index = {v: i for i, v in enumerate(wall_ids)}
    split = json.loads((root/'wall/split.json').read_text())
    assert wall_ids == split['test']
    assert not set(split['test']) & (set(split['train']) | set(split['val']))
    raw_state = torch.load(Path(c['wall_data'])/'states.pth', map_location='cpu', weights_only=True)
    np.testing.assert_array_equal(truth, raw_state[wall_ids][:, list(range(0, 50, 5))].numpy())
    assert len(wall) == len({(r['id'], r['condition'], r['arm']) for r in wall}) == 540
    for r in wall:
        z = curves['curves'][r['condition']+'/'+r['arm']]
        assert all(torch.isfinite(v).all() for v in z.values())
        i = id_index[r['id']]
        err = np.linalg.norm(z['positions'][i].numpy()-truth[i, 1:], axis=-1)
        np.testing.assert_allclose(err, r['position_errors'], atol=2e-5, rtol=0)
        np.testing.assert_allclose(r['position_errors'], z['position_errors'][i].numpy(), atol=1e-7, rtol=0)
        persistence = np.linalg.norm(truth[i, :1]-truth[i, 1:], axis=-1)
        np.testing.assert_allclose(persistence, r['repeat_last_errors'], atol=2e-5, rtol=0)
    for env in ('pusht', 'wall'):
        records = {a: json.loads((root/env/a/'training.json').read_text()) for a in ['head', 'lora']}
        assert records['head']['batch_sha256'] == records['lora']['batch_sha256']
        for a, r in records.items():
            assert r['all_frozen_weights_unchanged'] and r['parameters'] == 12288 and r['steps'] == 400
            assert digest(root/env/a/'tail.pt') == r['checkpoint_sha256']
    result = json.loads((root/'results.json').read_text())
    names = {'clean': '干净', 'static_t': '静态T遮挡', 'moving_t': '移动T遮挡', 'clutter': '相似物干扰',
             'texture': '背景纹理', 'blur': '模糊', 'composed': '组合干扰（训练未见组合）'}
    lines = ['视觉挑战套件v1：两个环境、多类视觉条件',
             '所有126次PushT规划及540次Wall预测均完成，输入/权重哈希及保存的物理指标已核对。',
             '这是自建小规模测试套件；同一环境的多种视觉条件不是多个独立任务环境。', '',
             'PushT平均最终块重合度%，越高越好：',
             '条件 | 冻结基线 | 小适配头 | LoRA | head改善任务 | LoRA改善任务']
    table, paired = [], {}
    for env, rows, conditions in [('pusht', push, c['pusht_conditions']), ('wall', wall, c['wall_conditions'])]:
        if env == 'wall':
            lines += ['', 'Wall平均h1/3/5/9位置误差，越低越好：',
                      '条件 | 冻结基线 | 小适配头 | LoRA | head改善轨迹 | LoRA改善轨迹']
        paired[env] = {}
        ids = sorted(by_id if env == 'pusht' else wall_ids)
        index = {(r['id'], r['condition'], r['arm']): r for r in rows}
        metric = (lambda r: 100*r['final']['coverage']) if env == 'pusht' else (
            lambda r: float(np.asarray(r['position_errors'])[[0, 2, 4, 8]].mean()))
        for v in conditions:
            paired[env][v] = {}
            values = {a: np.array([metric(index[i, v, a]) for i in ids]) for a in c['arms']}
            counts = []
            for a in c['arms']:
                gain = (values[a]-values['baseline']) * (1 if env == 'pusht' else -1)
                expected_mean = result[env][v][a]['mean_overlap' if env == 'pusht' else 'mean_position_error']
                np.testing.assert_allclose(expected_mean, values[a].mean(), atol=1e-12, rtol=0)
                paired[env][v][a] = {'positive_is_improvement': True, 'mean_gain': float(gain.mean()),
                    'median_gain': float(np.median(gain)), 'improved': int((gain > 0).sum()),
                    'per_task_gain': dict(zip(map(str, ids), gain.tolist())),
                    'mean_gain_without_largest': float(np.delete(gain, gain.argmax()).mean())}
                table.append({'environment': env, 'condition': v, 'arm': a, 'mean': float(values[a].mean()),
                    'gain_vs_baseline': float(gain.mean()), 'improved': int((gain > 0).sum()), 'n': len(ids)})
                if a != 'baseline': counts.append(f'{(gain > 0).sum()}/{len(ids)}')
            lines.append(names[v]+' | '+' | '.join(f'{values[a].mean():.2f}' for a in c['arms'])+' | '+' | '.join(counts))
    persistence = np.asarray([r['repeat_last_errors'] for r in wall if r['condition'] == 'clean' and r['arm'] == 'baseline'])
    persist_mean = float(persistence[:, [0, 2, 4, 8]].mean())
    lines += ['', f'Wall repeat-last-position基线平均误差：{persist_mean:.3f}。',
        'Wall的指标来自预测proprio通道的线性逆映射；真实位置roundtrip最大误差见wall/verification.json。',
        'Wall当前真实xy仍可见，因此这是视觉场景干扰下的预测稳健性，不是纯视觉定位；也没有做Wall闭环规划。',
        'PushT表格是重合度，不是成功率。位姿容差成功与>=95%重合度成功分别保存在results.json。',
        '干扰在训练时分别出现，组合干扰未一起出现；移动遮挡未做时间序列训练。',
        '视觉变化不保证更难，应比较同模型的干净/干扰结果；未增加难度的条件也完整保留。',
        '两环境分别训练适配器，不能把结果称为同一适配器跨环境零样本迁移。',
        '仅一个训练种子；PushT只有6个独立任务；Wall沿用既有测试划分。均值提升不能替代独立复验。']
    (root/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    (root/'paired_audit.json').write_text(json.dumps(paired, indent=2)+'\n')
    with (root/'benchmark_table.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    # Show every task, including failures, for the held-out composition.
    panels = []
    for j, task in enumerate(tasks):
        i, shard = task['id'], j % 2
        images = [first_frames[i, 'composed'], goals[i]]
        for a in c['arms']:
            with np.load(root/'pusht'/f'frames_{shard}'/f'{i}_composed_{a}.npz') as f:
                images.append(f['frames'][-1].copy())
        panels.append((str(i), images))
    contact_sheet(panels, ['Observed start', 'Clean goal', 'Baseline final', 'Head final', 'LoRA final'], root/'pusht/composed_finals.png')
    (root/'independent_audit.json').write_text(json.dumps({
        'push_controls': 126, 'wall_rollouts': 540, 'all_expected_combinations_present': True,
        'push_initial_states_goals_and_images_paired': True, 'push_final_pose_success_recomputed': True,
        'wall_position_errors_recomputed_from_saved_predictions': True, 'training_and_checkpoint_hashes_verified': True,
        'frame_archives_checked': 126, 'mean_summaries_recomputed': True,
        'wall_persistence_mean_selected_horizons': persist_mean,
    }, indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    labels = {'clean': 'Clean', 'static_t': 'Static T', 'moving_t': 'Moving T',
              'clutter': 'Clutter', 'texture': 'Texture', 'blur': 'Blur', 'composed': 'Combined'}
    for ax, env in zip(axes, ['pusht', 'wall']):
        conditions = c[env+'_conditions']; x = np.arange(len(conditions))
        key = 'mean_overlap' if env == 'pusht' else 'mean_position_error'
        for j, arm in enumerate(c['arms']):
            ax.bar(x+(j-1)*.25, [result[env][v][arm][key] for v in conditions], .24, label=arm)
        ax.set_xticks(x, [labels[v] for v in conditions]); ax.grid(axis='y', alpha=.2)
        ax.set_title('PushT: 6 tasks; higher is better' if env == 'pusht' else 'Wall: 30 trajectories; lower is better')
        ax.set_ylabel('Final block overlap (%)' if env == 'pusht' else 'Position error (environment units)')
        ax.set_ylim(0, 100 if env == 'pusht' else 16)
        if env == 'wall':
            ax.axhline(persist_mean, color='black', linestyle='--', linewidth=1.2, label='Wall: repeat last position')
    handles, leglabels = axes[1].get_legend_handles_labels()
    fig.legend(handles, leglabels, loc='lower center', ncol=4, bbox_to_anchor=(.5, .04))
    fig.suptitle('Visual challenge suite v1 — fixed predictors; one adapter training seed')
    fig.text(.5, .02, 'Wall averages horizons 1/3/5/9; initial proprioception remains visible. Combined corruption is held out from training.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .09, 1, .97]); fig.savefig(root/'comparison_audited.png', dpi=150); plt.close(fig)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
