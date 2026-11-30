"""Independent paired-summary audit and complete visual contact sheets for the pilot."""
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('outputs/pusht_visual_occlusion')
LEVELS = ['clean', 'mild', 'strong']
ARMS = ['baseline', 'head', 'lora']


def read(name):
    return json.loads((ROOT / name).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert (ROOT / 'DONE').exists()
    assert not (ROOT / 'FAILED.txt').exists()
    rows = read('controls.json')
    results = read('results.json')
    tasks = read('tasks.json')['tasks']
    ids = [t['id'] for t in tasks]
    lookup = {(r['id'], r['level'], r['arm']): r for r in rows}
    assert len(lookup) == len(rows) == 54
    assert set(lookup) == {(i, v, a) for i in ids for v in LEVELS for a in ARMS}
    for task in tasks:
        for level in LEVELS:
            for arm in ARMS:
                r = lookup[task['id'], level, arm]
                np.testing.assert_array_equal(r['states'][0], task['history_state'])
                np.testing.assert_array_equal(r['goal_state'], task['goal_state'])
                assert len(r['trace']) == len(r['states']) == 11
                assert np.asarray(r['actions']).shape == (10, 5, 2)
                state, goal = np.asarray(r['states'][-1]), np.asarray(r['goal_state'])
                angle = abs(np.arctan2(np.sin(state[4]-goal[4]), np.cos(state[4]-goal[4])))
                success = bool(np.linalg.norm(state[:4]-goal[:4]) < 20 and angle < np.pi/9)
                assert success == r['final']['success']
                assert r['final']['coverage_success'] == (r['final']['coverage'] >= .95)
                np.testing.assert_allclose(angle, r['final']['angle_rad'], atol=1e-12, rtol=0)
                with np.load(ROOT / 'frames' / f"{task['id']}_{level}_{arm}.npz") as frames:
                    assert frames['frames'].shape == (11, 224, 224, 3)
                    assert frames['goal'].shape == (224, 224, 3)
    training = {a: read(a + '/training.json') for a in ARMS[1:]}
    assert training['head']['batch_hash'] == training['lora']['batch_hash']
    for a, t in training.items():
        assert t['steps'] == 400 and t['parameters'] == 12288
        assert t['reference_unchanged'] and t['all_nontrainable_weights_unchanged']
        assert digest(ROOT/a/'tail.pt') == t['checkpoint_sha256']
    assert len(read('training_data.json')['ids']['train']) == 200
    assert len(read('training_data.json')['ids']['val']) == 20
    protocol = read('protocol.json')
    for f, h in protocol['code_sha256'].items():
        assert digest(f) == h

    lines = [
        '视觉 T 遮挡小实验：完整结果',
        '6 个新任务 × 3 个视觉条件 × 3 种模型 = 54 次控制；单训练种子。',
        '物理任务、动力学预测器、规划预算、清晰目标编码器保持相同。',
        '遮挡是固定在画面中的不碰撞前景 T，初始覆盖块像素约20%/40%，运动中比例变化。',
        'head 与 LoRA 均12288参数、400更新；目标是恢复固定干净DINO特征。',
        '',
        '表中成功使用本项目位姿容差：agent/block 联合xy距离<20px、角度<20度。',
        '这不同于标准95%块重合度成功；两种口径均报告。',
    ]
    extra = {}
    for level in LEVELS:
        lines.append('\n' + level)
        extra[level] = {}
        base = np.array([lookup[i, level, 'baseline']['final']['coverage'] for i in ids])
        for arm in ARMS:
            rr = [lookup[i, level, arm] for i in ids]
            vals = np.array([r['final']['coverage'] for r in rr])
            g = results['groups'][level][arm]
            np.testing.assert_allclose(vals.mean(), g['overlap'], atol=1e-12, rtol=0)
            assert sum(r['final']['success'] for r in rr) == g['success']
            gain = 100*(vals-base)
            extra[level][arm] = {
                'mean_gain_pp': float(gain.mean()), 'improved_tasks': int((gain > 0).sum()),
                'gain_min_pp': float(gain.min()), 'gain_max_pp': float(gain.max()),
                'mean_gain_excluding_largest_gain_task_pp': float(np.delete(gain, gain.argmax()).mean()),
                'clean_to_condition_drop_pp': 100*(results['groups']['clean'][arm]['overlap']-g['overlap']),
            }
            lines.append(
                f"  {arm}: 平均最终重合度{100*vals.mean():.2f}%；位姿成功{g['success']}/6；"
                f"停推后成功{g['held_success']}/6；重合度>=95% {g['coverage95']}/6；"
                f"相比baseline {gain.mean():+.2f}个百分点"
            )
            if arm != 'baseline':
                lines.append(f"    优于baseline的任务{(gain > 0).sum()}/6；逐任务变化范围{gain.min():+.2f}到{gain.max():+.2f}个百分点")
    lines.append('\n固定目标的验证特征MSE（初始 -> 适配后）：')
    for arm, t in training.items():
        lines.append(arm + ': ' + '; '.join(f"{lv} {t['initial'][lv]:.5f} -> {t['final'][lv]:.5f}" for lv in LEVELS))
    lines += [
        '\n解释边界：这是人工遮挡下的特征恢复实验，不是双物体物理推理，也不是完整PushT基准复现。',
        '只有6个独立任务、1个训练种子。视觉条件是配对重复观测，不能当作18个独立任务。',
        '目标图保持清晰；没有检验目标也被遮挡、动态遮挡或更广视觉变化。',
        '参数数目和更新数相同，不代表计算量、函数类或调参程度相同。',
        '不能由这一轮判断冻结DINO是否在信息论意义上丢失任务信息。',
    ]
    (ROOT/'report_zh.txt').write_text('\n'.join(lines)+'\n')
    (ROOT/'paired_audit.json').write_text(json.dumps(extra, indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = np.arange(3)
    for j, arm in enumerate(ARMS):
        g = [results['groups'][lv][arm] for lv in LEVELS]
        xx = x + (j-1)*.24
        vals = [100*q['overlap'] for q in g]
        ax.bar(xx, vals, width=.23, label=arm)
        for pos, val, q in zip(xx, vals, g):
            ax.text(pos, val+1, f"{q['success']}/6", ha='center', fontsize=10)
    ax.set_xticks(x, ['Clean', 'Mild (20% at start)', 'Strong (40% at start)'])
    ax.set_ylim(0, 105)
    ax.set_ylabel('Mean final block overlap (%)')
    ax.set_title('Six paired tasks; one training seed; same frozen dynamics predictor')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.text(.5, .04, 'Counts: custom pose success (joint agent/block xy <20px and angle <20 degrees).\n'
             'This is not success at 95% overlap. Goal images stay clean; occluders do not collide.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .1, 1, 1])
    fig.savefig(ROOT/'comparison_audited.png', dpi=150)
    plt.close(fig)
    font = ImageFont.truetype(findfont('DejaVu Sans'), 14)
    for level in LEVELS:
        sheet = Image.new('RGB', (5*224, 6*258+34), 'white')
        draw = ImageDraw.Draw(sheet)
        for col, name in enumerate(['Observed start', 'Clean goal', 'Baseline final', 'Head final', 'LoRA final']):
            draw.text((col*224+5, 8), name, fill='black', font=font)
        for row, task in enumerate(tasks):
            tid = task['id']
            archives = {a: np.load(ROOT/'frames'/f'{tid}_{level}_{a}.npz') for a in ARMS}
            panels = [archives['baseline']['frames'][0], archives['baseline']['goal']]
            panels += [archives[a]['frames'][-1] for a in ARMS]
            labels = [f'{tid} {level}', task['cohort']]
            labels += [f"Overlap {100*lookup[tid,level,a]['final']['coverage']:.1f}%" for a in ARMS]
            for col, (im, label) in enumerate(zip(panels, labels)):
                top = 34+row*258
                draw.text((col*224+5, top+3), label, fill='black', font=font)
                sheet.paste(Image.fromarray(im), (col*224, top+27))
            for f in archives.values():
                f.close()
        sheet.save(ROOT/f'finals_{level}.png')
    (ROOT/'independent_audit.json').write_text(json.dumps({
        'controls_checked': 54, 'unique_tasks': 6, 'initial_physics_and_goal_match': True,
        'final_pose_success_recomputed': True, 'summaries_recomputed': True,
        'training_batches_parameter_counts_checkpoint_hashes_verified': True,
        'saved_frame_arrays_verified': True, 'locked_experiment_code_hashes_verified': True,
    }, indent=2)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
