"""Tolerant comparison of visual_bench task files (2026-11-24).

`rswm.visual_bench.summarize` asserts that a run's `pusht/tasks.json` equals the reference run's file bit for bit. The
predft runs (exp/visual-bench-predft) have identical task definitions, but one task's DERIVED metrics (initial coverage,
computed from the same initial state by the same environment code) differ from the visual_bench_random file in the last
floating-point digit (0.4000509219067945 vs 0.40005092190679453). visual_bench.py is hash-locked by every running protocol,
so this module provides the comparison used by scripts/visual_bench_summarize_predft.py instead:

* exact equality on everything that defines a task: id, seed, cohort, initial_state, goal_state, history_state,
  raw_actions, reference_raw_steps, reference_states, and the file-level keys (seed_base, attempts, count_per_stratum, strata);
* `np.isclose(atol=1e-6, rtol=0)` on the derived floating-point metrics (initial_metrics, physical); booleans exact.
"""
from __future__ import annotations

import numpy as np

EXACT_KEYS = ('id', 'seed', 'cohort', 'initial_state', 'goal_state', 'history_state', 'raw_actions',
              'reference_raw_steps', 'reference_states')
DERIVED_KEYS = ('initial_metrics', 'physical')
ATOL = 1e-6


def _close(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return bool(np.isclose(a, b, atol=ATOL, rtol=0.0))


def task_equivalent(ours: dict, theirs: dict) -> tuple[bool, list]:
    """(equivalent, list of (key, 'exact'|'derived') that differ)."""
    assert set(ours) == set(theirs) == set(EXACT_KEYS) | set(DERIVED_KEYS), (set(ours) ^ set(theirs), set(ours) ^ set(EXACT_KEYS) ^ set(DERIVED_KEYS))
    bad = [(k, 'exact') for k in EXACT_KEYS if ours[k] != theirs[k]]
    bad += [(k, 'derived') for k in DERIVED_KEYS if not _close(ours[k], theirs[k])]
    return not bad, bad


def tasks_equivalent(ours: dict, theirs: dict) -> dict:
    """Compare two tasks.json dicts. Returns a report; raises AssertionError when not equivalent."""
    meta = {k: ours[k] == theirs[k] for k in ours if k != 'tasks'}
    assert set(ours) == set(theirs) and all(meta.values()), meta
    assert [t['id'] for t in ours['tasks']] == [t['id'] for t in theirs['tasks']]
    exact_all, tolerated = True, []
    for a, b in zip(ours['tasks'], theirs['tasks']):
        ok, bad = task_equivalent(a, b)
        assert ok, (a['id'], bad)
        if a != b:
            exact_all = False
            tolerated.append({'id': a['id'], 'keys': sorted({k for k, _ in bad} | {k for k in DERIVED_KEYS if a[k] != b[k]})})
    return {'exact': exact_all, 'definition_fields_exact': True, 'derived_fields_atol': ATOL, 'tolerated_tasks': tolerated}
