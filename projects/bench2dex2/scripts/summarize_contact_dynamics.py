"""Collect measured experiment outcomes, source hashes and comparison plots.

Use the existing vision .venv (matplotlib + OpenCV); it does not run physics.
"""
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/phone_stand_contact_dynamics'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    names = ['v2_upper_nominal', 'v2_upper_no_contact', 'v2_fixed_upper_s7', 'v2_fixed_upper_s11',
             'v2_fixed_upper_s19', 'v2_free_upper', 'v2_free_upper_right_only', 'v2_free_preload',
             'v2_fixed_full', 'v2_fixed_hybrid', 'v2_fixed_hybrid_slow',
             'v2_fixed_hybrid_slow_s11', 'v2_free_hybrid_slow']
    names += ['v2_control_replay_on', 'v2_control_replay_off']
    reports = {n: json.loads((OUT / n / 'report.json').read_text()) for n in names if (OUT / n / 'report.json').exists()}
    manifest = json.loads((ROOT / 'runs/phone_stand_task_v1/snapshot/manifest.json').read_text())
    for f in manifest['files']:
        assert sha(ROOT / 'runs/phone_stand_task_v1/snapshot' / f['file']) == f['sha256'], f['file']
    source = ['scripts/phone_stand_contact.py', 'scripts/audit_phone_stand_gravity.py',
              'scripts/summarize_contact_dynamics.py', 'tests/test_contact_dynamics.py', 'configs/phone_stand_contact.json']
    summary = {
        'schema': 'bench2dex.articulated_contact_experiment.v1',
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'frozen_manifest_verified_files': len(manifest['files']),
        'source_sha256': {n: sha(ROOT / n) for n in source},
        'reference_sha256': {p.name: sha(p) for p in OUT.glob('ik*_reference.npz')},
        'physics_backend': 'native MuJoCo 4.0.1 CPU multithreaded rollout, not original rigid-object Warp optimizer',
        'stage_success_is_not_full_task_success': True,
        'causal_ablation': json.loads((OUT / 'causal_control_ablation.json').read_text()) if (OUT / 'causal_control_ablation.json').exists() else None,
        'experiments': {n: {k: v for k, v in r.items() if k not in ['contract', 'config']} for n, r in reports.items()},
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    chosen = [n for n in ['v2_upper_nominal', 'v2_upper_no_contact', 'v2_fixed_upper_s7', 'v2_fixed_upper_s11', 'v2_fixed_upper_s19'] if n in reports]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for n in chosen:
        d = np.load(OUT / n / 'trajectory.npz')
        x = (d['frame_indices'] - d['frame_indices'][0]) / 30
        for j in range(2):
            axes[j].plot(x, np.rad2deg(d['object_q_actual'][:, j]), label=n.removeprefix('v2_'))
        records = json.loads((OUT / n / 'records.json').read_text())
        axes[2].plot(x, [r['peak_hand_object_contact_n'] for r in records], label=n.removeprefix('v2_'))
    if chosen:
        for j in range(2):
            axes[j].plot(x, np.rad2deg(d['object_q_target'][:, j]), 'k--', label='video target')
    for ax, title in zip(axes, ['Lower hinge (deg)', 'Upper hinge (deg)', 'Peak hand-object contact per video interval (N)']):
        ax.set_ylabel(title)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8, loc='best')
    axes[-1].set_xlabel('Time since source frame 200 (s); every run resets to the reference initial state')
    fig.suptitle('Fixed base, right hand only: passive hinges, bounded robot actuators')
    fig.tight_layout()
    fig.savefig(OUT / 'upper_stage_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for n in ['v2_fixed_hybrid', 'v2_fixed_hybrid_slow', 'v2_fixed_hybrid_slow_s11']:
        if n not in reports:
            continue
        d = np.load(OUT / n / 'trajectory.npz')
        x = d['frame_indices']
        for j in range(2):
            axes[j].plot(x, np.rad2deg(d['object_q_actual'][:, j]), label=n.removeprefix('v2_fixed_'))
        records = json.loads((OUT / n / 'records.json').read_text())
        axes[2].plot(x, [r['peak_hand_object_contact_n'] for r in records])
    if 'v2_fixed_hybrid_slow' in reports:
        for j in range(2):
            axes[j].plot(x, np.rad2deg(d['object_q_target'][:, j]), 'k--', label='video reference')
    axes[2].axhline(60, color='r', linestyle='--', label='proposed contact-force threshold')
    for ax, label in zip(axes, ['Lower hinge (deg)', 'Upper hinge (deg)', 'Peak contact (N)']):
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    axes[2].set_xlabel('Source frame (slow runs use twice the physical duration)')
    fig.suptitle('Continuous fixed-base task: phase-blended references and retiming')
    fig.tight_layout()
    fig.savefig(OUT / 'full_task_comparison.png', dpi=160)
    plt.close(fig)
    rows = []
    for n, r in reports.items():
        rmse = '/'.join(f'{v:.2f}' for v in r['joint_tracking_rmse_deg'])
        rows.append(f"| {n} | {r['source_frames']} | {rmse} | {r['goal_hold_s']:.2f} | {r['max_base_translation_mm']:.1f} | {r['max_penetration_mm']:.2f} | {r['task_success']} |")
    (OUT / 'measured_results.md').write_text('\n'.join([
        '# Measured results', '', 'Stage resets start at source frame 200 with both hinges already partly opened. They do not demonstrate the full folding-to-open task.', '',
        '| Experiment | Source frames | RMSE lower/upper deg | Goal hold s | Max base drift mm | Max overlap mm | Local goal + safety |',
        '|---|---|---|---|---|---|---|', *rows, '',
        'All listed runs use passive object hinges; only bounded robot actuators are controlled. See each report for effective model, assumptions and initialization.',
    ]))
    print(json.dumps({n: {'success': r['task_success'], 'base_mm': r['max_base_translation_mm'], 'hold_s': r['goal_hold_s']} for n, r in reports.items()}, indent=2))


if __name__ == '__main__':
    main()
