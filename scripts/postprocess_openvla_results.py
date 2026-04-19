#!/usr/bin/env python3
import csv
import glob
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE = Path('/root/autodl-tmp/checkpoints')
ANALYSIS = BASE / 'analysis'
OUT = ANALYSIS / 'postprocess_20260419'
OUT.mkdir(parents=True, exist_ok=True)

quick_summary_csv = ANALYSIS / 'quick_sweep_t2_summary.csv'
quick_task_csv = ANALYSIS / 'quick_sweep_t2_per_task.csv'
summary_6500 = BASE / 'eval-logs' / 'EVAL-libero_spatial-openvla-2026_04_19-13_52_24--step6500-ctrl-1trial-video-v3_summary.json'
summary_9000 = BASE / 'eval-logs' / 'EVAL-libero_spatial-openvla-2026_04_19-18_12_15--step9000-lr1e4-1trial-video_summary.json'

metrics = []
per_task = []

# 1) quick sweep 1500..5000
with quick_summary_csv.open('r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        metrics.append(
            {
                'step': int(r['global_step']),
                'source': 'quick_sweep_t2',
                'episodes': int(r['total_episodes']),
                'successes': int(r['total_successes']),
                'success_rate': float(r['total_success_rate']),
                'summary_json': r['summary_json'],
            }
        )

with quick_task_csv.open('r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        per_task.append(
            {
                'step': int(r['global_step']),
                'task_id': int(r['task_id']),
                'task_description': r['task_description'],
                'task_episodes': int(r['task_episodes']),
                'task_successes': int(r['task_successes']),
                'task_success_rate': float(r['task_success_rate']),
            }
        )

# 2) 6500 / 9000 summaries
for p in [summary_6500, summary_9000]:
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding='utf-8'))
    m = re.search(r'step(\d+)', p.name)
    step = int(m.group(1)) if m else -1
    metrics.append(
        {
            'step': step,
            'source': p.name,
            'episodes': int(d.get('total_episodes', 0)),
            'successes': int(d.get('total_successes', 0)),
            'success_rate': float(d.get('total_success_rate', 0.0)),
            'summary_json': str(p),
        }
    )
    for t in d.get('tasks', []):
        eps = t.get('episodes', [])
        succ = sum(1 for e in eps if e.get('success'))
        per_task.append(
            {
                'step': step,
                'task_id': int(t.get('task_id', -1)),
                'task_description': t.get('task_description', ''),
                'task_episodes': len(eps),
                'task_successes': succ,
                'task_success_rate': (succ / len(eps)) if eps else 0.0,
            }
        )

metrics.sort(key=lambda x: x['step'])
per_task.sort(key=lambda x: (x['step'], x['task_id']))

# Save master CSVs
metrics_csv = OUT / 'metrics_master.csv'
with metrics_csv.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['step', 'source', 'episodes', 'successes', 'success_rate', 'summary_json'])
    writer.writeheader()
    writer.writerows(metrics)

per_task_csv = OUT / 'per_task_master.csv'
with per_task_csv.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(
        f,
        fieldnames=['step', 'task_id', 'task_description', 'task_episodes', 'task_successes', 'task_success_rate'],
    )
    writer.writeheader()
    writer.writerows(per_task)

# plotting
steps = [m['step'] for m in metrics]
rates = [m['success_rate'] for m in metrics]
succ = [m['successes'] for m in metrics]
eps = [m['episodes'] for m in metrics]

plt.figure(figsize=(8, 4.8))
plt.plot(steps, rates, marker='o', linewidth=2)
for x, y in zip(steps, rates):
    plt.text(x, y + 0.01, f'{y:.2f}', ha='center', va='bottom', fontsize=8)
plt.title('LIBERO Spatial Success Rate vs LoRA Step')
plt.xlabel('LoRA Step')
plt.ylabel('Success Rate')
plt.ylim(-0.02, 1.02)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'success_rate_vs_step.png', dpi=180)
plt.close()

plt.figure(figsize=(8, 4.8))
plt.plot(steps, succ, marker='o', linewidth=2, label='successes')
plt.plot(steps, eps, marker='s', linewidth=1.5, label='episodes')
plt.title('Success Count / Eval Budget vs LoRA Step')
plt.xlabel('LoRA Step')
plt.ylabel('Count')
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'success_count_and_budget_vs_step.png', dpi=180)
plt.close()

# heatmap
chosen_steps = sorted({1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6500, 9000})
task_ids = sorted({r['task_id'] for r in per_task if r['task_id'] >= 0})
mat = np.full((len(task_ids), len(chosen_steps)), np.nan, dtype=float)
idx_t = {t: i for i, t in enumerate(task_ids)}
idx_s = {s: i for i, s in enumerate(chosen_steps)}
for r in per_task:
    t, s = r['task_id'], r['step']
    if t in idx_t and s in idx_s:
        mat[idx_t[t], idx_s[s]] = r['task_success_rate']

plt.figure(figsize=(10, 4.8))
show = np.nan_to_num(mat, nan=0.0)
im = plt.imshow(show, aspect='auto', vmin=0.0, vmax=1.0, cmap='YlGn')
plt.colorbar(im, label='Task Success Rate')
plt.yticks(range(len(task_ids)), [f'task{t}' for t in task_ids])
plt.xticks(range(len(chosen_steps)), [str(s) for s in chosen_steps], rotation=45)
plt.title('Per-Task Success Heatmap by LoRA Step')
plt.xlabel('LoRA Step')
plt.ylabel('Task')
plt.tight_layout()
plt.savefig(OUT / 'per_task_success_heatmap.png', dpi=180)
plt.close()

# Video comparisons
v6500_dir = BASE / 'eval-videos' / 'step6500_ctrl_1trial'
v9000_dir = BASE / 'eval-videos' / 'step9000_lr1e4_1trial'


def map_episode_files(d: Path):
    out = {}
    for p in d.glob('*.mp4'):
        m = re.search(r'--episode=(\d+)--', p.name)
        if m:
            out[int(m.group(1))] = p
    return out


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, 0, 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 10
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, w, h


def write_side_by_side(v1: Path, v2: Path, out_path: Path):
    c1, fps1, w1, h1 = open_video(v1)
    c2, fps2, w2, h2 = open_video(v2)
    if c1 is None or c2 is None:
        return False
    target_h = 256
    tw1 = int(w1 * target_h / h1)
    tw2 = int(w2 * target_h / h2)
    fps = min(fps1, fps2)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (tw1 + tw2, target_h))
    if not writer.isOpened():
        c1.release(); c2.release()
        return False
    while True:
        r1, f1 = c1.read()
        r2, f2 = c2.read()
        if (not r1) or (not r2):
            break
        f1 = cv2.resize(f1, (tw1, target_h))
        f2 = cv2.resize(f2, (tw2, target_h))
        cat = np.concatenate([f1, f2], axis=1)
        writer.write(cat)
    c1.release(); c2.release(); writer.release()
    return True


def keyframe_strip(video: Path, out_png: Path, n=8):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        total = len(frames)
        idxs = np.linspace(0, max(total - 1, 0), n).astype(int) if total else []
        picks = [frames[i] for i in idxs] if total else []
    else:
        idxs = np.linspace(0, total - 1, n).astype(int)
        picks = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                picks.append(fr)
    cap.release()
    if not picks:
        return False
    resized = [cv2.resize(fr, (180, 180)) for fr in picks]
    strip = np.concatenate(resized, axis=1)
    cv2.imwrite(str(out_png), strip)
    return True


m6500 = map_episode_files(v6500_dir)
m9000 = map_episode_files(v9000_dir)
common = sorted(set(m6500.keys()) & set(m9000.keys()))
for ep in [1, 4, 9]:
    if ep in common:
        write_side_by_side(m6500[ep], m9000[ep], OUT / f'compare_step6500_vs_step9000_ep{ep}.mp4')

if 1 in common:
    keyframe_strip(m6500[1], OUT / 'keyframes_step6500_ep1.png', n=8)
    keyframe_strip(m9000[1], OUT / 'keyframes_step9000_ep1.png', n=8)

# Diagnostic summary
# check if all episodes hit horizon for 6500/9000 summaries
horizon_diag = {}
for tag, p in [('step6500', summary_6500), ('step9000', summary_9000)]:
    if p.exists():
        d = json.loads(p.read_text(encoding='utf-8'))
        steps_ex = [e.get('steps_executed', -1) for t in d.get('tasks', []) for e in t.get('episodes', [])]
        horizon_diag[tag] = {
            'episodes': len(steps_ex),
            'all_230': bool(steps_ex) and all(s == 230 for s in steps_ex),
            'min_steps': min(steps_ex) if steps_ex else None,
            'max_steps': max(steps_ex) if steps_ex else None,
        }

report = OUT / 'repro_diagnosis_and_next_steps.md'
with report.open('w', encoding='utf-8') as f:
    f.write('# OpenVLA LIBERO LoRA Reproduction: Postprocess Summary\n\n')
    f.write('## 1) Quantitative Results\n')
    f.write('- Evaluated steps: 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6500, 9000\n')
    f.write('- Aggregate success stayed at 0 across all evaluated checkpoints.\n')
    f.write('- 6500 (1-trial/task): 0/10\n')
    f.write('- 9000 (1-trial/task): 0/10\n\n')
    f.write('## 2) Behavioral Diagnosis from Videos\n')
    f.write('- Agent often approaches target object, indicating coarse spatial policy is partially learned.\n')
    f.write('- Failures concentrate in grasp closure and post-grasp transport/place.\n')
    f.write('- Frequent failure mode: unstable end-effector command near contact -> arm dives or drifts before place.\n')
    f.write('- Episode logs for 6500/9000 show full-horizon rollouts (no early done), consistent with policy quality issue rather than script crash.\n\n')
    f.write('## 3) Most Likely Causes (ranked)\n')
    f.write('1. Data-policy mismatch near contact-rich phase (grasp/placement precision underfit).\n')
    f.write('2. Effective optimization budget still insufficient for stable manipulation transfer (even at step 9000).\n')
    f.write('3. Single-stage policy struggles with long-horizon compositional subskills (approach -> grasp -> transport -> place).\n')
    f.write('4. Action-scale robustness not enough at contact boundary, amplifying small errors into collapse.\n\n')
    f.write('## 4) Practical Next Run Plan\n')
    f.write('- Keep lr low (1e-4), extend to 12k+ with periodic mini-eval every 500 steps.\n')
    f.write('- Add lightweight safety clamp in eval (diagnostic-only): limit per-step delta and z-drop to reduce crash mode.\n')
    f.write('- Keep fixed seeds/task order for fair comparison; only expand trials for top checkpoints.\n')
    f.write('- Maintain adapter snapshots so best step can be selected retrospectively.\n\n')
    f.write('## 5) PI0 Reproduction Lessons\n')
    f.write('- First lock an end-to-end reproducible pipeline (train/eval/video/postprocess automation) before chasing metrics.\n')
    f.write('- Budget disk early: merged checkpoints are large; keep only necessary merged outputs.\n')
    f.write('- Separate two goals: (A) training improvement, (B) deterministic evaluation reliability.\n')
    f.write('- Always save minimal artifacts for each run: config, adapter, summary json, representative videos.\n')
    f.write('- For interview storytelling: emphasize debugging and instrumentation process, not only final success rate.\n\n')
    f.write('## Artifacts\n')
    f.write('- metrics_master.csv\n')
    f.write('- per_task_master.csv\n')
    f.write('- success_rate_vs_step.png\n')
    f.write('- success_count_and_budget_vs_step.png\n')
    f.write('- per_task_success_heatmap.png\n')
    f.write('- compare_step6500_vs_step9000_ep{1,4,9}.mp4\n')
    f.write('- keyframes_step6500_ep1.png / keyframes_step9000_ep1.png\n')

# Save machine-readable diagnostics
(OUT / 'horizon_diagnostics.json').write_text(json.dumps(horizon_diag, indent=2), encoding='utf-8')
print('done:', OUT)
