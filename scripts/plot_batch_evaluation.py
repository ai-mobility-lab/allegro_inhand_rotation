#!/usr/bin/env python3
"""Compare pear/cylinder evaluation groups from a batch manifest (no simulator)."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml

GROUPS = ['Pear baseline', 'Pear GQ', 'Cylinder GQ / cylinder cache', 'Cylinder GQ / pear cache']
LABELS = ['Pear\nbaseline', 'Pear\nGQ', 'Cylinder GQ\ncylinder cache', 'Cylinder GQ\npear cache']
COLORS = ['#64748b', '#2563eb', '#d97706', '#0f8c79']


def aggregate(episodes, horizon):
    truncated = episodes[episodes.truncated]
    return dict(episodes=len(episodes), mean_rotations=episodes.rotations.mean(),
                median_rotations=episodes.rotations.median(),
                mean_steps=episodes.episode_length_steps.mean(),
                median_steps=episodes.episode_length_steps.median(),
                at_least_one_turn_percent=100 * (episodes.rotations >= 1).mean(),
                contact_percent=100 * episodes.contact_mask_ratio.mean(),
                weighted_contact_percent=100 * (episodes.contact_mask_ratio * episodes.episode_length_steps / horizon).mean(),
                truncated_episodes=len(truncated), timeout_percent=100 * len(truncated) / len(episodes),
                truncated_contact_percent=100 * truncated.contact_mask_ratio.mean() if len(truncated) else None,
                early_drop_percent=100 * ((episodes.episode_length_steps <= 20) & episodes.terminated).mean())


def load_batch(batch):
    runs, episode_frames = [], []
    settings = set()
    for job in json.loads((batch / 'manifest.json').read_text()):
        folder = Path(job['output_dir'])
        summary = json.loads((folder / 'summary.json').read_text())
        if summary['status'] != 'complete':
            raise ValueError(f'Incomplete evaluation: {folder}')
        config = yaml.safe_load((folder / 'evaluation_config.yaml').read_text())
        training = yaml.safe_load((folder / 'config.yaml').read_text())
        with (folder / 'episodes.csv').open(newline='') as stream:
            data = list(csv.DictReader(stream))
        for row in data:
            for flag in ('terminated', 'truncated'):
                if row[flag] not in ('True', 'False'):
                    raise ValueError(f'Invalid boolean in {folder}: {row[flag]}')
                row[flag] = row[flag] == 'True'
            for metric in ('rotations', 'episode_length_steps', 'contact_mask_ratio'):
                row[metric] = float(row[metric])
                if not math.isfinite(row[metric]):
                    raise ValueError(f'Nonfinite metric in {folder}')
        episodes = pd.DataFrame(data)
        name = job['name']
        run_name = name.split('__')[0]
        if run_name.startswith('cylinder'):
            group = GROUPS[2] if job['grasp_cache'] == 'cylinder_default' else GROUPS[3]
        elif run_name.startswith('ycb_016_pear_baseline_'):
            group = GROUPS[0]
        elif run_name.startswith('ycb_016_pear_gq_10_'):
            group = GROUPS[1]
        else:
            raise ValueError(f'Unknown run group: {name}')
        run_id = int(run_name.rsplit('_', 1)[1])
        metadata = summary['metadata']
        horizon = metadata['max_episode_steps']
        settings.add((horizon, metadata['num_envs'], metadata['seed'], metadata['rotation_direction'],
                      config['task']['env']['object']['type'], config['task']['env']['baseObjScale']))
        values = aggregate(episodes, horizon)
        assert values['episodes'] == summary['completed_episodes'] == 100
        assert values['truncated_episodes'] == summary['truncated_episodes']
        expected = summary['metrics']['contact_mask_ratio']
        for actual, saved in [(values['mean_rotations'], summary['metrics']['rotations']['mean']),
                              (values['mean_steps'], summary['metrics']['episode_length_steps']['mean']),
                              (values['contact_percent']/100, expected['mean']),
                              (values['weighted_contact_percent']/100, expected['length_weighted_mean']),
                              (None if values['truncated_contact_percent'] is None else values['truncated_contact_percent']/100,
                               expected['truncated_mean'])]:
            assert actual is None and saved is None or math.isclose(actual, saved, abs_tol=1e-12)
        runs.append(dict(name=name, group=group, run=run_id, training_seed=training['seed'], **values))
        episodes['group'], episodes['run'], episodes['name'] = group, run_id, name
        episode_frames.append(episodes)
    assert len(settings) == 1, f'Evaluation settings differ: {settings}'
    assert horizon == 600, 'These comparison plots require the 600-step evaluation horizon'
    runs = pd.DataFrame(runs)
    assert len(runs) == 12 and runs.groupby('group').size().eq(3).all()
    episodes = pd.concat(episode_frames, ignore_index=True)
    groups = pd.DataFrame([dict(group=group, **aggregate(episodes[episodes.group == group], horizon)) for group in GROUPS])
    return runs, episodes, groups, settings.pop()


def save_figure(fig, output, name):
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'{name}.{suffix}', dpi=190, facecolor=fig.get_facecolor())
    plt.close(fig)


def overview(runs, groups, output):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5))
    panels = [('mean_rotations', 'Signed rotation', 'Net turns / episode', '{:.2f}'),
              ('mean_steps', 'Episode length', 'Control steps', '{:.0f}'),
              ('timeout_percent', 'Reached the 600-step timeout', 'Episodes (%)', '{:.1f}%'),
              ('contact_percent', 'Contact ratio · all episodes', 'Qualifying finger images (%)', '{:.1f}%'),
              ('weighted_contact_percent', 'Contact ratio · length weighted', 'Mean(contact × steps / 600) (%)', '{:.1f}%'),
              ('truncated_contact_percent', 'Contact ratio · truncated episodes', 'Qualifying finger images (%)', '{:.1f}%')]
    for ax, (metric, title, ylabel, fmt) in zip(axes.flat, panels):
        largest = max(runs[metric].max(), groups[metric].max())
        for i, (group, color) in enumerate(zip(GROUPS, COLORS)):
            rows = runs[runs.group == group].sort_values('run')
            values = rows[metric].to_numpy(float)
            pooled = groups.loc[groups.group == group, metric].iloc[0]
            ax.vlines(i, np.nanmin(values), np.nanmax(values), color=color, alpha=.3, lw=3)
            for offset, (_, row) in zip((-.15, 0, .15), rows.iterrows()):
                ax.scatter(i+offset, row[metric], color=color, s=55, alpha=.7, zorder=3)
                ax.annotate(str(row['run']), (i+offset, row[metric]), xytext=(5, 2), textcoords='offset points', fontsize=8, color=color)
            ax.scatter(i, pooled, marker='D', color=color, edgecolor='white', s=100, linewidth=1, zorder=4)
            ax.text(i, largest*1.14, fmt.format(pooled), ha='center', weight='bold', color=color, fontsize=12)
        ax.set(title=title, ylabel=ylabel, xticks=range(4), xticklabels=LABELS, ylim=(0, largest*1.28))
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle('Pear-object evaluation · 12 evaluations · 9 trained checkpoints · 1,200 episodes', fontsize=19, weight='bold', y=.98)
    fig.legend(handles=[Line2D([], [], marker='o', color='#64748b', ls='', label='Checkpoint result (labels 1–3)'),
                        Line2D([], [], marker='D', color='#64748b', ls='', label='Pooled episode mean / rate')],
               loc='lower center', bbox_to_anchor=(.5,.075), ncol=2, frameon=False)
    fig.text(.5,.045,'Each group: 3 checkpoints × 100 episodes. Vertical lines show checkpoint range, not confidence intervals.',ha='center',fontsize=10)
    counts = groups.set_index('group')['truncated_episodes']
    count_note = '; '.join(f'{label} n={counts[group]}' for label, group in zip(('baseline', 'pear GQ', 'cylinder-cache', 'pear-cache'), GROUPS))
    fig.text(.5,.022,'Truncated contact pools only timeout episodes: ' + count_note + '.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.115,1,.94),h_pad=2.5)
    save_figure(fig,output,'group_comparison')


def cache_comparison(runs, output):
    fig, axes = plt.subplots(2,2,figsize=(11,8.5))
    fields=[('mean_rotations','Mean net turns / episode'),('timeout_percent','Timeout episodes (%)'),
            ('weighted_contact_percent','Length-weighted contact (%)'),('early_drop_percent','Drops within 20 steps (%)')]
    colors=['#2563eb','#d97706','#7c3aed']
    deltas=[]
    for run in (1,2,3):
        a=runs[(runs.group==GROUPS[2])&(runs.run==run)].iloc[0]
        b=runs[(runs.group==GROUPS[3])&(runs.run==run)].iloc[0]
        deltas.append(dict(run=run,**{field:float(b[field]-a[field]) for field,_ in fields}))
    pd.DataFrame(deltas).to_csv(output/'cache_deltas.csv',index=False)
    for ax,(field,title) in zip(axes.flat,fields):
        for run,color in zip((1,2,3),colors):
            a=runs[(runs.group==GROUPS[2])&(runs.run==run)].iloc[0]
            b=runs[(runs.group==GROUPS[3])&(runs.run==run)].iloc[0]
            ax.plot([0,1],[a[field],b[field]],'-o',lw=2,color=color,label=f'Checkpoint {run}')
            ax.annotate(f'{a[field]:.2f}',(0,a[field]),xytext=(-8, -10 if field == 'early_drop_percent' and run == 1 else 3),textcoords='offset points',ha='right',fontsize=9,color=color)
            ax.annotate(f'{b[field]:.2f}',(1,b[field]),xytext=(8, -10 if field == 'weighted_contact_percent' and run == 1 else 3),textcoords='offset points',ha='left',fontsize=9,color=color)
        ax.set(title=title,xticks=[0,1],xticklabels=['Cylinder grasp cache','Pear grasp cache'],xlim=(-.3,1.3))
        ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Changing only the grasp cache for each cylinder-trained checkpoint',fontsize=16,weight='bold',y=.98)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False)
    fig.text(.5,.025,'Same checkpoint, pear test object, seed 42, 100 episodes per cache. Lines pair checkpoints, not individual episodes.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.11,1,.94),h_pad=2.5)
    save_figure(fig,output,'cylinder_cache_effect')


def distributions(episodes, output):
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for group,color in zip(GROUPS,COLORS):
        e=episodes[episodes.group==group]
        steps=np.arange(1,601)
        fraction=100*np.array([(e.episode_length_steps>=s).mean() for s in steps])
        axes[0].plot(steps,fraction,color=color,lw=2,label=group)
        values=np.sort(e.rotations)
        axes[1].step(values,100*np.arange(1,len(values)+1)/len(values),where='post',color=color,lw=2)
    axes[0].set(title='Fraction of episodes reaching each step',xlabel='Control step',ylabel='Episodes (%)',xlim=(1,600),ylim=(0,101))
    axes[1].set(title='Distribution of signed rotation',xlabel='Net turns / episode',ylabel='Cumulative episodes (%)',ylim=(0,101))
    axes[1].axvline(0,lw=.8,color='#94a3b8')
    for ax in axes: ax.grid(alpha=.18)
    fig.suptitle('Episode-level distributions · 300 episodes per group',fontsize=17,weight='bold',y=.98)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.15,1,.92))
    save_figure(fig,output,'episode_distributions')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    output=args.output_dir or args.input_dir/'visualizations'
    runs,episodes,groups,settings=load_batch(args.input_dir)
    output.mkdir(parents=True,exist_ok=True)
    runs.to_csv(output/'run_summary.csv',index=False)
    groups.to_csv(output/'group_summary.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold',
                         'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#ffffff'})
    overview(runs,groups,output)
    cache_comparison(runs,output)
    distributions(episodes,output)
    print(f'Validated {len(runs)} runs / {len(episodes)} episodes. Shared settings: {settings}')
    print(groups.to_string(index=False))
    print(f'Saved figures (PNG, SVG, PDF) and CSVs to {output.resolve()}')

if __name__=='__main__':
    main()
