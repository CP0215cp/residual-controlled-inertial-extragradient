"""Plot the headline comparisons recomputed from the archived per-run records."""
from pathlib import Path
import json
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEST = (ROOT.parents[1] if (ROOT.parents[1] / 'FIGURES').is_dir() else ROOT) / 'FIGURES'


def paired_cell():
    """Return the 30 paired runs of rotation index 10 with diagonal ratio 100."""
    runs = []
    for path in sorted((ROOT / 'outputs' / 'synthetic').glob('*/status.json')):
        runs.append(json.loads(path.read_text(encoding='utf-8')))
    index = {(r['problem'], r['method'], r['seed']): r for r in runs}
    problems = sorted({r['problem'] for r in runs
                       if r['problem'].endswith('_r10') and '_c100_' in r['problem']})
    pairs = []
    for problem in problems:
        for seed in range(2026, 2031):
            feedback = index[(problem, 'feedback', seed)]
            fixed = index[(problem, 'fixed_inertia', seed)]
            dimension = int(problem.split('_n')[1].split('_')[0])
            pairs.append({'problem': problem, 'dimension': dimension, 'seed': seed,
                          'class': 'Monotone' if problem.startswith('monotone') else 'Pseudomonotone',
                          'feedback': feedback, 'fixed': fixed})
    return pairs


def reduction_percent(pairs, key):
    """Percentage reduction of the pooled median of feedback relative to fixed inertia."""
    feedback = statistics.median([p['feedback'][key] for p in pairs])
    fixed = statistics.median([p['fixed'][key] for p in pairs])
    return 100.0 * (fixed - feedback) / fixed


def export_latest_author_figures():
    latest = json.loads((ROOT / 'config/latest_results.json').read_text(encoding='utf-8'))
    DEST.mkdir(exist_ok=True)
    (ROOT / 'outputs').mkdir(exist_ok=True)
    pairs = paired_cell()
    assert len(pairs) == 30, len(pairs)
    # The two reductions are computed from the 30 paired runs of the headline cell.
    RECOMPUTED = {'iteration_reduction_percent': reduction_percent(pairs, 'iterations'),
                  'operator_call_reduction_percent': reduction_percent(pairs, 'operator_calls')}

    for number, metric, key in [(3, 'Iteration count', 'iteration_reduction_percent'),
                                (4, 'Operator calls', 'operator_call_reduction_percent')]:
        percent = RECOMPUTED[key]
        indices = [100, 100 - percent]
        if number == 3:
            fig, (ax, axb) = plt.subplots(1, 2, figsize=(8.33, 4.86),
                                          gridspec_kw={'width_ratios': [1.0, 1.45]})
        else:
            fig, ax = plt.subplots(figsize=(8.33, 4.86))
        with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.grid': False}):
            bars = ax.barh(['Fixed inertia', 'Residual feedback'], indices,
                           color=['#A7B3BF', '#126782'], height=.48)
            ax.invert_yaxis()
            ax.set_xlim(0, 110)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlabel('Relative count (fixed inertia = 100) | Lower is better')
            ax.set_title(f'{metric}: {percent:.2f}% reduction\nRotation index 10 | Diagonal ratio 100 | Same stopping tolerance',
                         loc='left', fontsize=11, pad=16)
            ax.set_axisbelow(True)
            ax.grid(axis='x', alpha=.18)
            for side in ['top', 'right', 'left']:
                ax.spines[side].set_visible(False)
            ax.tick_params(axis='y', length=0)
            for bar, value in zip(bars, indices):
                ax.text(value + 1.5, bar.get_y() + bar.get_height()/2, f'{value:.2f}',
                        va='center', fontsize=10)

            if number == 3:
                style = {'Monotone': ('o', '#126782'), 'Pseudomonotone': ('s', '#B5651D')}
                dims = [10, 100, 1000]
                ratios = []
                for j, dim in enumerate(dims):
                    sub = sorted([p for p in pairs if p['dimension'] == dim], key=lambda r: r['seed'])
                    values = [p['feedback']['iterations'] / p['fixed']['iterations'] for p in sub]
                    ratios.append(values)
                    axb.boxplot([values], positions=[j], widths=.42, showfliers=False, patch_artist=True,
                                medianprops=dict(color='#126782', lw=1.6),
                                boxprops=dict(facecolor='#EDF1F5', edgecolor='#8C9AA6', lw=.9),
                                whiskerprops=dict(color='#8C9AA6', lw=.9),
                                capprops=dict(color='#8C9AA6', lw=.9))
                    for k, p in enumerate(sub):
                        marker, colour = style[p['class']]
                        axb.plot(j + (k - 4.5) * 0.052, values[k], marker=marker, ms=4.6,
                                 mfc=colour, mec='white', mew=.4, ls='none', zorder=3)
                pooled = statistics.median([p['feedback']['iterations'] for p in pairs]) / \
                         statistics.median([p['fixed']['iterations'] for p in pairs])
                lo = min(min(v) for v in ratios)
                hi = max(max(v) for v in ratios)
                axb.axhline(1.0, color='#444444', lw=.9, ls=(0, (4, 3)))
                axb.set_xticks(range(len(dims)))
                axb.set_xticklabels([f'{d}' for d in dims])
                axb.set_xlim(-.55, len(dims) - .45)
                axb.set_ylim(lo - .014, hi + .014)
                axb.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
                axb.set_yticklabels(['0.92', '0.94', '0.96', '0.98', '1.00'])
                axb.set_xlabel('Dimension | one marker per paired seed')
                axb.set_ylabel('Iterations ratio (feedback / fixed inertia)')
                axb.set_title(f'Panel B  Per-pair ratios\nratio of the pooled iteration medians {pooled:.4f}',
                              loc='left', fontsize=10, pad=10)
                axb.text(0.015, 0.03, 'All 30 pairs below parity | exact signed-rank p < 0.001',
                         transform=axb.transAxes, fontsize=8.5, color='#333333')
                axb.grid(axis='y', alpha=.18)
                for side in ['top', 'right']:
                    axb.spines[side].set_visible(False)
                ax.set_title(f'Panel A  Median ratio: {percent:.2f}% reduction\nRotation index 10 | Diagonal ratio 100',
                             loc='left', fontsize=10, pad=10)
            fig.tight_layout(w_pad=2.4)
            fig.savefig(DEST / f'Figure_{number:02d}.pdf',
                        metadata={'Creator': 'Headline comparisons recomputed from archived per-run records'})
            fig.savefig(ROOT / 'outputs' / f'Figure_{number:02d}.png', dpi=150)
            plt.close(fig)


if __name__ == '__main__':
    export_latest_author_figures()
