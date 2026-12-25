#!/usr/bin/env python3
"""Build every table, plot and number used in the paper from results/."""
import json, os
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
G = 'paper/generated'; os.makedirs(G, exist_ok=True)
ALGOS = ['std', 'pdq', 'ips4o', 'spread', 'quick', 'radix']
NAME = {'std':'std::sort','pdq':'pdqsort','ips4o':'IPS4o','spread':'spreadsort','quick':'quicksort (ours)','radix':'LSD radix (ours)',
        'quick_nomed3':'quicksort, no median-of-3','quick_noins':'quicksort, no insertion cutoff','radix_noskip':'radix, no pass skipping',
        'radix_b8':'radix, 8-bit digits','radix_b11':'radix, 11-bit digits','radix_b16':'radix, 16-bit digits','pdq_branchy':'pdqsort, branching partition'}
cols = ['type','dist','n','seed','algo','rep','ns']
def load(p): return pd.read_csv(p, names=cols)
def label(d): return os.path.basename(d[5:]).replace('_', r'\_') if d.startswith('file:') else d
def write(name, header, rows):
    t = r'\begin{tabular}{l' + 'r' * (len(header) - 1) + r'}\toprule ' + ' & '.join(header) + r'\\\midrule ' + \
        ''.join(' & '.join(r) + r'\\ ' for r in rows) + r'\bottomrule\end{tabular}'
    open(f'{G}/{name}.tex', 'w').write(t)
def best(vals, fmt='{:.1f}'):
    m = min(vals); return [(r'\textbf{%s}' if v == m else '%s') % fmt.format(v) for v in vals]

df = load('results/main.csv')
med = df.groupby(['type','dist','n','seed','algo']).ns.median().unstack('algo')[ALGOS]
iqr = df.groupby(['type','dist','n','seed','algo']).ns.agg(lambda x: (x.quantile(.75) - x.quantile(.25)) / x.median())
big = med.xs(1 << 23, level='n').groupby(level=['type','dist']).median() / 1e6
for t in ['u32','u64','rec']:
    write(f'main_{t}', ['Input'] + [NAME[a].replace(' (ours)', '*') for a in ALGOS],
          [[label(d)] + best(list(r)) for d, r in big.loc[t].iterrows()])

# Paired Wilcoxon on log times against std::sort, Holm-corrected
def holm(p):
    order = np.argsort(p); out = np.empty(len(p)); run = 0
    for i, j in enumerate(order): run = max(run, min(1, (len(p) - i) * p[j])); out[j] = run
    return out
comps = [(a, 'std') for a in ALGOS[1:]] + [('radix','ips4o'), ('ips4o','pdq'), ('radix','spread')]
ps = [wilcoxon(np.log(med[a]), np.log(med[b])).pvalue for a, b in comps]
rows = []
for (a, b), p in zip(comps, holm(ps)):
    s = med[b] / med[a]
    rows.append([NAME[a], NAME[b], f'{np.exp(np.log(s).mean()):.2f}', f'{(s > 1).sum()}/{len(s)}', f'${p:.1e}$'])
write('stats', ['A','B','speedup of A','A wins','Holm $p$'], rows)

# Scaling (uniform u64) with fitted exponent
s = med.xs(('u64','uniform'), level=('type','dist')).groupby(level='n').median()
plt.figure(figsize=(6, 3.6)); rows = []
for a in ALGOS:
    plt.loglog(s.index, s[a] / 1e9, marker='o', label=NAME[a])
    rows.append([NAME[a], f'{np.polyfit(np.log(s.index), np.log(s[a]), 1)[0]:.3f}'] + [f'{v / n:.1f}' for n, v in s[a].items()])
plt.xlabel('number of keys n'); plt.ylabel('time (s)'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f'{G}/scaling.pdf'); plt.savefig('results/scaling.png', dpi=150)
write('scaling', ['Algorithm','exponent'] + [f'$2^{{{int(np.log2(n))}}}$' for n in s.index], rows)

plt.figure(figsize=(6, 3.4)); ratio = med.div(med.min(axis=1), axis=0); tau = np.linspace(1, 5, 300)
for a in ALGOS: plt.plot(tau, [(ratio[a] <= x).mean() for x in tau], label=NAME[a])
plt.xlabel(r'time / best time ($\tau$)'); plt.ylabel('fraction of instances'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(f'{G}/profile.pdf')

ab = load('results/ablation.csv').groupby(['algo','dist']).ns.median().unstack() / 1e6
order = ['quick','quick_nomed3','quick_noins','radix','radix_noskip','radix_b8','radix_b11','radix_b16','pdq','pdq_branchy']
write('ablation', ['Variant'] + list(ab.columns), [[NAME[a]] + [f'{v:.0f}' for v in ab.loc[a]] for a in order])

cg = json.load(open('results/cachegrind.json')); rows = []
for d in ['uniform','zipf','nearly']:
    base = cg[d + '/none']
    for a in ALGOS:
        v = {k: (cg[d + '/' + a][k] - base[k]) / (1 << 20) for k in base}
        rows.append([d, NAME[a], f"{v['I']:.0f}", f"{v['D1']:.2f}", f"{v['LL']:.2f}", f"{v['BM']:.2f}"])
write('cachegrind', ['Input','Algorithm','instr.','D1 miss','LL miss','br. mispred.'], rows)

m = json.load(open('results/machine.json')); t = json.load(open('results/tuned.json'))
open(f'{G}/macros.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in {
    'CPU': m['cpu'], 'Cores': m['cores'], 'Compiler': m['gxx'].replace('_', r'\_'), 'OS': m['os'].replace('_', r'\_'),
    'Cutoff': t['QS_CUTOFF'], 'RadixBits': t['RADIX_BITS'], 'Instances': len(med), 'MedianIQR': f'{100 * iqr.median():.1f}'}.items()))

# Real data
rd = load('results/real.csv')
rm_ = rd.groupby(['type','dist','n','seed','algo']).ns.median().unstack('algo')[ALGOS]
rbig = rm_.xs(1 << 21, level='n').groupby(level=['dist']).median() / 1e6
short = lambda d: os.path.basename(d).split('_raw')[0]
write('real', ['Key set'] + [NAME[a].replace(' (ours)', '*') for a in ALGOS], [[short(d)] + best(list(r)) for d, r in rbig.iterrows()])
rc = [(a, 'std') for a in ALGOS[1:]]
rows = []
for (a, b), p in zip(rc, holm([wilcoxon(np.log(rm_[a]), np.log(rm_[b])).pvalue for a, b in rc])):
    s_ = rm_[b] / rm_[a]
    rows.append([NAME[a], f'{np.exp(np.log(s_).mean()):.2f}', f'{(s_ > 1).sum()}/{len(s_)}', f'${p:.1e}$'])
write('realstats', ['Algorithm','speedup over std::sort','wins','Holm $p$'], rows)
# Speedup over std::sort by size and by distribution (synthetic)
sp = med.rdiv(med['std'], axis=0)
for lvl, name in [('n', 'by_size'), ('dist', 'by_dist'), ('type', 'by_type')]:
    g_ = np.exp(np.log(sp).groupby(level=lvl).mean())
    write(name, [lvl] + [NAME[a].replace(' (ours)', '*') for a in ALGOS[1:]],
          [[f'$2^{{{int(np.log2(k))}}}$' if lvl == 'n' else label(k)] + [f'{r[a]:.2f}' for a in ALGOS[1:]] for k, r in g_.iterrows()])
    if lvl == 'dist':
        g_[ALGOS[1:]].rename(columns=NAME).plot.bar(figsize=(6.5, 3.2), width=.85)
        plt.axhline(1, color='k', lw=.8); plt.ylabel('speedup over std::sort'); plt.xlabel(''); plt.yscale('log'); plt.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.savefig(f'{G}/by_dist.pdf')
print(rbig.round(2).to_string()); print(open(f'{G}/realstats.tex').read())
for n_ in ['by_size','by_dist','by_type']: print(open(f'{G}/{n_}.tex').read())

# Plain summary for reading
print(big.round(1).to_string()); print(); print(open(f'{G}/stats.tex').read().replace(r'\\ ', '\n'))
print(open(f'{G}/scaling.tex').read().replace(r'\\ ', '\n')); print(ab.round(0).to_string())
for k, v in cg.items():
    b = cg[k.split('/')[0] + '/none']; print(k, {x: round((v[x] - b[x]) / (1 << 20), 2) for x in v})
print('IQR', iqr.median())
