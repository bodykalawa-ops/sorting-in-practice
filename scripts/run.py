#!/usr/bin/env python3
"""Tune on training inputs, then measure on held-out inputs. Resumable: finished runs are skipped."""
import csv, glob, json, math, os, platform, subprocess, sys, time, statistics as st
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
os.makedirs('results', exist_ok=True)
ALGOS = ['std', 'pdq', 'ips4o', 'spread', 'quick', 'radix']
TYPES = ['u32', 'u64', 'rec']
DISTS = ['uniform', 'zipf', 'nearly', 'few', 'sorted', 'reverse']
SIZES = [1 << 14, 1 << 17, 1 << 20, 1 << 23]
TEST_SEEDS, TRAIN_SEED, REPS = [101, 102], 1, 5
T0, BUDGET = time.time(), float(os.environ.get('BUDGET', 1e9))

def bench(t, d, n, seed, algos, env=None):
    out = subprocess.run(['./bench', 'run', t, d, str(n), str(seed), str(REPS), ','.join(algos)],
                         check=True, capture_output=True, text=True, env={**os.environ, **(env or {})}).stdout
    return [l.split(',') for l in out.split()]

def cached(path, jobs):
    done = set()
    if os.path.exists(path):
        done = {tuple(r[:4]) + (r[4],) for r in csv.reader(open(path))}
    for t, d, n, s, algos in jobs:
        todo = [a for a in algos if (t, d, str(n), str(s), a) not in done]
        if not todo: continue
        if time.time() - T0 > BUDGET: print('budget reached'); sys.exit(0)
        rows = bench(t, d, n, s, todo)
        with open(path, 'a', newline='') as f: csv.writer(f).writerows(rows)

def real_files():   # SOSD binaries placed in data/ are picked up automatically
    for f in sorted(glob.glob('data/*_uint32')) + sorted(glob.glob('data/*_uint64')):
        yield ('u32' if f.endswith('32') else 'u64'), 'file:' + f

# 1. Tuning (training seed only)
if not os.path.exists('results/tuned.json'):
    tuned = {}
    for param, prefix, values in [('QS_CUTOFF', 'quick_c', [8, 16, 24, 32, 48, 64, 96, 128]), ('RADIX_BITS', 'radix_b', [8, 11, 16])]:
        cached('results/train.csv', [(t, d, n, TRAIN_SEED, [prefix + str(v) for v in values])
               for t in TYPES for d in DISTS for n in (1 << 16, 1 << 21)])
        times = {}
        for r in csv.reader(open('results/train.csv')):
            if r[4].startswith(prefix): times.setdefault((r[4], r[0], r[1], r[2]), []).append(int(r[6]))
        score = {v: sum(math.log(st.median(x)) for k, x in times.items() if k[0] == prefix + str(v)) for v in values}
        tuned[param] = str(min(score, key=score.get))
    json.dump(tuned, open('results/tuned.json', 'w'))
os.environ.update(json.load(open('results/tuned.json')))
print('tuned', json.load(open('results/tuned.json')))
# 2. Main experiment (held-out seeds and sizes)
cached('results/main.csv', [(t, d, n, s, ALGOS) for n in SIZES for t in TYPES for d in DISTS for s in TEST_SEEDS])
cached('results/main.csv', [(t, d, n, s, ALGOS) for t, d in real_files() for n in SIZES for s in TEST_SEEDS])
# 2b. Real flight keys (file order kept; two different windows per size)
cached('results/real.csv', [('u32' if f.endswith('32') else 'u64', 'file:' + f, n, s, ALGOS)
       for f in sorted(glob.glob('data/flights/*')) for n in (1 << 14, 1 << 17, 1 << 20, 1 << 21) for s in TEST_SEEDS])
# 3. Ablation
abl = ['quick', 'quick_nomed3', 'quick_noins', 'radix', 'radix_noskip', 'radix_b8', 'radix_b11', 'radix_b16', 'pdq', 'pdq_branchy']
os.environ['MALLOC_MMAP_THRESHOLD_'] = '131072'   # same allocator behaviour for every variant
cached('results/ablation.csv', [('u64', d, 1 << 22, 101, abl) for d in DISTS])
del os.environ['MALLOC_MMAP_THRESHOLD_']
# 4. Simulated cache misses and branch mispredictions
if not os.path.exists('results/cachegrind.json'):
    res = {}
    for d in ['uniform', 'zipf', 'nearly']:
        for a in ['none'] + ALGOS:
            if time.time() - T0 > BUDGET: sys.exit(0)
            err = subprocess.run(['valgrind', '--tool=cachegrind', '--cache-sim=yes', '--branch-sim=yes',
                '--I1=32768,8,64', '--D1=32768,8,64', '--LL=8388608,16,64', '--cachegrind-out-file=/dev/null',
                './bench_cg', 'once', 'u64', d, str(1 << 20), '101', a], capture_output=True, text=True).stderr
            v = {}
            for line in err.splitlines():
                for key, tag in [('D1', 'D1  misses:'), ('LL', 'LLd misses:'), ('BM', 'Mispredicts:'), ('I', 'I refs:')]:
                    if tag in line: v[key] = int(line.split(tag)[1].split()[0].replace(',', ''))
            assert len(v) == 4, err
            res[d + '/' + a] = v
    json.dump(res, open('results/cachegrind.json', 'w'))
cpu = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')]
json.dump({'cpu': cpu[0], 'cores': len(cpu), 'os': platform.platform(),
           'gxx': subprocess.check_output(['g++', '--version'], text=True).split('\n')[0]}, open('results/machine.json', 'w'))
print('ALL DONE')
