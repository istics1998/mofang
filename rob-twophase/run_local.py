#!/usr/bin/env python3
"""Run rob-twophase and independently verify its solutions using 54 facelet geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent
FACES = 'URFDLB'
SOLVED = ''.join(f * 9 for f in FACES)
NORMALS = {'U': (0,1,0), 'R': (1,0,0), 'F': (0,0,1),
           'D': (0,-1,0), 'L': (-1,0,0), 'B': (0,0,-1)}
STICKERS = []
for f in FACES:
    for r in range(3):
        for c in range(3):
            pos = {'U': (c-1,1,r-1), 'R': (1,1-r,1-c), 'F': (c-1,1-r,1),
                   'D': (c-1,-1,1-r), 'L': (-1,1-r,c-1), 'B': (1-c,1-r,-1)}[f]
            STICKERS.append((pos, NORMALS[f]))
INDEX = {s: i for i, s in enumerate(STICKERS)}


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def rotate(v, n):
    cross = (n[1]*v[2]-n[2]*v[1], n[2]*v[0]-n[0]*v[2], n[0]*v[1]-n[1]*v[0])
    return tuple(n[i]*dot(n,v)-cross[i] for i in range(3))


def apply(state, sequence):
    tokens = re.findall(r"[URFDLB](?:2|')?", sequence)
    remainder = re.sub(r"[URFDLB](?:2|')?|[\s()]", '', sequence)
    if remainder:
        raise ValueError(f'Invalid moves: {sequence}')
    for token in tokens:
        n = NORMALS[token[0]]
        for _ in range(2 if token.endswith('2') else 3 if token.endswith("'") else 1):
            after = list(state)
            for i, (pos, normal) in enumerate(STICKERS):
                if dot(pos,n) == 1:
                    after[INDEX[(rotate(pos,n), rotate(normal,n))]] = state[i]
            state = ''.join(after)
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scramble', default="B U B' R F D L2 D U' B2 U' F2 D2 R2 U' F' B F' R' L'")
    p.add_argument('--count', type=int, default=100, help='Additional cases from upstream bench.cubes')
    p.add_argument('--ms', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not 0 <= args.count <= 10000 or args.ms < 1 or args.threads < 1:
        p.error('count must be 0..10000; ms and threads must be positive')
    for f in FACES:
        assert apply(SOLVED, f'{f} {f} {f} {f}') == SOLVED
        assert apply(SOLVED, f"{f} {f}'") == SOLVED
    cube = apply(SOLVED, args.scramble)
    assert len(cube) == 54 and all(cube.count(f) == 9 for f in FACES)
    cases = [cube] + (ROOT/'bench.cubes').read_text().splitlines()[:args.count]
    started = time.monotonic()
    proc = subprocess.run([str(ROOT/'twophase'), '-t', str(args.threads), '-s', '1',
                           '-m', str(args.ms), '-c'], cwd=ROOT,
                          input=''.join('solve '+c+'\n' for c in cases),
                          text=True, capture_output=True, check=True)
    out = ROOT/'local-results'
    out.mkdir(exist_ok=True)
    (out/'solver.stdout.txt').write_text(proc.stdout)
    (out/'solver.stderr.txt').write_text(proc.stderr)
    results = []
    for block in proc.stdout.split('Ready!')[1:]:
        match = re.search(r'^([0-9.]+)ms\s*\n(.+)\s+\((\d+)\)\s*$', block.strip(), re.M)
        if not match:
            if block.strip():
                raise RuntimeError(f'Unexpected solver response: {block}')
            continue
        ms, moves, length = match.groups()
        state = cases[len(results)]
        verified = apply(state, moves) == SOLVED
        results.append({'facelets':state,'solution':moves,'milliseconds':float(ms),
                        'axqt_length':int(length),'verified':verified})
        if not verified:
            raise RuntimeError(f'Incorrect solution at case {len(results)-1}')
    assert len(results) == len(cases), (len(results),len(cases))
    timings = [r['milliseconds'] for r in results]
    report = {'source':'https://github.com/efrantar/rob-twophase',
              'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'compile_flags':'-O3 -DAX -DQT', 'threads':args.threads,
              'search_budget_ms':args.ms,'cases':len(results),
              'all_verified':all(r['verified'] for r in results),
              'scramble':args.scramble,'example':results[0],
              'median_ms':statistics.median(timings), 'mean_ms':statistics.mean(timings),
              'min_ms':min(timings),'max_ms':max(timings),
              'p95_ms':sorted(timings)[max(0, int(.95*len(timings)) - 1)],
              'startup_and_batch_wall_seconds':round(time.monotonic()-started,3),
              'binary_sha256':hashlib.sha256((ROOT/'twophase').read_bytes()).hexdigest(),
              'results':results}
    (out/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'}, indent=2))
    print('All solutions independently verified. Results:',out)
    print('Timings measure computation, not robot movement. No physical robot is simulated.')


if __name__ == '__main__':
    main()
