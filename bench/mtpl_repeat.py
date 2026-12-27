"""Drive the MATLAB MTPL solver on exactly the Python SARCOS row indices."""
import argparse
import csv
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import numpy as np
from scipy.io import savemat


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--octave',default='octave-cli')
    ap.add_argument('--out',type=Path,default=Path('results/mtpl_repeat.csv'))
    ap.add_argument('--seeds',nargs='+',type=int,default=[30270,60270])
    ap.add_argument('--repeats',type=int,default=10)
    args=ap.parse_args()
    seeds=[b+i for b in args.seeds for i in range(args.repeats)]
    if not seeds or len(set(seeds))!=len(seeds):
        ap.error('Use non-overlapping seed ranges and positive repeats')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as tmp:
        orders=[]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            orders.append([rng.permutation(1000)+1 for _ in range(7)])
        path=Path(tmp)/'splits.mat'
        savemat(path,{'order':np.array(orders),'seeds':np.array(seeds,dtype=float)})
        env=dict(os.environ,MTPL_SPLITS=str(path),MTPL_CSV=str(args.out.resolve()),
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        code="addpath('bench'); mtpl_repeat_run(getenv('MTPL_SPLITS'),getenv('MTPL_CSV'));"
        run([args.octave,'-qf','--eval',code],env=env,
            cwd=Path(__file__).resolve().parents[1],check=True)
    with args.out.open(newline='') as f:
        rows=list(csv.DictReader(f))
    if [int(r['seed']) for r in rows]!=seeds:
        raise RuntimeError('Incomplete output')


if __name__=='__main__':
    main()
