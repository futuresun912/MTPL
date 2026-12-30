"""Run offline solver checks or verify the complete v19 experiment tables."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
KERNELS = {'EDGE': 'edge_ops', 'PROX': 'proximal', 'FACTOR': 'fast_factor',
           'WEBER': 'weber', 'RATING_COV': 'ratings14_cov'}
STUDIES = {'ratings19': 'computer', 'river19': 'rf', 'structure19': 'structure'}


def backend(build):
    for name, source in KERNELS.items():
        key = 'MTPL_'+name+'_LIB'
        if build is None:
            os.environ.pop(key, None)
            continue
        lib = Path(build)/(source+'.so')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3',
                        '-ffp-contract=off', '-fPIC', '-shared',
                        str(HERE/(source+'.cpp')), '-o', str(lib)], check=True)
        os.environ[key] = str(lib)


def script(stem, *options):
    original = sys.argv
    sys.argv = [str(HERE/(stem+'.py')), *map(str, options)]
    print('Checking', stem, *options, flush=True)
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
    finally:
        sys.argv = original
    print('PASS', stem, flush=True)


def audit_tpe(root, replay):
    from audit_tuning import check, read, study
    from sharing17 import strings

    summary = []
    for method in ('MMTPL', 'MTPL'):
        path = root/f'{method}_Computer_{method}_1920270.csv'
        summary.extend(study(path, 10))
        rows = read(path)
        trials = read(path.with_name(path.stem+'_trials.csv'))
        check(len(rows) == 40 and len(trials) == 140 and
              all(int(r['reused']) == int(method == 'MMTPL') for r in rows),
              'Wrong stage count, search budget or reuse mode')
        if replay:
            from tune import load, experiment
            fitted, log = experiment(load('Computer', '.cache'), method, 'Computer',
                                     method, 1920270, 6)
            for old, new in ((rows[:4], fitted), (trials[:14], log)):
                def strip(a):
                    return [{k: v for k, v in r.items() if not k.endswith('_s')} for r in a]
                check(strip(old) == strip(strings(new)), 'Tuning replay mismatch')
    check(strings(summary) == read(root/'tuning_summary.csv'), 'Tuning summary mismatch')
    print('PASS tuning', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument('--audit', type=Path, help='read experiment CSVs without data')
    command.add_argument('--replay', type=Path, help='audit and refit first seeds with data')
    parser.add_argument('--native', action='store_true', help='compile optional Linux C++ kernels')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Checks require assertions. Disable Python optimization.')
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    root = args.audit or args.replay
    if root:
        root = root.resolve()
    os.chdir(HERE.parent)
    with TemporaryDirectory() as build:
        backend(build if args.native else None)
        import numpy, scipy, sklearn
        print(sys.version, 'NumPy', numpy.__version__, 'SciPy', scipy.__version__,
              'scikit-learn', sklearn.__version__, 'native', args.native, flush=True)
        if root:
            for name, subdir in STUDIES.items():
                script(name, '--replay' if args.replay else '--audit', '--out', root/subdir)
            audit_tpe(root/'tuning', args.replay)
        else:
            import optuna
            print('Optuna', optuna.__version__, flush=True)
            for stem in ('ratings18', 'half18', 'speed18', 'structure18', *STUDIES):
                script(stem, '--check')
            for path in sorted(HERE.glob('test_*.py')):
                script(path.stem)
    print('All checks passed.', flush=True)


if __name__ == '__main__':
    main()
