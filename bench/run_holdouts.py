"""Rebuild one complete ten-seed holdout archive with the selected protocol."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from repeated import SETS
from summarize import ROOT, collect, summarize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',default='.cache')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    script='repeated.py' if args.pilot else 'confirm.py'
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as work:
        flags=['--cache',args.cache,'--out',work]
        for method,names in SETS.items():
            for name in names:
                big = method=='MMTPL' and name in ('SARCOS','RF1')
                extra = ['--limit','2000'] if big else []
                subprocess.run([sys.executable,here/script,method,name,*flags,*extra],check=True)
                if big and not args.pilot:
                    subprocess.run([sys.executable,here/'large.py',name,*flags],check=True)
        ROOT.mkdir(exist_ok=True)
        collect(work, 'pilot.csv' if args.pilot else 'holdouts.csv')
    if not args.pilot:
        summarize()


if __name__=='__main__':
    main()
