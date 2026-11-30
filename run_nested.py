#!/usr/bin/env python3
"""2026-11-30 plan: python run_nested.py --config config.yaml --run-id 20261130"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--stage',choices=['prepare','run','report'],default='run')
    parser.add_argument('--outer-folds',type=int,nargs='+',help='Run only these 1-based outer folds; same config and run-id resume completed fits.')
    args=parser.parse_args(argv)
    try:
        from multi_label_pipeline.config import load_config
        from multi_label_pipeline.workflow import run
        cfg=load_config(args.config,ROOT)
        if args.stage!='run' and args.outer_folds:raise ValueError('--outer-folds is available only with --stage run.')
        folder=run(cfg,ROOT,args.config,args.run_id,args.stage,args.outer_folds)
        print('Saved:',folder)
        return 0
    except (ValueError,ImportError,OSError,KeyError) as e:
        print('Error:',e,file=sys.stderr)
        return 1


if __name__=='__main__':sys.exit(main())
