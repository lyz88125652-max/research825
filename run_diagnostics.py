#!/usr/bin/env python3
"""長さのみの分類器・取得元別の補助分析（主実験とは別保存）。"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/diagnostics.yaml')
    parser.add_argument('--tasks',nargs='+',choices=['length','sources'],default=['length','sources'])
    parser.add_argument('--analysis-id',default='length_and_sources')
    args=parser.parse_args(argv)
    if not args.analysis_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.analysis_id):
        parser.error('analysis-idは英数字・_・-だけで指定してください。')
    output=ROOT/'analyses_multi_label'/args.run_dir.name/args.analysis_id
    try:
        from multi_label_pipeline.diagnostics import run_diagnostics
        result=run_diagnostics(args.run_dir,ROOT,args.config,output,args.tasks)
        print('Saved:',result);return 0
    except (ValueError,ImportError,OSError,KeyError) as error:
        print('Error:',error,file=sys.stderr);return 1


if __name__=='__main__': sys.exit(main())
