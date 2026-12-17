"""Run five-fold comparisons and export the public Streamlit model bundle."""
import argparse
from pathlib import Path
from benchmark import benchmark

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts'/'fivefold')
    parser.add_argument('--days',type=int,nargs='+',default=[60,120,180,210])
    parser.add_argument('--quick',action='store_true',help='Synthetic/small-grid verification only, not a publishable benchmark')
    args=parser.parse_args()
    model,training,report=benchmark(args.data_dir,args.output_dir,tuple(args.days),args.quick)
    from export_demo import export_bundle
    export_bundle(model,training,report,ROOT/'demo')
    from build_browser_app import build
    build()

if __name__=='__main__':main()
