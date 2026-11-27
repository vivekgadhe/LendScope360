import argparse
from pathlib import Path
from lendscope.audit import run_audit
from lendscope.preprocessing import run_preprocessing

def main():
    p = argparse.ArgumentParser(prog="lendscope")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--output-dir", type=Path, required=True)
    a.add_argument("--chunksize", type=int, default=100_000)
    c = sub.add_parser("preprocess")
    c.add_argument("--input", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--chunksize", type=int, default=100_000)
    args = p.parse_args()
    if args.cmd == "audit":
        out = run_audit(args.input, args.output_dir, args.chunksize)
        print(f"Audit complete: {out['row_count']:,} rows x {out['column_count']} columns")
    else:
        out = run_preprocessing(args.input, args.output, args.chunksize)
        print(f"Preprocessing complete: {out['rows_written']:,} rows")

if __name__ == "__main__":
    main()
