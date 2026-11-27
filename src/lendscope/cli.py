import argparse
from pathlib import Path

from lendscope.audit import run_audit
from lendscope.preprocessing import run_preprocessing


def main():
    parser = argparse.ArgumentParser(
        prog="lendscope",
        description="LendScope 360 data audit and preprocessing",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    audit = commands.add_parser("audit")

    audit.add_argument("--input", type=Path, required=True)
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.add_argument("--chunksize", type=int, default=100_000)
    audit.add_argument("--sample-size", type=int, default=50_000)

    preprocess = commands.add_parser("preprocess")

    preprocess.add_argument("--input", type=Path, required=True)
    preprocess.add_argument("--output", type=Path, required=True)
    preprocess.add_argument("--chunksize", type=int, default=100_000)

    args = parser.parse_args()

    if args.command == "audit":
        result = run_audit(
            args.input,
            args.output_dir,
            args.chunksize,
            args.sample_size,
        )

        print(
            f"Audit complete: {result['row_count']:,} rows "
            f"x {result['column_count']} columns"
        )

        print("Reports:", args.output_dir.resolve())

    else:
        result = run_preprocessing(
            args.input,
            args.output,
            args.chunksize,
        )

        print(
            f"Preprocessing complete: "
            f"{result['rows_written']:,} rows"
        )

        print(
            "Row reconciliation:",
            result["row_count_reconciled"],
        )


if __name__ == "__main__":
    main()
