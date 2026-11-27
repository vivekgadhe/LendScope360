from pathlib import Path
import json
import pandas as pd
from lendscope.io import iter_csv_chunks

def run_audit(input_path: Path, output_dir: Path, chunksize: int = 100_000) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, columns, dtypes = 0, None, {}
    missing, numeric = {}, {}
    categorical = {}
    for chunk in iter_csv_chunks(input_path, chunksize):
        rows += len(chunk)
        if columns is None:
            columns = list(chunk.columns)
            dtypes = {c: str(chunk[c].dtype) for c in columns}
            missing = {c: 0 for c in columns}
        for c in columns:
            missing[c] += int(chunk[c].isna().sum())
            if pd.api.types.is_numeric_dtype(chunk[c]):
                s = chunk[c].dropna()
                if len(s):
                    a = numeric.setdefault(c, {"min": float(s.min()), "max": float(s.max()), "sum": 0.0, "count": 0})
                    a["min"] = min(a["min"], float(s.min()))
                    a["max"] = max(a["max"], float(s.max()))
                    a["sum"] += float(s.sum())
                    a["count"] += int(s.count())
            else:
                counts = chunk[c].astype("string").fillna("<MISSING>").value_counts()
                bucket = categorical.setdefault(c, {})
                for k, v in counts.items():
                    bucket[str(k)] = bucket.get(str(k), 0) + int(v)
    if columns is None:
        raise ValueError("CSV is empty or has no readable columns")
    profile = []
    for c in columns:
        n = numeric.get(c)
        profile.append({
            "column": c, "dtype_first_chunk": dtypes[c],
            "missing_count": missing[c],
            "missing_pct": round(missing[c] * 100 / rows, 4) if rows else 0,
            "numeric_min": n["min"] if n else None,
            "numeric_max": n["max"] if n else None,
            "numeric_mean": n["sum"] / n["count"] if n and n["count"] else None,
            "distinct_values_observed": len(categorical[c]) if c in categorical else None
        })
    summary = {
        "source_file": Path(input_path).name, "row_count": rows,
        "column_count": len(columns), "columns": columns, "chunksize": chunksize,
        "notes": ["Distinct categorical values are tracked in memory; high-cardinality columns may be expensive.",
                  "This initial audit does not calculate global exact duplicate counts."]
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(profile).to_csv(output_dir / "column_profile.csv", index=False)
    pd.DataFrame([{"column": c, "missing_count": missing[c],
                   "missing_pct": round(missing[c] * 100 / rows, 4) if rows else 0}
                  for c in columns]).sort_values("missing_pct", ascending=False).to_csv(output_dir / "missing_values.csv", index=False)
    report = ["# Data Audit Report", "", f"- Source: `{Path(input_path).name}`",
              f"- Rows: {rows:,}", f"- Columns: {len(columns)}", "",
              "## Highest missingness", "",
              pd.DataFrame(profile).sort_values("missing_pct", ascending=False).head(25).to_markdown(index=False),
              "", "## Notes", "- No rows are deleted.", "- Missing values are not automatically imputed.",
              "- Business definitions and modelling eligibility are addressed in later phases."]
    (output_dir / "audit_report.md").write_text("\n".join(report), encoding="utf-8")
    return summary
