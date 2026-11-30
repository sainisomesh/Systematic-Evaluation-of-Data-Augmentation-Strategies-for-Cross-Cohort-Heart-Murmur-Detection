"""Markdown report of the patient-level results from results/screening_metrics.csv (no models or data needed).

    python analysis/make_report.py [--results results] [--out results_reproduced]

One table per evaluation set, ranked by AUROC. AST models use a probability threshold of 0.5 for sensitivity,
specificity and F1; the retrained Challenge entries use their native decisions. Intervals are 95% patient bootstrap intervals.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = (
    ("circor", "murmur", "CirCor validation (murmur)"),
    ("phase_1", "triage", "Phase 1, clinician triage"),
    ("phase_2", "triage", "Phase 2, clinician triage (sampled pool)"),
    ("phase_1", "echo", "Phase 1, echocardiography"),
    ("phase_2", "echo", "Phase 2, echocardiography"),
)


def cell(row, metric, interval=False):
    value = f"{100 * row[metric]:.1f}"
    return f"{value} ({100 * row[metric + '_lo']:.1f}-{100 * row[metric + '_hi']:.1f})" if interval else value


def build(rows):
    rows = rows[rows.site == "all"]
    out = ["# Results report", "",
           "AUROC and AUPRC are threshold-free. Sensitivity, specificity and F1 use a threshold of 0.5 for AST models "
           "and native decisions for the Challenge entries. Values are percentages.", ""]
    for cohort, standard, title in SETS:
        part = rows[(rows.cohort == cohort) & (rows.standard == standard)].sort_values("auroc", ascending=False)
        if part.empty:
            continue
        first = part.iloc[0]
        out += [f"## {title}", "", f"{int(first.n_pos)} positive, {int(first.n_neg)} negative patients.", "",
                "| Rank | Experiment | AUROC (95% CI) | AUPRC | Sensitivity | Specificity | F1 |",
                "|---:|---|---|---:|---:|---:|---:|"]
        for rank, (_, r) in enumerate(part.iterrows(), 1):
            out.append(f"| {rank} | {r.experiment} | {cell(r, 'auroc', True)} | {cell(r, 'auprc')} | "
                       f"{cell(r, 'sensitivity')} | {cell(r, 'specificity')} | {cell(r, 'f1')} |")
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "results_reproduced")
    args = parser.parse_args()
    rows = pd.read_csv(args.results / "screening_metrics.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(build(rows) + "\n")
    print(f"Wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
