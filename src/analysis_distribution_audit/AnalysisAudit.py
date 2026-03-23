from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGET_COLUMN = "dice_score_mean"
SPLIT_FILES = {
    "train": "train.csv",
    "val": "val.csv",
    "test": "test.csv",
}


@dataclass
class OutlierStats:
    lower: float
    upper: float
    count: int
    indices: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exploratory target distribution audit for dice_score_mean."
    )
    parser.add_argument(
        "--partitions-dir",
        type=Path,
        default=Path("data/partitions"),
        help="Directory containing train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis_distribution_audit"),
        help="Directory where reports and figures are saved.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Number of bins for histogram plots.",
    )
    return parser.parse_args()


def load_split_dataframe(file_path: Path, split_name: str) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing split file: {file_path}")

    df = pd.read_csv(file_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Column '{TARGET_COLUMN}' not found in {file_path}")

    df = df.copy()
    df["split"] = split_name
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    return df


def summarize_target(df: pd.DataFrame) -> pd.Series:
    series = df[TARGET_COLUMN]
    return pd.Series(
        {
            "count": int(series.count()),
            "missing": int(series.isna().sum()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "q50": float(series.quantile(0.50)),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max()),
        }
    )


def detect_iqr_outliers(series: pd.Series) -> OutlierStats:
    clean = series.dropna()
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (series < lower) | (series > upper)
    indices = [int(i) for i in series[mask].index.tolist()]
    return OutlierStats(
        lower=float(lower),
        upper=float(upper),
        count=int(mask.sum()),
        indices=indices,
    )


def create_split_histograms(df: pd.DataFrame, output_path: Path, bins: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    splits = ["train", "val", "test"]

    for ax, split in zip(axes, splits):
        subset = df.loc[df["split"] == split, TARGET_COLUMN].dropna()
        ax.hist(
            subset,
            bins=bins,
            range=(0.0, 1.0),
            color="#1f77b4",
            alpha=0.8,
            edgecolor="black",
        )
        ax.set_title(f"{split.capitalize()} ({len(subset)} samples)")
        ax.set_xlabel(TARGET_COLUMN)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)

    fig.suptitle("Split-wise histogram of dice_score_mean", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def create_split_density(df: pd.DataFrame, output_path: Path, bins: int) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

    for split in ["train", "val", "test"]:
        subset = df.loc[df["split"] == split, TARGET_COLUMN].dropna()
        ax.hist(
            subset,
            bins=bins,
            range=(0.0, 1.0),
            density=True,
            histtype="step",
            linewidth=2,
            color=colors[split],
            label=split,
        )

    ax.set_title("Normalized distribution comparison of dice_score_mean")
    ax.set_xlabel(TARGET_COLUMN)
    ax.set_ylabel("Density (histogram estimate)")
    ax.grid(alpha=0.25)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_quality_findings(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    findings: list[str] = []

    missing_target = int(df[TARGET_COLUMN].isna().sum())
    if missing_target > 0:
        findings.append(f"Found {missing_target} records with missing {TARGET_COLUMN} values.")
    else:
        findings.append(f"No missing values found in {TARGET_COLUMN}.")

    out_of_range = df.loc[(df[TARGET_COLUMN] < 0.0) | (df[TARGET_COLUMN] > 1.0)]
    if len(out_of_range) > 0:
        findings.append(f"Found {len(out_of_range)} records outside expected [0, 1] range.")
    else:
        findings.append("No target values outside expected [0, 1] range.")

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        findings.append(f"Found {duplicate_rows} duplicate full rows across all splits.")
    else:
        findings.append("No duplicate full rows detected across all splits.")

    image_id_column = "image_id" if "image_id" in df.columns else "image"
    if image_id_column in df.columns:
        duplicate_images_all = int(df[image_id_column].duplicated().sum())
        duplicate_images_cross_split = int(
            df.groupby(image_id_column)["split"].nunique().gt(1).sum()
        )
        findings.append(
            "Duplicate image IDs across all rows: "
            f"{duplicate_images_all}; shared across multiple splits: "
            f"{duplicate_images_cross_split}."
        )

    bucketed = pd.cut(
        df[TARGET_COLUMN],
        bins=[-np.inf, 0.5, 0.8, np.inf],
        labels=["low (<0.5)", "medium (0.5-0.8)", "high (>0.8)"],
    )
    distribution_table = (
        pd.crosstab(df["split"], bucketed, normalize="index")
        .fillna(0.0)
        .mul(100.0)
        .round(2)
    )

    return findings, distribution_table


def format_outlier_section(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    lines: list[str] = []
    rows: list[dict[str, object]] = []

    for split in ["train", "val", "test", "all"]:
        if split == "all":
            subset = df
        else:
            subset = df.loc[df["split"] == split]

        out = detect_iqr_outliers(subset[TARGET_COLUMN])
        lines.append(
            f"- {split}: outlier bounds [{out.lower:.4f}, {out.upper:.4f}], outlier count={out.count}."
        )
        rows.append(
            {
                "split": split,
                "iqr_lower_bound": out.lower,
                "iqr_upper_bound": out.upper,
                "outlier_count": out.count,
                "outlier_indices": ";".join(str(i) for i in out.indices[:25]),
            }
        )

    return lines, pd.DataFrame(rows)


def write_markdown_report(
	report_path: Path,
	global_summary: pd.Series,
	split_summary: pd.DataFrame,
	findings: list[str],
	imbalance_table: pd.DataFrame,
	outlier_lines: list[str],
	figures_dir: Path,
) -> None:
    def to_text_block(frame: pd.DataFrame | pd.Series) -> str:
        if isinstance(frame, pd.Series):
            return frame.to_frame(name="value").to_string()
        return frame.to_string()

    lines: list[str] = []
    lines.append("# EDA Summary: Target Distribution Audit")
    lines.append("")
    lines.append(f"Target column: `{TARGET_COLUMN}`")
    lines.append("")
    lines.append("## Global Summary Statistics")
    lines.append("")
    lines.append("```")
    lines.append(to_text_block(global_summary))
    lines.append("```")
    lines.append("")
    lines.append("## Split-wise Summary Statistics")
    lines.append("")
    lines.append("```")
    lines.append(to_text_block(split_summary))
    lines.append("```")
    lines.append("")
    lines.append("## Outliers")
    lines.extend(outlier_lines)
    lines.append("")
    lines.append("## Imbalance Notes")
    lines.append("")
    lines.append("Percent share in low/medium/high target buckets per split:")
    lines.append("")
    lines.append("```")
    lines.append(to_text_block(imbalance_table))
    lines.append("```")
    lines.append("")
    lines.append("## Data Quality Findings")
    lines.append("")
    for finding in findings:
        lines.append(f"- {finding}")
    lines.append("")
    lines.append("## Saved Figures")
    lines.append("")
    lines.append(f"- `{figures_dir / 'dice_score_histograms_by_split.png'}`")
    lines.append(f"- `{figures_dir / 'dice_score_density_comparison.png'}`")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()

    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    split_frames = []
    for split_name, filename in SPLIT_FILES.items():
        split_path = args.partitions_dir / filename
        split_frames.append(load_split_dataframe(split_path, split_name))

    all_df = pd.concat(split_frames, axis=0, ignore_index=True)

    split_summary = all_df.groupby("split", observed=False).apply(summarize_target)
    split_summary = split_summary.reset_index().set_index("split")
    global_summary = summarize_target(all_df)

    findings, imbalance_table = compute_quality_findings(all_df)
    outlier_lines, outlier_table = format_outlier_section(all_df)

    create_split_histograms(
        all_df,
        output_path=figures_dir / "dice_score_histograms_by_split.png",
        bins=args.bins,
    )
    create_split_density(
        all_df,
        output_path=figures_dir / "dice_score_density_comparison.png",
        bins=args.bins,
    )

    global_summary.to_frame(name="value").to_csv(output_dir / "global_summary_dice_score_mean.csv")
    split_summary.to_csv(output_dir / "split_summary_dice_score_mean.csv")
    imbalance_table.to_csv(output_dir / "imbalance_bucket_percentages.csv")
    outlier_table.to_csv(output_dir / "outlier_audit.csv", index=False)

    write_markdown_report(
        report_path=output_dir / "eda_summary.md",
        global_summary=global_summary,
        split_summary=split_summary,
        findings=findings,
        imbalance_table=imbalance_table,
        outlier_lines=outlier_lines,
        figures_dir=figures_dir,
    )

    print("EDA target distribution audit complete.")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
