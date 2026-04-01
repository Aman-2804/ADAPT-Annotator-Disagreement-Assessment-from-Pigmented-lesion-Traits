from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BUCKET_LABELS = ["low", "medium", "high"]
BUCKET_BINS = [-np.inf, 0.5, 0.8, np.inf]
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate stratified performance tables, scatter plots, qualitative examples, "
            "and report captions from prediction CSV exports."
        )
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="One or more prediction CSV paths or glob patterns.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data"),
        help="Dataset root used to resolve relative image paths for qualitative figures.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/analysis_stratified_report"),
        help="Output directory for generated tables, figures, and notes.",
    )
    parser.add_argument(
        "--examples-per-bucket",
        type=int,
        default=1,
        help="How many qualitative examples to select per disagreement bucket.",
    )
    return parser.parse_args()


def expand_prediction_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        if any(token in pattern for token in ("*", "?", "[")):
            matched = [Path(value) for value in sorted(Path().glob(pattern))]
            paths.extend(matched)
            continue

        paths.append(Path(pattern))

    unique_paths = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_paths.append(path)

    if not unique_paths:
        raise FileNotFoundError("No prediction files matched the provided patterns.")

    for path in unique_paths:
        if not path.exists():
            raise FileNotFoundError(f"Prediction file not found: {path}")

    return unique_paths


def infer_split_from_path(path: Path) -> str:
    stem = path.stem.lower()
    for split in SPLITS:
        if re.search(rf"(?:^|_){split}(?:$|_)", stem):
            return split
    return "all"


def load_predictions(paths: list[Path]) -> pd.DataFrame:
    required_columns = {"image_id", "image_path", "target", "prediction"}
    frames: list[pd.DataFrame] = []

    for path in paths:
        frame = pd.read_csv(path)
        missing = sorted(required_columns - set(frame.columns))
        if missing:
            raise ValueError(f"{path} missing required columns: {', '.join(missing)}")

        frame = frame.copy()
        if "split" not in frame.columns:
            frame["split"] = infer_split_from_path(path)

        frame["source_file"] = str(path)
        frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
        frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
        frames.append(frame)

    combined = pd.concat(frames, axis=0, ignore_index=True)
    combined = combined.dropna(subset=["target", "prediction"]).copy()
    combined["abs_error"] = (combined["target"] - combined["prediction"]).abs()
    combined["sq_error"] = (combined["target"] - combined["prediction"]) ** 2
    combined["bucket"] = pd.cut(
        combined["target"],
        bins=BUCKET_BINS,
        labels=BUCKET_LABELS,
        include_lowest=True,
        ordered=True,
    )
    return combined


def _pearson_safe(group: pd.DataFrame) -> float:
    if len(group) < 2:
        return float("nan")

    y_true = group["target"].to_numpy(dtype=float)
    y_pred = group["prediction"].to_numpy(dtype=float)
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def summarize_stratified_metrics(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["split", "bucket"], observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "count": int(len(group)),
                    "mae": float(group["abs_error"].mean()),
                    "rmse": float(np.sqrt(group["sq_error"].mean())),
                    "mse": float(group["sq_error"].mean()),
                    "pearson_r": _pearson_safe(group),
                }
            )
        )
        .reset_index()
    )

    overall = (
        df.groupby("bucket", observed=True)
        .apply(
            lambda group: pd.Series(
                {
                    "split": "all",
                    "count": int(len(group)),
                    "mae": float(group["abs_error"].mean()),
                    "rmse": float(np.sqrt(group["sq_error"].mean())),
                    "mse": float(group["sq_error"].mean()),
                    "pearson_r": _pearson_safe(group),
                }
            )
        )
        .reset_index()
    )

    combined = pd.concat([grouped, overall], axis=0, ignore_index=True)
    combined["bucket"] = pd.Categorical(combined["bucket"], categories=BUCKET_LABELS, ordered=True)
    combined = combined.sort_values(["split", "bucket"]).reset_index(drop=True)
    return combined


def _plot_scatter_axis(ax: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    palette = {"low": "#1f77b4", "medium": "#ff7f0e", "high": "#2ca02c"}
    for bucket in BUCKET_LABELS:
        subset = frame.loc[frame["bucket"] == bucket]
        if subset.empty:
            continue
        ax.scatter(
            subset["target"],
            subset["prediction"],
            s=14,
            alpha=0.55,
            c=palette[bucket],
            label=bucket,
            linewidths=0,
        )

    ax.plot([0, 1], [0, 1], color="black", linewidth=1.2, linestyle="--", label="ideal")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("True dice_score_mean")
    ax.set_ylabel("Predicted dice_score_mean")
    ax.set_title(title)
    ax.grid(alpha=0.25)


def save_scatter_plots(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    figure_paths: dict[str, Path] = {}

    split_values = [split for split in SPLITS if split in set(df["split"])]
    if not split_values:
        split_values = sorted(set(df["split"].astype(str)))

    fig, axes = plt.subplots(1, len(split_values), figsize=(6 * len(split_values), 5), sharex=True, sharey=True)
    if len(split_values) == 1:
        axes = [axes]

    for ax, split in zip(axes, split_values):
        split_frame = df.loc[df["split"] == split]
        metrics_text = (
            f"n={len(split_frame)} | "
            f"MAE={split_frame['abs_error'].mean():.3f} | "
            f"RMSE={np.sqrt(split_frame['sq_error'].mean()):.3f}"
        )
        _plot_scatter_axis(ax, split_frame, f"{split} ({metrics_text})")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    split_scatter_path = output_dir / "predicted_vs_true_scatter_by_split.png"
    fig.savefig(split_scatter_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figure_paths["split_scatter"] = split_scatter_path

    fig, ax = plt.subplots(figsize=(7, 6))
    _plot_scatter_axis(ax, df, "All splits")
    ax.legend(frameon=False)
    fig.tight_layout()
    overall_scatter_path = output_dir / "predicted_vs_true_scatter_overall.png"
    fig.savefig(overall_scatter_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figure_paths["overall_scatter"] = overall_scatter_path

    return figure_paths


def select_qualitative_examples(df: pd.DataFrame, examples_per_bucket: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for bucket in BUCKET_LABELS:
        bucket_frame = df.loc[df["bucket"] == bucket].copy()
        if bucket_frame.empty:
            continue

        bucket_frame["median_distance"] = (
            bucket_frame["abs_error"] - bucket_frame["abs_error"].median()
        ).abs()
        selected = bucket_frame.sort_values(["median_distance", "abs_error"]).head(examples_per_bucket)
        selected["selection_reason"] = "closest_to_bucket_median_abs_error"
        rows.append(selected)

    if not rows:
        return pd.DataFrame(columns=list(df.columns) + ["selection_reason"])

    selected_df = pd.concat(rows, axis=0, ignore_index=True)
    selected_df = selected_df.drop(columns=["median_distance"], errors="ignore")
    selected_df = selected_df.sort_values(["bucket", "abs_error"]).reset_index(drop=True)
    return selected_df


def save_qualitative_figure(
    selected_examples: pd.DataFrame,
    dataset_root: Path,
    output_path: Path,
) -> bool:
    if selected_examples.empty:
        return False

    n_examples = len(selected_examples)
    fig, axes = plt.subplots(1, n_examples, figsize=(4.4 * n_examples, 4.8))
    if n_examples == 1:
        axes = [axes]

    for ax, row in zip(axes, selected_examples.to_dict(orient="records")):
        image_path = Path(str(row["image_path"]))
        if image_path.is_absolute():
            resolved = image_path
        else:
            resolved = dataset_root / image_path

        try:
            image = plt.imread(resolved)
            ax.imshow(image)
            ax.axis("off")
        except Exception:
            ax.axis("off")
            ax.text(0.5, 0.5, f"Image unavailable\n{resolved}", ha="center", va="center", fontsize=9)

        ax.set_title(
            "\n".join(
                [
                    f"{row['bucket']} | {row['split']}",
                    f"id={row['image_id']}",
                    f"true={row['target']:.3f} pred={row['prediction']:.3f}",
                    f"|error|={row['abs_error']:.3f}",
                ]
            ),
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def write_caption_notes(
    output_path: Path,
    metrics_table_path: Path,
    figure_paths: dict[str, Path],
    qualitative_csv_path: Path,
    qualitative_figure_path: Path,
    qualitative_figure_created: bool,
) -> None:
    lines: list[str] = []
    lines.append("# Stratified Analysis Figure Notes")
    lines.append("")
    lines.append("## 1) Stratified performance breakdown")
    lines.append("")
    lines.append(
        "Caption draft: Performance is reported across low/medium/high disagreement buckets "
        "(derived from true dice_score_mean: low < 0.5, medium 0.5-0.8, high > 0.8). "
        "Each bucket includes count, MAE, RMSE, MSE, and Pearson correlation."
    )
    lines.append("")
    lines.append(f"Asset: `{metrics_table_path}`")
    lines.append("")
    lines.append("## 2) Predicted-vs-true scatter plots")
    lines.append("")
    lines.append(
        "Caption draft: Predicted-vs-true dice_score_mean scatter plots for each split and "
        "for all splits combined. The dashed diagonal indicates perfect prediction; color "
        "encodes disagreement bucket."
    )
    lines.append("")
    lines.append(f"Asset: `{figure_paths['split_scatter']}`")
    lines.append(f"Asset: `{figure_paths['overall_scatter']}`")
    lines.append("")
    lines.append("## 3) Qualitative low/medium/high examples")
    lines.append("")
    lines.append(
        "Caption draft: Representative qualitative examples were selected from each bucket "
        "using absolute-error proximity to the bucket median to avoid cherry-picking only "
        "best or worst cases."
    )
    lines.append("")
    lines.append(f"Asset: `{qualitative_csv_path}`")
    if qualitative_figure_created:
        lines.append(f"Asset: `{qualitative_figure_path}`")
    else:
        lines.append("Qualitative image panel not created because no examples were available.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    prediction_paths = expand_prediction_paths(args.predictions)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_predictions(prediction_paths)
    if frame.empty:
        raise ValueError("No valid prediction rows found after loading inputs.")

    stratified = summarize_stratified_metrics(frame)
    metrics_table_path = output_dir / "stratified_metrics_by_bucket.csv"
    stratified.to_csv(metrics_table_path, index=False)

    figure_paths = save_scatter_plots(frame, output_dir)

    qualitative = select_qualitative_examples(frame, examples_per_bucket=args.examples_per_bucket)
    qualitative_csv_path = output_dir / "qualitative_examples.csv"
    qualitative.to_csv(qualitative_csv_path, index=False)

    qualitative_figure_path = output_dir / "qualitative_examples_panel.png"
    qualitative_figure_created = save_qualitative_figure(
        selected_examples=qualitative,
        dataset_root=args.dataset_root,
        output_path=qualitative_figure_path,
    )

    write_caption_notes(
        output_path=output_dir / "figure_notes.md",
        metrics_table_path=metrics_table_path,
        figure_paths=figure_paths,
        qualitative_csv_path=qualitative_csv_path,
        qualitative_figure_path=qualitative_figure_path,
        qualitative_figure_created=qualitative_figure_created,
    )

    print("Stratified analysis report generated.")
    print(f"Loaded prediction files: {len(prediction_paths)}")
    print(f"Rows analyzed: {len(frame)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
