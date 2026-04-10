"""Gradio UI for the ADAPT workflow."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from PIL import Image

from src.run import (
    _metrics_from_prediction_files,
    _resolve_prediction_files_from_run_dir,
)
from src.inference import predict_single_image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = REPO_ROOT / "data"


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _json_block(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def _read_json(path: Path) -> dict[str, Any] | list[Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metrics_table(metrics_by_split: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    split_order = ["train", "val", "test"]
    for split_name in split_order + sorted(
        split for split in metrics_by_split if split not in split_order
    ):
        if split_name not in metrics_by_split:
            continue
        metrics = metrics_by_split[split_name]
        rows.append(
            {
                "split": split_name,
                "mse": metrics["mse"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "pearson_r": metrics["pearson_r"],
            }
        )
    return pd.DataFrame(rows)


def _empty_dataframe(*columns: str) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _prediction_summary_markdown(result: dict[str, Any]) -> str:
    agreement = result["agreement_score"]
    risk = result["disagreement_risk"]
    metrics = result.get("best_val_metrics", {})
    val_mse = metrics.get("mse")
    val_mae = metrics.get("mae")

    metric_line = ""
    if val_mse is not None and val_mae is not None:
        metric_line = (
            f"\nValidation reference: MSE `{val_mse:.4f}`, "
            f"MAE `{val_mae:.4f}` at best epoch `{result['best_epoch']}`."
        )

    return (
        "## Prediction Summary\n\n"
        f"Predicted annotator agreement: `{agreement:.3f}`\n\n"
        f"Inferred disagreement risk: `{risk:.3f}` ({result['risk_label']})\n\n"
        f"Interpretation: {result['agreement_label']}.{metric_line}\n\n"
        "This score reflects expected inter-annotator consistency on the lesion image. "
        "It is not a malignancy diagnosis."
    )


def run_single_image_inference(
    image: Image.Image | None,
    checkpoint_path: str,
    device: str,
) -> tuple[str, pd.DataFrame, str]:
    if image is None:
        raise gr.Error("Upload a skin lesion image before running inference.")
    if not checkpoint_path.strip():
        raise gr.Error("Provide a trained ADAPT checkpoint path.")

    result = predict_single_image(
        image=image,
        checkpoint_path=_resolve_path(checkpoint_path),
        device_str=device,
    )
    prediction_table = pd.DataFrame(
        [
            {
                "agreement_score": result["agreement_score"],
                "disagreement_risk": result["disagreement_risk"],
                "agreement_label": result["agreement_label"],
                "risk_label": result["risk_label"],
                "backbone": result["backbone"],
                "image_size": result["image_size"],
                "device": result["device"],
            }
        ]
    )
    return _prediction_summary_markdown(result), prediction_table, _json_block(result)


def _stream_command(
    command: list[str],
    *,
    running_status: str,
) -> tuple[list[str], int]:
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    output_lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        output_lines.append(line.rstrip())
        yield running_status, "\n".join(output_lines)

    return_code = process.wait()
    return output_lines, return_code


def validate_dataset(dataset_root: str):
    resolved_dataset_root = _resolve_path(dataset_root)
    command = [
        sys.executable,
        "-u",
        "scripts/validate_dataset_manifest.py",
        "--dataset-root",
        str(resolved_dataset_root),
    ]
    stream = _stream_command(command, running_status="Validation running...")
    try:
        while True:
            status, logs = next(stream)
            yield status, logs
    except StopIteration as stop:
        output_lines, return_code = stop.value

    output = "\n".join(output_lines).strip() or "(no output)"
    if return_code == 0:
        yield f"Validation passed for `{resolved_dataset_root}`.", output
        return
    yield f"Validation failed for `{resolved_dataset_root}`.", output


def _baseline_table(report: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for model_name, model_payload in report["models"].items():
        for split_name, metrics in model_payload["metrics_by_split"].items():
            rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "mse": metrics["mse"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "pearson_r": metrics["pearson_r"],
                }
            )
    return pd.DataFrame(rows)


def run_baselines_ui(
    dataset_root: str,
    output_dir: str,
) :
    resolved_dataset_root = _resolve_path(dataset_root)
    resolved_output_dir = _resolve_path(output_dir)
    command = [
        sys.executable,
        "-u",
        "-m",
        "src.run",
        "baselines",
        "--dataset-root",
        str(resolved_dataset_root),
        "--output-dir",
        str(resolved_output_dir),
    ]

    empty_table = _empty_dataframe("model", "split", "mse", "mae", "rmse", "pearson_r")
    stream = _stream_command(command, running_status="Baselines running...")
    try:
        while True:
            status, logs = next(stream)
            yield status, logs, empty_table, ""
    except StopIteration as stop:
        output_lines, return_code = stop.value

    logs = "\n".join(output_lines).strip() or "(no logs)"
    if return_code != 0:
        yield f"Baseline run failed for `{resolved_output_dir}`.", logs, empty_table, ""
        return

    report_path = resolved_output_dir / "baseline_metrics.json"
    report = _read_json(report_path)
    status = f"Baseline artifacts written to `{resolved_output_dir}`."
    yield status, logs, _baseline_table(report), _json_block(report)


def run_train_ui(
    dataset_root: str,
    output_dir: str,
    backbone: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    alpha: float,
    image_size: int,
    warmup_epochs: int,
    patience: int,
    device: str,
    num_workers: int,
    seed: int,
    weights: str,
    augment_train: bool,
) :
    resolved_dataset_root = _resolve_path(dataset_root)
    resolved_output_dir = _resolve_path(output_dir)
    command = [
        sys.executable,
        "-u",
        "-m",
        "src.run",
        "train",
        "--dataset-root",
        str(resolved_dataset_root),
        "--backbone",
        backbone,
        "--epochs",
        str(int(epochs)),
        "--batch-size",
        str(int(batch_size)),
        "--lr",
        str(lr),
        "--weight-decay",
        str(weight_decay),
        "--dropout",
        str(dropout),
        "--alpha",
        str(alpha),
        "--image-size",
        str(int(image_size)),
        "--warmup-epochs",
        str(int(warmup_epochs)),
        "--patience",
        str(int(patience)),
        "--device",
        device,
        "--output-dir",
        str(resolved_output_dir),
        "--num-workers",
        str(int(num_workers)),
        "--seed",
        str(int(seed)),
        "--weights",
        weights,
    ]
    if not augment_train:
        command.append("--disable-augment-train")

    empty_metrics = _empty_dataframe("split", "mse", "mae", "rmse", "pearson_r")
    empty_epochs = _empty_dataframe(
        "epoch",
        "learning_rate",
        "train_loss",
        "train_mse",
        "train_mae",
        "val_loss",
        "val_mse",
        "val_mae",
        "duration_seconds",
    )
    stream = _stream_command(command, running_status="Training running...")
    try:
        while True:
            status, logs = next(stream)
            yield status, logs, empty_metrics, "", empty_epochs
    except StopIteration as stop:
        output_lines, return_code = stop.value

    logs = "\n".join(output_lines).strip() or "(no logs)"
    if return_code != 0:
        yield f"Training failed for `{resolved_output_dir}`.", logs, empty_metrics, "", empty_epochs
        return

    summary = _read_json(resolved_output_dir / "metrics_summary.json")
    epoch_metrics_path = resolved_output_dir / "epoch_metrics.csv"
    epoch_metrics = (
        pd.read_csv(epoch_metrics_path) if epoch_metrics_path.exists() else empty_epochs
    )
    status = (
        f"Training completed. Best epoch: `{summary['best_epoch']}`. "
        f"Artifacts written to `{resolved_output_dir}`."
    )
    yield status, logs, _metrics_table(summary["metrics_by_split"]), _json_block(summary), epoch_metrics


def run_search_ui(
    dataset_root: str,
    output_dir: str,
    n_trials: int,
    epochs_per_trial: int,
    weights: str,
) :
    resolved_dataset_root = _resolve_path(dataset_root)
    resolved_output_dir = _resolve_path(output_dir)
    command = [
        sys.executable,
        "-u",
        "-m",
        "src.run",
        "search",
        "--dataset-root",
        str(resolved_dataset_root),
        "--output-dir",
        str(resolved_output_dir),
        "--n-trials",
        str(int(n_trials)),
        "--epochs-per-trial",
        str(int(epochs_per_trial)),
        "--weights",
        weights,
    ]

    empty_results = _empty_dataframe("trial", "config", "best_val_mse", "output_dir", "error")
    stream = _stream_command(command, running_status="Hyperparameter search running...")
    try:
        while True:
            status, logs = next(stream)
            yield status, logs, empty_results, ""
    except StopIteration as stop:
        output_lines, return_code = stop.value

    logs = "\n".join(output_lines).strip() or "(no logs)"
    if return_code != 0:
        yield f"Search failed for `{resolved_output_dir}`.", logs, empty_results, ""
        return

    results = _read_json(resolved_output_dir / "search_results.json")["results"]
    dataframe = pd.DataFrame(results)
    successful = [row for row in results if "best_val_mse" in row]
    status = (
        f"Search completed with `{len(successful)}` successful trials. "
        f"Artifacts written to `{resolved_output_dir}`."
    )
    yield status, logs, dataframe, _json_block(results)


def run_evaluate_ui(
    run_dir: str,
    predictions_csv_paths: str,
    title: str,
) -> tuple[str, pd.DataFrame, str]:
    resolved_paths: list[Path]
    if run_dir.strip():
        resolved_run_dir = _resolve_path(run_dir)
        resolved_paths = _resolve_prediction_files_from_run_dir(resolved_run_dir)
        origin = f"Run directory `{resolved_run_dir}`"
    else:
        resolved_paths = [
            _resolve_path(line.strip())
            for line in predictions_csv_paths.splitlines()
            if line.strip()
        ]
        if not resolved_paths:
            raise gr.Error("Provide either a run directory or one or more prediction CSV paths.")
        origin = "CSV files"

    metrics_by_split = _metrics_from_prediction_files(resolved_paths)
    payload = {
        "title": title,
        "metrics_by_split": metrics_by_split,
        "prediction_files": [str(path) for path in resolved_paths],
    }
    status = f"Evaluation completed from {origin}."
    return status, _metrics_table(metrics_by_split), _json_block(payload)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="ADAPT Gradio UI") as demo:
        gr.Markdown(
            """
            # ADAPT Workflow UI

            This Gradio app wraps the existing ADAPT validation, baseline, training,
            hyperparameter search, evaluation workflows, and single-image inference.
            """
        )

        with gr.Tab("Predict From Image"):
            gr.Markdown(
                """
                Upload a dermoscopy image and point the app at a trained
                `best_checkpoint.pt` file to estimate expected annotator agreement.
                """
            )
            with gr.Row():
                predict_image = gr.Image(
                    label="Skin lesion image",
                    type="pil",
                )
                with gr.Column():
                    predict_checkpoint = gr.Textbox(
                        label="Checkpoint path",
                        value=str(REPO_ROOT / "artifacts/training/resnet50/best_checkpoint.pt"),
                    )
                    predict_device = gr.Dropdown(
                        label="Device",
                        choices=["auto", "cpu", "cuda", "mps"],
                        value="auto",
                    )
                    predict_button = gr.Button("Run prediction")

            predict_summary = gr.Markdown()
            predict_table = gr.Dataframe(label="Prediction details", interactive=False)
            predict_json = gr.Code(label="Raw prediction payload", language="json")

            predict_button.click(
                run_single_image_inference,
                inputs=[predict_image, predict_checkpoint, predict_device],
                outputs=[predict_summary, predict_table, predict_json],
            )

        with gr.Tab("Validate Dataset"):
            validate_dataset_root = gr.Textbox(
                label="Dataset root",
                value=str(DEFAULT_DATASET_ROOT),
            )
            validate_button = gr.Button("Validate")
            validate_status = gr.Markdown()
            validate_output = gr.Textbox(label="Validator output", lines=12)

            validate_button.click(
                validate_dataset,
                inputs=[validate_dataset_root],
                outputs=[validate_status, validate_output],
            )

        with gr.Tab("Run Baselines"):
            baseline_dataset_root = gr.Textbox(
                label="Dataset root",
                value=str(DEFAULT_DATASET_ROOT),
            )
            baseline_output_dir = gr.Textbox(
                label="Output directory",
                value=str(REPO_ROOT / "artifacts/baselines"),
            )
            baseline_button = gr.Button("Run baselines")
            baseline_status = gr.Markdown()
            baseline_logs = gr.Textbox(label="Baseline log", lines=14)
            baseline_table = gr.Dataframe(label="Baseline metrics", interactive=False)
            baseline_json = gr.Code(label="Metrics report", language="json")

            baseline_button.click(
                run_baselines_ui,
                inputs=[baseline_dataset_root, baseline_output_dir],
                outputs=[baseline_status, baseline_logs, baseline_table, baseline_json],
            )

        with gr.Tab("Train Model"):
            train_dataset_root = gr.Textbox(
                label="Dataset root",
                value=str(DEFAULT_DATASET_ROOT),
            )
            train_output_dir = gr.Textbox(
                label="Output directory",
                value=str(REPO_ROOT / "artifacts/training/resnet50"),
            )
            with gr.Row():
                backbone = gr.Dropdown(
                    label="Backbone",
                    choices=[
                        "resnet18",
                        "resnet50",
                        "efficientnet_b0",
                        "efficientnet_b2",
                        "convnext_tiny",
                        "vit_b_16",
                    ],
                    value="resnet50",
                )
                device = gr.Dropdown(
                    label="Device",
                    choices=["auto", "cpu", "cuda", "mps"],
                    value="auto",
                )
                weights = gr.Dropdown(
                    label="Weights",
                    choices=["imagenet", "none"],
                    value="imagenet",
                )
            with gr.Row():
                epochs = gr.Number(label="Epochs", value=30, precision=0)
                batch_size = gr.Number(label="Batch size", value=32, precision=0)
                image_size = gr.Number(label="Image size", value=224, precision=0)
                num_workers = gr.Number(label="Workers", value=4, precision=0)
            with gr.Row():
                lr = gr.Number(label="Learning rate", value=3e-4)
                weight_decay = gr.Number(label="Weight decay", value=1e-4)
                dropout = gr.Number(label="Dropout", value=0.3)
                alpha = gr.Number(label="Loss alpha", value=0.5)
            with gr.Row():
                warmup_epochs = gr.Number(label="Warmup epochs", value=3, precision=0)
                patience = gr.Number(label="Patience", value=8, precision=0)
                seed = gr.Number(label="Seed", value=7, precision=0)
                augment_train = gr.Checkbox(label="Enable train augmentation", value=True)

            train_button = gr.Button("Train model")
            train_status = gr.Markdown()
            train_logs = gr.Textbox(label="Training log", lines=16)
            train_metrics = gr.Dataframe(label="Metrics by split", interactive=False)
            train_summary = gr.Code(label="Training summary", language="json")
            train_epochs = gr.Dataframe(label="Epoch metrics", interactive=False)

            train_button.click(
                run_train_ui,
                inputs=[
                    train_dataset_root,
                    train_output_dir,
                    backbone,
                    epochs,
                    batch_size,
                    lr,
                    weight_decay,
                    dropout,
                    alpha,
                    image_size,
                    warmup_epochs,
                    patience,
                    device,
                    num_workers,
                    seed,
                    weights,
                    augment_train,
                ],
                outputs=[train_status, train_logs, train_metrics, train_summary, train_epochs],
            )

        with gr.Tab("Hyperparameter Search"):
            search_dataset_root = gr.Textbox(
                label="Dataset root",
                value=str(DEFAULT_DATASET_ROOT),
            )
            search_output_dir = gr.Textbox(
                label="Output directory",
                value=str(REPO_ROOT / "artifacts/training/search"),
            )
            with gr.Row():
                n_trials = gr.Number(label="Trials", value=12, precision=0)
                epochs_per_trial = gr.Number(label="Epochs per trial", value=10, precision=0)
                search_weights = gr.Dropdown(
                    label="Weights",
                    choices=["imagenet", "none"],
                    value="imagenet",
                )
            search_button = gr.Button("Run search")
            search_status = gr.Markdown()
            search_logs = gr.Textbox(label="Search log", lines=16)
            search_results = gr.Dataframe(label="Trial results", interactive=False)
            search_json = gr.Code(label="Raw results", language="json")

            search_button.click(
                run_search_ui,
                inputs=[
                    search_dataset_root,
                    search_output_dir,
                    n_trials,
                    epochs_per_trial,
                    search_weights,
                ],
                outputs=[search_status, search_logs, search_results, search_json],
            )

        with gr.Tab("Evaluate Predictions"):
            evaluate_run_dir = gr.Textbox(
                label="Run directory",
                value=str(REPO_ROOT / "artifacts/training/resnet50"),
            )
            evaluate_csvs = gr.Textbox(
                label="Prediction CSV paths (one per line, optional)",
                lines=5,
            )
            evaluate_title = gr.Textbox(label="Title", value="Evaluation results")
            evaluate_button = gr.Button("Evaluate")
            evaluate_status = gr.Markdown()
            evaluate_table = gr.Dataframe(label="Metrics by split", interactive=False)
            evaluate_json = gr.Code(label="Evaluation report", language="json")

            evaluate_button.click(
                run_evaluate_ui,
                inputs=[evaluate_run_dir, evaluate_csvs, evaluate_title],
                outputs=[evaluate_status, evaluate_table, evaluate_json],
            )

    return demo.queue()


def main() -> None:
    demo = build_demo()
    demo.launch()


if __name__ == "__main__":
    main()
