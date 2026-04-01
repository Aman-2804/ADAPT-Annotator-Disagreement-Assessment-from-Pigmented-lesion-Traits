from evaluate import evaluate_from_csv, print_metrics_table
from pathlib import Path

run_dir = Path("../../artifacts/training/resnet50")
metrics_by_split = {
    split: evaluate_from_csv(run_dir / f"predictions_{split}.csv")
    for split in ("train", "val", "test")
}
print_metrics_table(metrics_by_split, title="ResNet-50")