# Migration: adopt shared `evaluate.py`

Place `evaluate.py` at `src/evaluate.py`, then make the two sets of changes below.
No logic changes — only the private duplicates are removed and replaced with the shared import.

---

## 1. `src/data_loading/train.py`

### Add import

Alongside the existing relative imports at the top of the file:

```python
# existing
if __package__:
    from .dataset import ISICRegressionDataset, get_datasets, get_dataloaders
    from .model import BackboneName, RegressionModel, WeightSource

# add
if __package__:
    from ..evaluate import compute_metrics, write_predictions_csv, PredictionRecord
else:
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from evaluate import compute_metrics, write_predictions_csv, PredictionRecord
```

### Delete `_evaluate_predictions()`

Remove the entire private function:

```python
# delete this
def _evaluate_predictions(targets: list[float], predictions: list[float]) -> dict[str, float]:
    y_true = np.array(targets, dtype=float)
    y_pred = np.array(predictions, dtype=float)
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))
    if len(y_true) < 2:
        pearson_r = float("nan")
    else:
        y_true_std = float(np.std(y_true))
        y_pred_std = float(np.std(y_pred))
        if y_true_std == 0.0 or y_pred_std == 0.0:
            pearson_r = float("nan")
        else:
            pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {"mse": mse, "mae": mae, "rmse": rmse, "pearson_r": pearson_r}
```

### Delete `_write_predictions()`

Remove the entire private function:

```python
# delete this
def _write_predictions(path: Path, rows: dict[str, list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "image_path", "target", "prediction"])
        for image_id, image_path, target, prediction in zip(...):
            writer.writerow([image_id, image_path, ...])
```

### Update call sites in `train()`

Both changes are in the split-evaluation loop.

**Metrics call:**

```diff
- metrics_by_split[split_name] = _evaluate_predictions(
-     predictions["targets"],
-     predictions["predictions"],
- )
+ metrics_by_split[split_name] = compute_metrics(
+     predictions["targets"],
+     predictions["predictions"],
+ )
```

**Prediction export:**

```diff
- prediction_path = output_dir / f"predictions_{split_name}.csv"
- _write_predictions(prediction_path, predictions)
+ records = [
+     PredictionRecord(img_id, img_path, tgt, pred)
+     for img_id, img_path, tgt, pred in zip(
+         predictions["image_ids"],
+         predictions["image_paths"],
+         predictions["targets"],
+         predictions["predictions"],
+     )
+ ]
+ prediction_path = output_dir / f"predictions_{split_name}.csv"
+ write_predictions_csv(prediction_path, records)
  prediction_files[split_name] = str(prediction_path)  # already exists, keep it
```

---

## 2. `src/baselines.py`

### Add import

```python
# add alongside existing imports
from evaluate import compute_metrics, write_predictions_csv, PredictionRecord
# or, if running as part of the package:
# from .evaluate import compute_metrics, write_predictions_csv, PredictionRecord
```

### Delete `evaluate()`

Remove the entire local function:

```python
# delete this
def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    ...
    return {"mse": mse, "mae": mae, "rmse": rmse, "pearson_r": pearson_r}
```

### Delete `write_predictions()`

Remove the entire local function:

```python
# delete this
def write_predictions(path: Path, rows: list[SplitRow], predictions: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(...) as handle:
        ...
```

### Update call sites in `run_baselines()`

**Metrics calls** are a straight rename:

```diff
- constant_metrics = evaluate(y_true=y_true, y_pred=constant_preds)
+ constant_metrics = compute_metrics(y_true=y_true, y_pred=constant_preds)

- linear_metrics = evaluate(y_true=y_true, y_pred=linear_preds)
+ linear_metrics = compute_metrics(y_true=y_true, y_pred=linear_preds)
```

**Prediction export calls** need a `PredictionRecord` conversion (same pattern for both baselines):

```diff
- write_predictions(
-     path=output_dir / f"predictions_constant_mean_{split_name}.csv",
-     rows=rows,
-     predictions=constant_preds,
- )
+ write_predictions_csv(
+     path=output_dir / f"predictions_constant_mean_{split_name}.csv",
+     records=[
+         PredictionRecord(r.image_id, r.image_path, r.target, float(p))
+         for r, p in zip(rows, constant_preds)
+     ],
+ )
```

```diff
- write_predictions(
-     path=output_dir / f"predictions_linear_filesize_regression_{split_name}.csv",
-     rows=rows,
-     predictions=linear_preds,
- )
+ write_predictions_csv(
+     path=output_dir / f"predictions_linear_filesize_regression_{split_name}.csv",
+     records=[
+         PredictionRecord(r.image_id, r.image_path, r.target, float(p))
+         for r, p in zip(rows, linear_preds)
+     ],
+ )
```