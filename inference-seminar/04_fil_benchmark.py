"""Compare inference on a saved XGBoost model in XGBoost and RAPIDS nvForest."""

from dataclasses import asdict

import hydra
import numpy as np
import xgboost as xgb
from inference_seminar.benchmarking import measure_callable, write_results
from inference_seminar.paths import resolve_repo_path
from omegaconf import DictConfig
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    device = str(cfg.fil.device)
    if device not in {"cpu", "cuda"}:
        raise ValueError("fil.device must be cpu or cuda.")
    if device == "cuda":
        import cupy

        if cupy.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("fil.device=cuda requires an NVIDIA GPU.")
        to_device, to_host = cupy.asarray, cupy.asnumpy
    else:
        to_device = to_host = np.asarray

    seed = int(cfg.fil.dataset.seed)
    features, classes = make_classification(
        n_samples=int(cfg.fil.dataset.n_samples),
        n_features=int(cfg.fil.dataset.n_features),
        n_informative=int(cfg.fil.dataset.n_informative),
        n_redundant=0,
        n_classes=int(cfg.fil.dataset.n_classes),
        random_state=seed,
    )
    x_train, x_test, y_train, _ = train_test_split(
        features.astype(np.float32),
        classes,
        test_size=0.2,
        random_state=seed,
        stratify=classes,
    )
    batch_size = int(cfg.fil.inference.batch_size)
    if not 1 <= batch_size <= len(x_test):
        raise ValueError(
            f"fil.inference.batch_size must be between 1 and {len(x_test)}."
        )
    batch = x_test[:batch_size]

    threads = int(cfg.model.cpu_threads)
    num_rounds = int(cfg.fil.training.n_estimators)
    training_data = xgb.DMatrix(x_train, label=y_train, nthread=threads)
    model = xgb.train(
        {
            "max_depth": int(cfg.fil.training.max_depth),
            "eta": float(cfg.fil.training.learning_rate),
            "objective": "multi:softprob",
            "num_class": int(cfg.fil.dataset.n_classes),
            "tree_method": "hist",
            "device": "cpu",
            "nthread": threads,
            "seed": seed,
        },
        training_data,
        num_boost_round=num_rounds,
    )
    model_path = resolve_repo_path(cfg.fil.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    model.set_param({"device": device})

    def xgboost_inference() -> np.ndarray:
        return to_host(model.inplace_predict(to_device(batch)))

    measure_options = {
        "warmup_runs": int(cfg.fil.inference.warmup_runs),
        "timed_runs": int(cfg.fil.inference.timed_runs),
        "batch_size": batch_size,
    }
    xgb_stats = measure_callable(xgboost_inference, **measure_options)
    reference = xgboost_inference()
    np.testing.assert_allclose(reference.sum(axis=1), 1, atol=1e-5)
    rows = [
        {
            "backend": "xgboost",
            "available": True,
            **asdict(xgb_stats),
            "max_abs_diff_vs_xgboost": 0.0,
            "notes": "",
        }
    ]

    try:
        import nvforest

        forest = nvforest.load_model(
            model_path, device="gpu" if device == "cuda" else "cpu"
        )
    except (ImportError, OSError, RuntimeError) as exc:
        rows.append({"backend": "nvforest", "available": False, "notes": str(exc)})
    else:

        def nvforest_inference() -> np.ndarray:
            return to_host(forest.predict_proba(to_device(batch)))

        forest_stats = measure_callable(nvforest_inference, **measure_options)
        forest_probs = nvforest_inference()
        np.testing.assert_allclose(
            forest_probs, reference, atol=1e-5, rtol=1e-4, equal_nan=False
        )
        rows.append(
            {
                "backend": "nvforest",
                "available": True,
                **asdict(forest_stats),
                "max_abs_diff_vs_xgboost": float(
                    np.abs(forest_probs - reference).max()
                ),
                "notes": "",
            }
        )

    for row in rows:
        row.update(
            device=device,
            num_samples=len(features),
            batch_size=batch_size,
            num_features=batch.shape[1],
            trees_per_class=num_rounds,
            xgboost_version=xgb.__version__,
        )
        if row["available"]:
            print(
                f"{row['backend']:<8} p50={row['median_ms']:8.2f} ms  "
                f"p95={row['p95_ms']:8.2f} ms  "
                f"{row['throughput_items_per_s']:10.1f} rows/s  "
                f"max |Δ|={row['max_abs_diff_vs_xgboost']:.2e}"
            )
        else:
            print(f"{row['backend']:<8} unavailable: {row['notes']}")

    output_path = resolve_repo_path(cfg.fil.results_csv)
    write_results(output_path, rows)
    print(f"Saved XGBoost model to: {model_path}")
    print(f"Saved benchmark results to: {output_path}")
    if cfg.fil.require_nvforest and not rows[-1]["available"]:
        raise RuntimeError("nvForest was required. See the recorded error above.")


if __name__ == "__main__":
    main()
