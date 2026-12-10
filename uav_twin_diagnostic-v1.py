"""Explainable multi-label UAV fault diagnosis from recorded telemetry.

Train on simulator labels, then run diagnosis on CSVs with telemetry only.
See the command-line help for usage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

GROUP_KEYS = ["scenario", "run_id"]
KEYS = GROUP_KEYS + ["t"]
CHANNELS = {
    "motor": ["thrust2", "current2", "rpm2", "roll_accel", "load"],
    "imu": ["gyro_bias_obs"],
    "comm": ["rssi", "ber", "telemetry_delay"],
}
KINDS = ("instant", "smooth")
ALPHA = 0.5
SCHEMA_VERSION = 1


def read_telemetry(path: Path, training: bool) -> pd.DataFrame:
    required = KEYS + list(dict.fromkeys(c for cols in CHANNELS.values() for c in cols))
    if training:
        required += [f"{name}_deg" for name in CHANNELS]
    frame = pd.read_csv(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if frame.empty or frame[KEYS].isna().any().any():
        raise ValueError("CSV must contain observations with complete scenario, run_id and t.")
    numeric = [c for c in required if c not in GROUP_KEYS]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[numeric].to_numpy()).all():
        raise ValueError("Telemetry, time and required training labels must be finite.")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate observation keys (scenario, run_id, t).")
    if training and (frame[[f"{name}_deg" for name in CHANNELS]] < 0).any().any():
        raise ValueError("Training degradation states must be nonnegative.")
    return frame.sort_values(KEYS).reset_index(drop=True)


def describe_scores(
    frame: pd.DataFrame, model: dict, alpha: float
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    cols = model["features"]
    values = (frame[cols].to_numpy() - np.array(model["mean"])) / np.array(model["scale"])
    contribution = pd.DataFrame(values * np.array(model["weights"]), columns=cols, index=frame.index)
    groups = [frame[key] for key in GROUP_KEYS]
    filtered = contribution.groupby(groups, sort=False).transform(
        lambda series: series.ewm(alpha=alpha, adjust=False).mean()
    )
    instant = contribution.sum(axis=1) + model["intercept"]
    smooth = filtered.sum(axis=1) + model["intercept"]
    return instant, smooth, contribution, filtered


def select_threshold(y: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.quantile(score, np.linspace(0, 1, 501)))
    positive = np.sort(score[y])
    negative = np.sort(score[~y])
    sensitivity = 1 - np.searchsorted(positive, candidates) / len(positive)
    specificity = np.searchsorted(negative, candidates) / len(negative)
    return float(candidates[np.argmax((sensitivity + specificity) / 2)])


def group_split(frame: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.random.default_rng(seed).permutation(np.sort(frame["run_id"].unique()))
    stop_train = int(len(ids) * 0.6)
    stop_valid = int(len(ids) * 0.8)
    if not 0 < stop_train < stop_valid < len(ids):
        raise ValueError("Provide enough distinct run_id values for three disjoint subsets.")
    return ids[:stop_train], ids[stop_train:stop_valid], ids[stop_valid:]


def fit_models(frame: pd.DataFrame, train_ids: np.ndarray, valid_ids: np.ndarray) -> dict:
    train = frame[frame.run_id.isin(train_ids)]
    valid = frame[frame.run_id.isin(valid_ids)]
    artifact = {"schema_version": SCHEMA_VERSION, "alpha": ALPHA, "components": {}}
    for name, cols in CHANNELS.items():
        train_y = train[f"{name}_deg"].gt(0)
        valid_y = valid[f"{name}_deg"].gt(0).to_numpy()
        if train_y.nunique() != 2 or len(np.unique(valid_y)) != 2:
            raise ValueError(f"Component {name} needs both classes in train and validation.")
        scaler = StandardScaler()
        clf = LogisticRegression(C=1, max_iter=300).fit(scaler.fit_transform(train[cols]), train_y)
        model = {
            "features": cols,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
        }
        instant, smooth, _, _ = describe_scores(valid, model, ALPHA)
        model["thresholds"] = {
            kind: select_threshold(valid_y, score.to_numpy())
            for kind, score in zip(KINDS, (instant, smooth))
        }
        artifact["components"][name] = model
    return artifact


def diagnose(frame: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    result = frame[KEYS].copy()
    for name, model in artifact["components"].items():
        instant, smooth, raw, filtered = describe_scores(frame, model, artifact["alpha"])
        for kind, score, contributions in zip(KINDS, (instant, smooth), (raw, filtered)):
            prefix = f"{name}_{kind}"
            threshold = model["thresholds"][kind]
            result[f"{prefix}_logit"] = score
            result[f"{prefix}_threshold"] = threshold
            result[f"{prefix}_alarm"] = score.ge(threshold).astype(int)
            for channel in model["features"]:
                result[f"{prefix}_contrib_{channel}"] = contributions[channel]
            result[f"{prefix}_top_channel"] = contributions.abs().idxmax(axis=1)
    return result


def evaluate(frame: pd.DataFrame, result: pd.DataFrame) -> dict:
    truth = np.column_stack([frame[f"{name}_deg"].gt(0) for name in CHANNELS])
    normal = ~truth.any(axis=1)
    dual = (frame["scenario"].eq("S4").to_numpy() & truth[:, 0] & truth[:, 1])
    output = {}
    for kind in KINDS:
        pred = result[[f"{name}_{kind}_alarm" for name in CHANNELS]].to_numpy(dtype=bool)
        match = (truth == pred).all(axis=1)
        output[kind] = {
            "exact_match": float(match.mean()),
            "s4_dual_exact_match": float(match[dual].mean()) if dual.any() else None,
            "false_alarm_on_normal_rows": float(pred[normal].any(axis=1).mean()) if normal.any() else None,
            "component": {
                name: {
                    "f1": f1_score(truth[:, j], pred[:, j], zero_division=0),
                    "balanced_accuracy": (
                        balanced_accuracy_score(truth[:, j], pred[:, j])
                        if len(np.unique(truth[:, j])) == 2 else None
                    ),
                }
                for j, name in enumerate(CHANNELS)
            },
        }
    return output


def save_json(path: Path, contents: dict) -> None:
    path.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_training(args: argparse.Namespace) -> None:
    frame = read_telemetry(args.csv, training=True)
    train_ids, valid_ids, test_ids = group_split(frame, args.seed)
    artifact = fit_models(frame, train_ids, valid_ids)
    test = frame[frame.run_id.isin(test_ids)]
    result = diagnose(test, artifact)
    for name in CHANNELS:
        result[f"{name}_target"] = test[f"{name}_deg"].gt(0).astype(int)
    counts = {
        name: len(frame.loc[frame.run_id.isin(ids), GROUP_KEYS].drop_duplicates())
        for name, ids in zip(("train", "validation", "test"), (train_ids, valid_ids, test_ids))
    }
    metrics = {
        "seed": args.seed,
        "test_rows": len(test),
        "run_counts": counts,
        "run_ids": {
            name: ids.tolist()
            for name, ids in zip(("train", "validation", "test"), (train_ids, valid_ids, test_ids))
        },
        "metrics": evaluate(test, result),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / "model.json", artifact)
    save_json(args.output / "metrics.json", metrics)
    result.to_csv(args.output / "test_diagnoses.csv", index=False)
    print(f"Test rows: {len(test)}")
    for kind in KINDS:
        print(f"{kind}: exact match {metrics['metrics'][kind]['exact_match']:.2%}")
    print(f"Results: {args.output.resolve()}")


def run_prediction(args: argparse.Namespace) -> None:
    frame = read_telemetry(args.csv, training=False)
    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model schema version.")
    if {name: model["features"] for name, model in artifact["components"].items()} != CHANNELS:
        raise ValueError("Model component features differ from the expected configuration.")
    result = diagnose(frame, artifact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Diagnosed {len(result)} observations: {args.output.resolve()}")


def find_training_csv(data_dir: Path) -> Path:
    canonical = data_dir / "uav_scdbn_synthetic_200x4.csv"
    if canonical.is_file():
        return canonical

    matches = sorted(
        path for path in data_dir.glob("uav_scdbn_synthetic_200x4(*).csv")
        if path.is_file()
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"No training CSV found in {data_dir}. Specify --csv.")
    names = ", ".join(path.name for path in matches)
    raise ValueError(f"Several training CSV files found in {data_dir}: {names}. Specify --csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Fit and evaluate the diagnostic models.")
    train.add_argument("--csv", type=Path, help="Training CSV. Auto-detected in --data-dir if omitted.")
    train.add_argument("--output", type=Path, help="Results directory. Default: results_uav in --data-dir.")
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(handler=run_training)

    predict = commands.add_parser("predict", help="Diagnose telemetry using an existing model.")
    predict.add_argument("--csv", type=Path, required=True, help="CSV with telemetry to diagnose.")
    predict.add_argument("--model", type=Path, help="Default: results_uav/model.json in --data-dir.")
    predict.add_argument("--output", type=Path, help="Default: results_uav/diagnoses.csv in --data-dir.")
    predict.set_defaults(handler=run_prediction)

    for command in (train, predict):
        command.add_argument(
            "--data-dir", type=Path, default=Path(__file__).resolve().parent,
            help="UAV_SCDBN project directory. Default: directory containing this script.",
        )

    args = parser.parse_args()
    try:
        results_dir = args.data_dir / "results_uav"
        if args.command == "train":
            if args.csv is None:
                args.csv = find_training_csv(args.data_dir)
            if args.output is None:
                args.output = results_dir
        else:
            if args.model is None:
                args.model = results_dir / "model.json"
            if args.output is None:
                args.output = results_dir / "diagnoses.csv"
        args.handler(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
