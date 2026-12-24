"""Walk-forward forecasts of the hourly GB day-ahead reference price.

Run offline with ``python -m src.ml``. The script reads the committed analysis
CSV, builds gate-time features, refits every model at the start of each test
month on expanding history and writes predictions and scores to
``outputs/ml``.

Timing rule: for market delivery day D the information cutoff is the 09:50
Europe/London N2EX gate on D-1. Features may use

* the latest WINDFOR forecast issued by that cutoff (already selected by the
  pipeline and audited here),
* day-ahead prices for market day D-1 and D-7 (auctions that had cleared),
* INDO demand for market day D-2 (D-1 is only partly metered at the cutoff),
* the calendar.

Wind and demand are checked against release timestamps. Supply --price-releases
for point-in-time price features and training labels. Otherwise the historical
IMRP snapshot is used under an explicit availability assumption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from src.releases import as_of, lag_source, read_releases

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "merged_clean.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ml"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

LONDON = ZoneInfo("Europe/London")
UTC = ZoneInfo("UTC")

INDO_PATH = DATA_PATH.with_name("indo_releases.csv.gz")
TIMING_LABEL = "Retrospective with assumed IMRP availability"
FIT_START = date(2024, 7, 29)
TEST_START = date(2025, 2, 1)
SEED = 0
ALERT_THRESHOLD = 0.10
QUANTILES = (0.1, 0.5, 0.9)
BOOTSTRAP_REPS = 2000

GBM_PARAMS = {
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "learning_rate": 0.05,
    "early_stopping": False,
    "random_state": SEED,
}

CONTINUOUS = [
    "wind_forecast_gw",
    "demand_lag_2d_gw",
    "price_lag_1d",
    "price_lag_7d",
    "month_sin",
    "month_cos",
]
LINEAR_FEATURES = CONTINUOUS + ["hour_sin", "hour_cos", "weekday"]
FE_FEATURES = CONTINUOUS + ["hour_of_week"]
GBM_FEATURES = LINEAR_FEATURES
GBM_NO_WIND_FEATURES = [c for c in GBM_FEATURES if c != "wind_forecast_gw"]

POINT_MODELS = {
    "persistence_1d": "Yesterday, same hour",
    "persistence_7d": "Last week, same hour",
    "linear": "Linear (OLS)",
    "fixed_effects": "Hour-of-week fixed effects",
    "gbm": "Gradient boosting",
}
CLASSIFIERS = {
    "logistic": "Logistic regression",
    "gbm": "Gradient boosting",
}


# ---------------------------------------------------------------------------
# Data and features
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_cutoff_utc(delivery_day: date) -> pd.Timestamp:
    """09:50 Europe/London on the day before market delivery day D."""
    local = datetime.combine(delivery_day - timedelta(days=1), time(9, 50), tzinfo=LONDON)
    return pd.Timestamp(local.astimezone(UTC))


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["delivery_start_utc"] = pd.to_datetime(frame["delivery_start_utc"], utc=True)
    for column in ("forecast_published_at_utc", "forecast_cutoff_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["market_delivery_date"] = pd.to_datetime(frame["market_delivery_date"]).dt.date
    return frame.sort_values("delivery_start_utc").reset_index(drop=True)


def validate_dataset(frame: pd.DataFrame) -> None:
    """Reject duplicate keys, unexpected gaps and forecasts issued after the gate."""
    if frame["delivery_start_utc"].duplicated().any():
        raise ValueError("Duplicate UTC delivery keys in the analysis dataset")
    steps = frame["delivery_start_utc"].diff().dropna()
    if not steps.eq(pd.Timedelta(hours=1)).all():
        gaps = frame.loc[steps.index[steps.ne(pd.Timedelta(hours=1))], "delivery_start_utc"]
        raise ValueError(f"Unexpected gaps before: {list(gaps.astype(str))[:5]}")
    local_market_day = (
        frame["delivery_start_utc"].dt.tz_convert(LONDON) + pd.Timedelta(hours=1)
    ).dt.date
    if not local_market_day.eq(frame["market_delivery_date"]).all():
        raise ValueError("market_delivery_date disagrees with the UTC interval start")
    gates = frame["market_delivery_date"].map(gate_cutoff_utc)
    if not gates.eq(frame["forecast_cutoff_utc"]).all():
        raise ValueError("Stored forecast cutoffs disagree with the 09:50 London gate")
    if frame["forecast_published_at_utc"].isna().any():
        raise ValueError("Missing wind publication time")
    if (frame["forecast_published_at_utc"] > gates).any():
        raise ValueError("A wind forecast was published after the gate")


def _hourly_source_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """One value per (market day, local clock hour).

    The repeated autumn 01:00 hour is averaged. The missing spring 01:00 hour
    is filled from the same source day's 00:00 and flagged.
    """
    values = (
        frame.groupby(["market_delivery_date", "local_hour"], as_index=False)[column]
        .mean()
    )
    grid = pd.MultiIndex.from_product(
        [frame["market_delivery_date"].unique(), range(24)],
        names=["market_delivery_date", "local_hour"],
    )
    table = values.set_index(["market_delivery_date", "local_hour"]).reindex(grid)
    table["substituted"] = False
    missing = table[column].isna()
    for (day, hour) in table.index[missing]:
        if hour == 1 and not np.isnan(table.loc[(day, 0), column]):
            table.loc[(day, 1), column] = table.loc[(day, 0), column]
            table.loc[(day, 1), "substituted"] = True
    unexpected = table[column].isna()
    if unexpected.any():
        raise ValueError(f"Unexpected missing source hours: {list(table.index[unexpected])[:5]}")
    return table.reset_index()


def _attach_lag(
    features: pd.DataFrame,
    source: pd.DataFrame,
    column: str,
    days: int,
    name: str,
) -> pd.DataFrame:
    lookup = source.rename(
        columns={
            "market_delivery_date": f"{name}_source_date",
            column: name,
            "substituted": f"{name}_substituted",
        }
    )
    features[f"{name}_source_date"] = [
        d - timedelta(days=days) for d in features["market_delivery_date"]
    ]
    merged = features.merge(
        lookup, on=[f"{name}_source_date", "local_hour"], how="left", validate="many_to_one"
    )
    merged[f"{name}_substituted"] = merged[f"{name}_substituted"].astype("boolean").fillna(False)
    return merged


def build_features(frame: pd.DataFrame, prices_asof=None, indo_path=INDO_PATH) -> pd.DataFrame:
    """Return one row per UTC interval with gate-time features and provenance."""
    validate_dataset(frame)
    local = frame["delivery_start_utc"].dt.tz_convert(LONDON)
    base = frame.loc[
        :,
        [
            "delivery_start_utc",
            "market_delivery_date",
            "price_gbp_mwh",
            "wind_forecast_gw",
            "demand_actual_gw",
            "forecast_published_at_utc",
        ],
    ].copy()
    base["delivery_start_local"] = local
    base["local_hour"] = local.dt.hour
    base["gate_cutoff_utc"] = base["market_delivery_date"].map(gate_cutoff_utc)

    features = base.drop(columns=["demand_actual_gw"])
    indo = read_releases(indo_path, "demand")
    for days, name in [(1, "price_lag_1d"), (7, "price_lag_7d"), (2, "demand_lag_2d_gw")]:
        column = "demand" if days == 2 else "price_gbp_mwh"
        releases = indo if days == 2 else prices_asof
        if releases is None:
            table = _hourly_source_table(base, column)
        else:
            selected = lag_source(base, releases, days, gate_cutoff_utc)
            source = base.loc[selected.index, ["market_delivery_date", "local_hour"]].join(selected)
            table = _hourly_source_table(source, column)
            # Preserve the last publication needed for a repeated local hour.
            keys = ["market_delivery_date", "local_hour"]
            published = source.groupby(keys).published_at_utc.max()
            lookup = table[keys].copy()
            lookup.loc[table.substituted, "local_hour"] = 0
            table[name + "_published_at_utc"] = published.reindex(pd.MultiIndex.from_frame(lookup)).array
        features = _attach_lag(features, table, column, days, name)

    weekday = features["delivery_start_local"].dt.weekday
    month = features["delivery_start_local"].dt.month
    features["weekday"] = weekday
    features["hour_of_week"] = weekday * 24 + features["local_hour"]
    features["hour_sin"] = np.sin(2 * np.pi * features["local_hour"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * features["local_hour"] / 24)
    features["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    features["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    features["is_negative"] = features["price_gbp_mwh"] < 0

    features = features.sort_values("delivery_start_utc").reset_index(drop=True)
    if features["delivery_start_utc"].duplicated().any():
        raise ValueError("Feature construction duplicated a UTC key")
    return features


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    fold_id: int
    test_start: date
    test_end: date
    refit_cutoff_utc: pd.Timestamp
    train_start: date
    train_end: date

    def as_dict(self) -> dict[str, str | int]:
        return {
            "fold_id": self.fold_id,
            "refit_cutoff_utc": self.refit_cutoff_utc.isoformat(),
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
        }


def make_folds(features: pd.DataFrame, test_start: date = TEST_START) -> list[Fold]:
    """Monthly expanding-window folds.

    Each fold is refit at the gate for the first day of its test month. The
    training labels are every market day before that month, which had all
    cleared by that gate.
    """
    last_day = max(features["market_delivery_date"])
    folds: list[Fold] = []
    month_start = test_start
    fold_id = 1
    while month_start <= last_day:
        next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
        folds.append(
            Fold(
                fold_id=fold_id,
                test_start=month_start,
                test_end=min(next_month - timedelta(days=1), last_day),
                refit_cutoff_utc=gate_cutoff_utc(month_start),
                train_start=FIT_START,
                train_end=month_start - timedelta(days=1),
            )
        )
        month_start = next_month
        fold_id += 1
    return folds


def _split(features: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = features["market_delivery_date"]
    train = features[(days >= fold.train_start) & (days <= fold.train_end)]
    test = features[(days >= fold.test_start) & (days <= fold.test_end)]
    return train, test


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _one_hot(column: str, categories: int) -> OneHotEncoder:
    return OneHotEncoder(
        categories=[list(range(categories))], drop="first", sparse_output=False
    )


def linear_model() -> Pipeline:
    encode = ColumnTransformer(
        [
            ("numeric", "passthrough", CONTINUOUS + ["hour_sin", "hour_cos"]),
            ("weekday", _one_hot("weekday", 7), ["weekday"]),
        ]
    )
    return Pipeline([("encode", encode), ("ols", LinearRegression())])


def fixed_effects_model() -> Pipeline:
    encode = ColumnTransformer(
        [
            ("numeric", "passthrough", CONTINUOUS),
            ("hour_of_week", _one_hot("hour_of_week", 168), ["hour_of_week"]),
        ]
    )
    return Pipeline([("encode", encode), ("ols", LinearRegression())])


def _weekday_mask(columns: list[str]) -> list[bool]:
    return [c == "weekday" for c in columns]


def gbm_regressor(columns: list[str], **loss: object) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        categorical_features=_weekday_mask(columns), **GBM_PARAMS, **loss
    )


def logistic_classifier() -> Pipeline:
    encode = ColumnTransformer(
        [
            ("numeric", StandardScaler(), CONTINUOUS + ["hour_sin", "hour_cos"]),
            ("weekday", _one_hot("weekday", 7), ["weekday"]),
        ]
    )
    return Pipeline(
        [("encode", encode), ("logit", LogisticRegression(max_iter=2000, random_state=SEED))]
    )


def gbm_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=_weekday_mask(GBM_FEATURES), **GBM_PARAMS
    )


def _fit_probability(model, train: pd.DataFrame, test: pd.DataFrame, columns: list[str]):
    labels = train["is_negative"].astype(int)
    if labels.nunique() < 2:
        return np.full(len(test), float(labels.mean()))
    model.fit(train[columns], labels)
    return model.predict_proba(test[columns])[:, 1]


def run_fold(features: pd.DataFrame, fold: Fold, prices_asof=None) -> pd.DataFrame:
    train, test = _split(features, fold)
    if prices_asof is not None:
        train = train.copy()
        labels = as_of(train.delivery_start_utc, fold.refit_cutoff_utc, prices_asof, "price_gbp_mwh")
        train["price_gbp_mwh"] = labels.price_gbp_mwh
        train["is_negative"] = train.price_gbp_mwh < 0
        train["label_release"] = labels.published_at_utc
    train = train.dropna(subset=GBM_FEATURES + ["price_gbp_mwh"])
    if train.empty or test.empty:
        raise ValueError(f"Fold {fold.fold_id} has no training or test rows")
    if test[GBM_FEATURES].isna().any().any():
        raise ValueError(f"Fold {fold.fold_id} has missing test features")
    y = train["price_gbp_mwh"]

    out = test.copy()
    out["fold_id"] = fold.fold_id
    out["refit_cutoff_utc"] = fold.refit_cutoff_utc
    if prices_asof is not None:
        out["latest_training_release_utc"] = train.label_release.max()
    out["train_rows"] = len(train)
    out["pred_persistence_1d"] = test["price_lag_1d"]
    out["pred_persistence_7d"] = test["price_lag_7d"]
    out["pred_linear"] = linear_model().fit(train[LINEAR_FEATURES], y).predict(test[LINEAR_FEATURES])
    out["pred_fixed_effects"] = (
        fixed_effects_model().fit(train[FE_FEATURES], y).predict(test[FE_FEATURES])
    )
    out["pred_gbm"] = gbm_regressor(GBM_FEATURES).fit(train[GBM_FEATURES], y).predict(
        test[GBM_FEATURES]
    )
    out["pred_gbm_no_wind"] = (
        gbm_regressor(GBM_NO_WIND_FEATURES)
        .fit(train[GBM_NO_WIND_FEATURES], y)
        .predict(test[GBM_NO_WIND_FEATURES])
    )

    raw = np.column_stack(
        [
            gbm_regressor(GBM_FEATURES, loss="quantile", quantile=q)
            .fit(train[GBM_FEATURES], y)
            .predict(test[GBM_FEATURES])
            for q in QUANTILES
        ]
    )
    out["quantiles_crossed"] = ~(np.diff(raw, axis=1) >= 0).all(axis=1)
    ordered = np.sort(raw, axis=1)
    for index, q in enumerate(QUANTILES):
        out[f"q{int(q * 100):02d}"] = ordered[:, index]

    out["train_negative_rate"] = float(train["is_negative"].mean())
    out["prob_negative_logistic"] = _fit_probability(
        logistic_classifier(), train, test, LINEAR_FEATURES
    )
    out["prob_negative_gbm"] = _fit_probability(gbm_classifier(), train, test, GBM_FEATURES)
    return out


def run_walk_forward(features: pd.DataFrame, folds: list[Fold], prices_asof=None) -> pd.DataFrame:
    return pd.concat([run_fold(features, fold, prices_asof) for fold in folds], ignore_index=True)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _point_scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r_squared": float(1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
    }


def paired_mae_difference(
    predictions: pd.DataFrame, model: str, baseline: str, reps: int = BOOTSTRAP_REPS
) -> dict[str, float]:
    """MAE(model) - MAE(baseline) with a delivery-day block bootstrap interval."""
    actual = predictions["price_gbp_mwh"].to_numpy()
    diff = np.abs(actual - predictions[f"pred_{model}"]) - np.abs(
        actual - predictions[f"pred_{baseline}"]
    )
    daily = (
        pd.DataFrame({"day": predictions["market_delivery_date"], "diff": diff})
        .groupby("day")["diff"]
        .agg(["sum", "size"])
    )
    sums, sizes = daily["sum"].to_numpy(), daily["size"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(daily), size=(reps, len(daily)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "difference_gbp_mwh": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "clusters": int(len(daily)),
    }


def _pinball(actual: np.ndarray, predicted: np.ndarray, q: float) -> float:
    error = actual - predicted
    return float(np.mean(np.maximum(q * error, (q - 1) * error)))


def _brier(labels: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((probability - labels) ** 2))


def _alert_scores(labels: np.ndarray, probability: np.ndarray) -> dict[str, float | int | None]:
    alerts = probability >= ALERT_THRESHOLD
    hits = int((alerts & labels).sum())
    return {
        "events": int(labels.sum()),
        "alerts": int(alerts.sum()),
        "true_alerts": hits,
        "false_alerts": int((alerts & ~labels).sum()),
        "precision": float(hits / alerts.sum()) if alerts.any() else None,
        "recall": float(hits / labels.sum()) if labels.any() else None,
    }


def _month_key(days: pd.Series) -> pd.Series:
    return pd.to_datetime(days).dt.strftime("%Y-%m")


def score(predictions: pd.DataFrame) -> dict[str, object]:
    actual = predictions["price_gbp_mwh"].to_numpy()
    month = _month_key(predictions["market_delivery_date"])

    point = {
        name: {"label": label, **_point_scores(actual, predictions[f"pred_{name}"].to_numpy())}
        for name, label in POINT_MODELS.items()
    }

    monthly_rows = []
    for key, group in predictions.groupby(month):
        row: dict[str, object] = {
            "month": key,
            "hours": int(len(group)),
            "negative_hours": int(group["is_negative"].sum()),
        }
        for name in [*POINT_MODELS, "gbm_no_wind"]:
            row[f"mae_{name}"] = float(
                np.mean(np.abs(group["price_gbp_mwh"] - group[f"pred_{name}"]))
            )
        inside = (group["price_gbp_mwh"] >= group["q10"]) & (group["price_gbp_mwh"] <= group["q90"])
        row["interval_coverage"] = float(inside.mean())
        row["interval_width"] = float((group["q90"] - group["q10"]).mean())
        monthly_rows.append(row)
    months_won = sum(r["mae_gbm"] < r["mae_persistence_1d"] for r in monthly_rows)

    comparisons = {
        f"gbm_vs_{baseline}": paired_mae_difference(predictions, "gbm", baseline)
        for baseline in ("persistence_1d", "persistence_7d", "linear", "fixed_effects")
    }
    ablation = {
        "with_wind_mae": point["gbm"]["mae"],
        "without_wind_mae": _point_scores(actual, predictions["pred_gbm_no_wind"].to_numpy())["mae"],
        # Positive = removing wind makes the forecast worse.
        "wind_value": paired_mae_difference(predictions, "gbm_no_wind", "gbm"),
    }

    inside = (actual >= predictions["q10"]) & (actual <= predictions["q90"])
    quantile = {
        "raw_crossing_rate": float(predictions["quantiles_crossed"].mean()),
        "pinball_loss": {
            f"q{int(q * 100):02d}": _pinball(actual, predictions[f"q{int(q * 100):02d}"].to_numpy(), q)
            for q in QUANTILES
        },
        "coverage_p10_p90": float(inside.mean()),
        "nominal_coverage": 0.8,
        "mean_width_gbp_mwh": float((predictions["q90"] - predictions["q10"]).mean()),
        "p50_mae": float(np.mean(np.abs(actual - predictions["q50"]))),
    }

    labels = predictions["is_negative"].to_numpy(dtype=bool)
    reference = predictions["train_negative_rate"].to_numpy()
    classifier: dict[str, object] = {
        "target": "IMRP below £0/MWh",
        "test_events": int(labels.sum()),
        "test_hours": int(len(labels)),
        "test_prevalence": float(labels.mean()),
        "alert_threshold": ALERT_THRESHOLD,
        "reference_brier": _brier(labels, reference),
        "models": {},
    }
    for name, label in CLASSIFIERS.items():
        probability = predictions[f"prob_negative_{name}"].to_numpy()
        classifier["models"][name] = {
            "label": label,
            "average_precision": float(average_precision_score(labels, probability)),
            "roc_auc": float(roc_auc_score(labels, probability)),
            "brier": _brier(labels, probability),
            **_alert_scores(labels, probability),
        }
    classifier_monthly = []
    for key, group in predictions.groupby(month):
        group_labels = group["is_negative"].to_numpy(dtype=bool)
        row = {"month": key, "events": int(group_labels.sum())}
        row["reference_brier"] = _brier(group_labels, group["train_negative_rate"].to_numpy())
        for name in CLASSIFIERS:
            probability = group[f"prob_negative_{name}"].to_numpy()
            alerts = _alert_scores(group_labels, probability)
            row[f"{name}_alerts"] = alerts["alerts"]
            row[f"{name}_false_alerts"] = alerts["false_alerts"]
            row[f"{name}_precision"] = alerts["precision"]
            row[f"{name}_recall"] = alerts["recall"]
            row[f"{name}_brier"] = _brier(group_labels, probability)
            row[f"{name}_average_precision"] = (
                float(average_precision_score(group_labels, probability))
                if group_labels.any()
                else None
            )
        classifier_monthly.append(row)

    return {
        "point": point,
        "months": len(monthly_rows),
        "months_gbm_beats_yesterday": int(months_won),
        "comparisons": comparisons,
        "wind_ablation": ablation,
        "quantile": quantile,
        "classifier": classifier,
        "monthly": monthly_rows,
        "classifier_monthly": classifier_monthly,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


PREDICTION_COLUMNS = [
    "delivery_start_utc",
    "delivery_start_local",
    "market_delivery_date",
    "gate_cutoff_utc",
    "fold_id",
    "refit_cutoff_utc",
    "train_rows",
    "price_gbp_mwh",
    "is_negative",
    "wind_forecast_gw",
    "forecast_published_at_utc",
    "price_lag_1d_source_date",
    "price_lag_1d_substituted",
    "price_lag_7d_source_date",
    "price_lag_7d_substituted",
    "demand_lag_2d_gw",
    "demand_lag_2d_gw_published_at_utc",
    "demand_lag_2d_gw_source_date",
    "demand_lag_2d_gw_substituted",
    "pred_persistence_1d",
    "pred_persistence_7d",
    "pred_linear",
    "pred_fixed_effects",
    "pred_gbm",
    "pred_gbm_no_wind",
    "q10",
    "q50",
    "q90",
    "quantiles_crossed",
    "train_negative_rate",
    "prob_negative_logistic",
    "prob_negative_gbm",
]


def run(data_path: Path = DATA_PATH, output_dir: Path = OUTPUT_DIR, price_releases=None, indo_path=INDO_PATH) -> dict[str, object]:
    frame = load_dataset(data_path)
    prices = read_releases(price_releases, "price_gbp_mwh") if price_releases else None
    features = build_features(frame, prices, indo_path)
    folds = make_folds(features)
    predictions = run_walk_forward(features, folds, prices)
    scores = score(predictions)

    metrics = {
        "target": "Hourly GB day-ahead reference price (LCCC IMRP), £/MWh",
        "timing_label": TIMING_LABEL,
        "indo_sha256": file_sha256(indo_path),
        "timing_assumptions": {
            "information_cutoff": "09:50 Europe/London on D-1 for market day D",
            "wind_forecast": "Latest WINDFOR issued by the cutoff (publication time verified)",
            "price_lags": "Same local hour on market days D-1 and D-7 (availability assumed)",
            "demand_lag": "Same local hour on market day D-2 (both INDO releases checked against gate)",
            "training_labels": "Market days before the test month (availability assumed)",
            "clock_changes": (
                "Repeated autumn 01:00 source hour averaged; missing spring 01:00 "
                "source hour filled from 00:00 and flagged"
            ),
        },
        "source_csv": str(data_path.relative_to(PROJECT_ROOT)) if data_path.is_relative_to(PROJECT_ROOT) else str(data_path),
        "source_csv_sha256": file_sha256(data_path),
        "evaluation": {
            "fit_start": FIT_START.isoformat(),
            "test_start": folds[0].test_start.isoformat(),
            "test_end": folds[-1].test_end.isoformat(),
            "folds": len(folds),
            "predictions_per_model": int(len(predictions)),
            "refit": "Monthly at the first gate of each test month, expanding window",
        },
        "model_settings": {
            "gradient_boosting": GBM_PARAMS,
            "quantiles": list(QUANTILES),
            "linear_features": LINEAR_FEATURES,
            "fixed_effects_features": FE_FEATURES,
            "gbm_features": GBM_FEATURES,
            "gbm_no_wind_features": GBM_NO_WIND_FEATURES,
            "seed": SEED,
            "bootstrap": f"{BOOTSTRAP_REPS} delivery-day block resamples",
        },
        "folds": [fold.as_dict() for fold in folds],
        **scores,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = PREDICTION_COLUMNS.copy()
    if price_releases:
        metrics["timing_label"] = "Point-in-time using supplied IMRP releases"
        metrics["price_releases_sha256"] = file_sha256(price_releases)
        metrics["timing_assumptions"].update(
            price_lags="Latest D-1 and D-7 releases by forecast gate",
            training_labels="Latest available release per interval by refit cutoff",
        )
        columns += ["price_lag_1d_published_at_utc", "price_lag_7d_published_at_utc",
                    "latest_training_release_utc"]
    predictions.loc[:, columns].to_csv(
        output_dir / PREDICTIONS_PATH.name, index=False, float_format="%.6f"
    )
    (output_dir / METRICS_PATH.name).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def _summary(metrics: dict[str, object]) -> str:
    lines = [f"{metrics['timing_label']}: {metrics['evaluation']}"]
    for name, values in metrics["point"].items():
        lines.append(f"  {values['label']:<28} MAE £{values['mae']:.2f}  RMSE £{values['rmse']:.2f}")
    wind = metrics["wind_ablation"]["wind_value"]
    lines.append(
        f"  Removing wind changes GBM MAE by £{wind['difference_gbp_mwh']:+.2f} "
        f"(95% CI £{wind['ci_low']:+.2f} to £{wind['ci_high']:+.2f})"
    )
    q = metrics["quantile"]
    lines.append(
        f"  P10-P90 coverage {q['coverage_p10_p90']:.1%}, width £{q['mean_width_gbp_mwh']:.2f}"
    )
    for values in metrics["classifier"]["models"].values():
        lines.append(
            f"  {values['label']:<28} AP {values['average_precision']:.3f}  "
            f"Brier {values['brier']:.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--price-releases", type=Path)
    parser.add_argument("--indo", type=Path, default=INDO_PATH)
    args = parser.parse_args()
    print(_summary(run(args.data, args.output, args.price_releases, args.indo)))


if __name__ == "__main__":
    main()
