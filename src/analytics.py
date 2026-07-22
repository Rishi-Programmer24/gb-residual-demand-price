"""Small, transparent statistical summaries used by the dashboard."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegressionResult:
    slope_per_mw: float
    slope_per_gw: float
    intercept: float
    r_squared: float
    correlation: float
    standard_error_per_gw: float
    ci_low_per_gw: float
    ci_high_per_gw: float
    cluster_count: int
    sample_size: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ForecastErrorImpact:
    threshold_gw: float
    event_average_price: float
    baseline_average_price: float
    difference_gbp_mwh: float
    ci_low_gbp_mwh: float
    ci_high_gbp_mwh: float
    event_spike_rate: float
    baseline_spike_rate: float
    event_sample_size: int
    total_sample_size: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ForecastAccuracy:
    mae_gw: float
    rmse_gw: float
    bias_gw: float
    median_error_gw: float
    p90_absolute_error_gw: float
    positive_miss_rate: float
    large_positive_miss_rate: float
    large_positive_miss_count: int
    sample_size: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _clean_pair(frame: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    values = frame.loc[:, [x, y]].apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _clustered_standard_error(
    design: np.ndarray,
    residuals: np.ndarray,
    clusters: pd.Series,
) -> tuple[np.ndarray, int]:
    """Return a CR1 covariance matrix clustered by delivery date."""
    cluster_codes, unique_clusters = pd.factorize(clusters, sort=False)
    cluster_count = len(unique_clusters)
    observation_count, parameter_count = design.shape
    if cluster_count < 2 or observation_count <= parameter_count:
        return np.full((parameter_count, parameter_count), np.nan), cluster_count

    bread = np.linalg.pinv(design.T @ design)
    meat = np.zeros((parameter_count, parameter_count), dtype=float)
    for code in range(cluster_count):
        mask = cluster_codes == code
        score = design[mask].T @ residuals[mask]
        meat += np.outer(score, score)

    correction = (cluster_count / (cluster_count - 1)) * (
        (observation_count - 1) / (observation_count - parameter_count)
    )
    return correction * bread @ meat @ bread, cluster_count


def _regression_frame(frame: pd.DataFrame, predictor: str) -> pd.DataFrame:
    columns = [predictor, "price_gbp_mwh"]
    if "market_delivery_date" in frame:
        columns.append("market_delivery_date")
    values = frame.loc[:, columns].copy()
    values[predictor] = pd.to_numeric(values[predictor], errors="coerce")
    values["price_gbp_mwh"] = pd.to_numeric(
        values["price_gbp_mwh"], errors="coerce"
    )
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if "market_delivery_date" not in values:
        values["market_delivery_date"] = np.arange(len(values))
    return values


def _run_price_regression(frame: pd.DataFrame, predictor: str) -> RegressionResult:
    values = _regression_frame(frame, predictor)
    if len(values) < 2 or values[predictor].nunique() < 2:
        raise ValueError(f"At least two distinct {predictor} observations are required")

    x = values[predictor].to_numpy(dtype=float)
    y = values["price_gbp_mwh"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = design @ np.array([intercept, slope])
    residuals = y - predicted
    residual_sum = float(np.square(y - predicted).sum())
    total_sum = float(np.square(y - y.mean()).sum())
    r_squared = 1 - residual_sum / total_sum if total_sum else 0.0
    correlation = float(np.corrcoef(x, y)[0, 1])
    covariance, cluster_count = _clustered_standard_error(
        design, residuals, values["market_delivery_date"]
    )
    standard_error_per_gw = float(np.sqrt(max(covariance[1, 1], 0)) * 1000)
    slope_per_gw = float(slope * 1000)

    return RegressionResult(
        slope_per_mw=float(slope),
        slope_per_gw=slope_per_gw,
        intercept=float(intercept),
        r_squared=float(r_squared),
        correlation=correlation,
        standard_error_per_gw=standard_error_per_gw,
        ci_low_per_gw=slope_per_gw - 1.96 * standard_error_per_gw,
        ci_high_per_gw=slope_per_gw + 1.96 * standard_error_per_gw,
        cluster_count=cluster_count,
        sample_size=len(values),
    )


def run_price_wind_regression(frame: pd.DataFrame) -> RegressionResult:
    """Fit a simple OLS line for price against actual wind using NumPy."""
    return _run_price_regression(frame, "wind_actual_mw")


def run_price_residual_demand_regression(frame: pd.DataFrame) -> RegressionResult:
    """Fit price against national demand minus metered wind outturn."""
    return _run_price_regression(frame, "residual_demand_mw")


def run_price_residual_demand_day_fe_regression(
    frame: pd.DataFrame,
) -> RegressionResult:
    """Fit the within-day residual-demand slope with errors clustered by day."""
    values = _regression_frame(frame, "residual_demand_mw")
    if len(values) < 2 or values["market_delivery_date"].nunique() < 2:
        raise ValueError("At least two delivery dates are required for day fixed effects")

    grouped = values.groupby("market_delivery_date", observed=True)
    x = (
        values["residual_demand_mw"]
        - grouped["residual_demand_mw"].transform("mean")
    ).to_numpy(dtype=float)
    y = (
        values["price_gbp_mwh"]
        - grouped["price_gbp_mwh"].transform("mean")
    ).to_numpy(dtype=float)
    if np.allclose(x, 0):
        raise ValueError("Residual demand has no within-day variation")

    design = x[:, None]
    slope = float(np.linalg.lstsq(design, y, rcond=None)[0][0])
    predicted = slope * x
    residuals = y - predicted
    total_sum = float(np.square(y).sum())
    r_squared = 1 - float(np.square(residuals).sum()) / total_sum if total_sum else 0.0
    correlation = float(np.corrcoef(x, y)[0, 1])
    covariance, cluster_count = _clustered_standard_error(
        design, residuals, values["market_delivery_date"]
    )
    standard_error_per_gw = float(np.sqrt(max(covariance[0, 0], 0)) * 1000)
    slope_per_gw = slope * 1000
    return RegressionResult(
        slope_per_mw=slope,
        slope_per_gw=slope_per_gw,
        intercept=float("nan"),
        r_squared=r_squared,
        correlation=correlation,
        standard_error_per_gw=standard_error_per_gw,
        ci_low_per_gw=slope_per_gw - 1.96 * standard_error_per_gw,
        ci_high_per_gw=slope_per_gw + 1.96 * standard_error_per_gw,
        cluster_count=cluster_count,
        sample_size=len(values),
    )


def summarize_forecast_accuracy(
    frame: pd.DataFrame,
    threshold_gw: float = 2.0,
) -> ForecastAccuracy:
    """Summarize the actual-minus-forecast wind error distribution."""
    if threshold_gw <= 0:
        raise ValueError("threshold_gw must be positive")
    errors = pd.to_numeric(frame["forecast_error_gw"], errors="coerce").dropna()
    if errors.empty:
        raise ValueError("No complete wind forecast errors are available")
    values = errors.to_numpy(dtype=float)
    absolute = np.abs(values)
    large_positive = values > threshold_gw
    return ForecastAccuracy(
        mae_gw=float(absolute.mean()),
        rmse_gw=float(np.sqrt(np.square(values).mean())),
        bias_gw=float(values.mean()),
        median_error_gw=float(np.median(values)),
        p90_absolute_error_gw=float(np.quantile(absolute, 0.9)),
        positive_miss_rate=float(np.mean(values > 0)),
        large_positive_miss_rate=float(np.mean(large_positive)),
        large_positive_miss_count=int(large_positive.sum()),
        sample_size=int(len(values)),
    )


def _bootstrap_difference(
    event_prices: np.ndarray,
    baseline_prices: np.ndarray,
    *,
    samples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if len(event_prices) < 2 or len(baseline_prices) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    differences = np.empty(samples, dtype=float)
    for index in range(samples):
        differences[index] = rng.choice(
            event_prices, len(event_prices), replace=True
        ).mean() - rng.choice(
            baseline_prices, len(baseline_prices), replace=True
        ).mean()
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def analyze_forecast_error_impact(
    frame: pd.DataFrame,
    threshold_gw: float = 2.0,
) -> ForecastErrorImpact:
    """Compare prices for positive forecast misses against all other hours."""
    if threshold_gw <= 0:
        raise ValueError("threshold_gw must be positive")
    values = _clean_pair(frame, "forecast_error_gw", "price_gbp_mwh")
    if values.empty:
        raise ValueError("No complete forecast-error and price observations")

    is_event = values["forecast_error_gw"] > threshold_gw
    event = values.loc[is_event, "price_gbp_mwh"].to_numpy(dtype=float)
    baseline = values.loc[~is_event, "price_gbp_mwh"].to_numpy(dtype=float)
    if not len(event) or not len(baseline):
        raise ValueError(
            "The selected threshold must leave observations in both groups"
        )

    spike_level = float(values["price_gbp_mwh"].quantile(0.9))
    low, high = _bootstrap_difference(event, baseline)
    return ForecastErrorImpact(
        threshold_gw=float(threshold_gw),
        event_average_price=float(event.mean()),
        baseline_average_price=float(baseline.mean()),
        difference_gbp_mwh=float(event.mean() - baseline.mean()),
        ci_low_gbp_mwh=low,
        ci_high_gbp_mwh=high,
        event_spike_rate=float(np.mean(event > spike_level)),
        baseline_spike_rate=float(np.mean(baseline > spike_level)),
        event_sample_size=int(len(event)),
        total_sample_size=int(len(values)),
    )


def takeaway(impact: ForecastErrorImpact) -> str:
    direction = "lower" if impact.difference_gbp_mwh < 0 else "higher"
    return (
        f"When actual wind exceeded the gate-time forecast by more than "
        f"{impact.threshold_gw:g} GW, day-ahead prices in this sample were "
        f"£{abs(impact.difference_gbp_mwh):.1f}/MWh {direction} on average than "
        f"other hours (n={impact.event_sample_size})."
    )


def merit_order_takeaway(
    pooled: RegressionResult,
    day_fixed_effects: RegressionResult,
) -> str:
    pooled_direction = "higher" if pooled.slope_per_gw >= 0 else "lower"
    within_direction = "higher" if day_fixed_effects.slope_per_gw >= 0 else "lower"
    return (
        f"Each additional 1 GW of residual demand was associated with "
        f"£{abs(pooled.slope_per_gw):.2f}/MWh {pooled_direction} prices in pooled "
        f"OLS and £{abs(day_fixed_effects.slope_per_gw):.2f}/MWh "
        f"{within_direction} prices within a delivery day."
    )
