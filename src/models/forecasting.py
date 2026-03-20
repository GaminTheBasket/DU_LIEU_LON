"""Các hàm hỗ trợ dự báo chuỗi thời gian."""

from __future__ import annotations

from typing import Optional

import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:  # pragma: no cover
    ARIMA = None  # type: ignore


def create_time_series_features(
    df: pd.DataFrame, date_col: str = "reservation_status_date"
) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["dayofweek"] = df[date_col].dt.dayofweek
    return df


def forecast_cancellations_time_series(
    df: pd.DataFrame,
    date_col: str = "reservation_status_date",
    target_col: str = "is_canceled",
    periods: int = 30,
) -> Optional[pd.Series]:
    if ARIMA is None:
        raise ImportError(
            "statsmodels là cần thiết cho dự báo chuỗi thời gian. Cài đặt bằng `pip install statsmodels`."
        )

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    ts = (
        df.groupby(pd.Grouper(key=date_col, freq="D"))[target_col]
        .mean()
        .dropna()
        .asfreq("D")
        .fillna(method="ffill")
    )

    model = ARIMA(ts, order=(5, 1, 0))
    fitted = model.fit()
    forecast = fitted.get_forecast(steps=periods)
    return forecast.predicted_mean
