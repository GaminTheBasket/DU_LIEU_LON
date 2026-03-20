"""Các hàm hỗ trợ khai thác luật kết hợp."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from mlxtend.frequent_patterns import apriori, association_rules


def find_association_rules(
    df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.2,
    min_lift: Optional[float] = None,
) -> pd.DataFrame:
    frequent = apriori(df, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    if min_lift is not None:
        rules = rules[rules["lift"] >= min_lift]
    return rules.sort_values(by="lift", ascending=False)


def analyze_cancellation_patterns(
    rules: pd.DataFrame, cancellation_label: str = "is_canceled_1"
) -> pd.DataFrame:
    if "consequents" not in rules.columns:
        return rules
    mask = rules["consequents"].astype(str).str.contains(cancellation_label)
    return rules[mask]
