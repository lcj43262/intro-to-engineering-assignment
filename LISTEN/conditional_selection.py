"""Sensitivity analysis of LISTEN-U's existing min-max linear utility.

One explicitly unresolved weight w varies; other final LLM weights stay fixed.
U_i(w) = intercept_i + normalized_attribute_i * w. Intersect pairwise
inequalities to find every candidate's winning interval, in O(n²) time.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List

import pandas as pd


def _number(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("Expected a finite number, not a boolean")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Expected a finite number, got {value!r}") from exc


def validate_settings(settings: Dict[str, Any], numeric_metrics: List[str]) -> None:
    if not isinstance(settings, dict) or settings.get("field") not in numeric_metrics:
        raise ValueError("conditional_selection.field must be a numeric metric")
    if not isinstance(settings.get("scope_note"), str) or not settings["scope_note"].strip():
        raise ValueError("conditional_selection.scope_note must explain the assumed preference scope")
    if "min_weight" not in settings or "max_weight" not in settings:
        raise ValueError("Specify min_weight/max_weight explicitly; null means unbounded")
    low, high = settings["min_weight"], settings["max_weight"]
    low = None if low is None else _number(low)
    high = None if high is None else _number(high)
    if low is not None and high is not None and low > high:
        raise ValueError("min_weight cannot exceed max_weight")
    if "seconds_per_hour" in settings and _number(settings["seconds_per_hour"]) <= 0:
        raise ValueError("seconds_per_hour must be positive")
    if "currency" in settings and (
        not isinstance(settings["currency"], str) or not settings["currency"].strip()
    ):
        raise ValueError("currency must be a non-empty string")


def filter_confirmed_constraints(df: pd.DataFrame, rules: List[dict]) -> pd.DataFrame:
    """Filter only manually confirmed YAML rules; keep source indices."""
    if not isinstance(rules, list):
        raise ValueError("confirmed_constraints must be a list")
    mask = pd.Series(True, index=df.index)
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {"field", "op", "value"}:
            raise ValueError("Each confirmed constraint needs field, op, value")
        field, op, value = rule["field"], rule["op"], rule["value"]
        if field not in df.columns:
            raise ValueError(f"Unknown constraint field: {field}")
        if op in ("<=", ">="):
            threshold = _number(value)
            values = df[field].map(_number)
            current = values <= threshold if op == "<=" else values >= threshold
        elif op in ("==", "!=") and isinstance(value, str):
            current = df[field].astype(str) == value
            if op == "!=":
                current = ~current
        elif op == "in" and isinstance(value, list) and value and all(
            isinstance(item, str) for item in value
        ):
            current = df[field].astype(str).isin(value)
        else:
            raise ValueError(f"Unsupported constraint operator/value: {op}")
        mask &= current
    return df.loc[mask].copy()


def analyze_weight_intervals(
    df: pd.DataFrame, weights: Dict[str, Any], settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Same normalization as UtilityIteration; exact fractions retain all ties."""
    validate_settings(settings, list(weights))
    field = settings["field"]
    if df.empty:
        raise ValueError("No candidate satisfies the confirmed constraints")
    if not df.index.is_unique:
        raise ValueError("Candidate indices must be unique")
    fixed_weights = {column: _number(value) for column, value in weights.items()}
    columns, ranges = {}, {}
    for column in fixed_weights:
        if column not in df.columns:
            raise ValueError(f"Missing weighted column: {column}")
        values = [_number(value) for value in df[column]]
        minimum, span = min(values), max(values) - min(values)
        ranges[column] = span
        columns[column] = [(v - minimum) / span if span else Fraction(0) for v in values]
    slopes = columns[field]
    intercepts = [sum((fixed_weights[c] * columns[c][i]
                       for c in columns if c != field), Fraction(0))
                  for i in range(len(df))]
    domain_low = None if settings["min_weight"] is None else _number(settings["min_weight"])
    domain_high = None if settings["max_weight"] is None else _number(settings["max_weight"])

    def winners_at(value: Fraction) -> List[int]:
        scores = [base + slope * value for base, slope in zip(intercepts, slopes)]
        best = max(scores)
        return [int(df.index[i]) for i, score in enumerate(scores) if score == best]

    regions, endpoints = [], set()
    for i in range(len(df)):
        low, high, possible = domain_low, domain_high, True
        for j in range(len(df)):
            difference = slopes[i] - slopes[j]
            required = intercepts[j] - intercepts[i]
            if difference == 0:
                if required > 0:
                    possible = False
                    break
                continue
            boundary = required / difference
            if difference > 0:
                low = boundary if low is None else max(low, boundary)
            else:
                high = boundary if high is None else min(high, boundary)
            if low is not None and high is not None and low > high:
                possible = False
                break
        if not possible:
            continue
        endpoints.update(v for v in (low, high) if v is not None)
        regions.append({
            "winner_idx": int(df.index[i]), "solution": df.iloc[i].to_dict(),
            "min_weight": None if low is None else str(low),
            "max_weight": None if high is None else str(high),
            "endpoints_inclusive": True,
        })

    # Money/hour conversion is meaningful only if other attributes' scores
    # cancel. Otherwise keep the native normalized-weight boundary explicitly.
    price_field = settings.get("price_field")
    price_weight = fixed_weights.get(price_field, Fraction(0))
    money_factor = None
    if (price_field != field and price_field in columns and price_weight < 0
            and ranges[price_field] > 0 and ranges[field] > 0
            and settings.get("currency") and settings.get("seconds_per_hour")
            and domain_high is not None and domain_high <= 0
            and all(w == 0 or ranges[c] == 0 for c, w in fixed_weights.items()
                    if c not in (price_field, field))):
        money_factor = (ranges[price_field] * _number(settings["seconds_per_hour"])
                        / (-price_weight * ranges[field]))
    for region in regions:
        if money_factor is not None:
            region["arrival_value_per_hour"] = {
                "min": None if region["max_weight"] is None else str(-_number(region["max_weight"]) * money_factor),
                "max": None if region["min_weight"] is None else str(-_number(region["min_weight"]) * money_factor),
                "currency": settings["currency"],
            }
    boundaries = []
    for value in sorted(endpoints):
        tied = winners_at(value)
        if len(tied) > 1:
            boundary = {"weight": str(value), "winner_indices": tied}
            if money_factor is not None:
                boundary.update(arrival_value_per_hour=str(-value * money_factor),
                                currency=settings["currency"])
                # Compare adjacent arrival times, including all members of a tie.
                ordered = sorted(tied, key=lambda idx: (_number(df.loc[idx, field]), idx))
                boundary["tradeoffs"] = []
                for early, late in zip(ordered, ordered[1:]):
                    hours = ((_number(df.loc[late, field]) - _number(df.loc[early, field]))
                             / _number(settings["seconds_per_hour"]))
                    extra = _number(df.loc[early, price_field]) - _number(df.loc[late, price_field])
                    boundary["tradeoffs"].append({
                        "earlier_idx": early, "later_idx": late,
                        "hours_earlier": str(hours), "extra_price": str(extra),
                    })
            boundaries.append(boundary)
    domain = {"min_weight": None if domain_low is None else str(domain_low),
              "max_weight": None if domain_high is None else str(domain_high)}
    return {
        "field": field, "scope_note": settings["scope_note"],
        "status": "invariant" if all(
            r["min_weight"] == domain["min_weight"] and r["max_weight"] == domain["max_weight"]
            for r in regions) else "conditional",
        "domain": domain,
        "fixed_weights": {k: str(v) for k, v in fixed_weights.items() if k != field},
        "model_weight_reference_only": str(fixed_weights[field]),
        "candidate_count": len(df), "regions": regions, "boundaries": boundaries,
        "normalization": "LISTEN-U min-max; constant columns become zero",
        "money_conversion_available": money_factor is not None,
    }


def print_conditional_summary(result: Dict[str, Any]) -> None:
    print("\n条件推荐：")
    print(f"权重变量：{result['field']}（w）")
    if result["status"] == "invariant":
        print("指定范围内最优方案集合不变。")
    for region in result["regions"]:
        low, high = region["min_weight"], region["max_weight"]
        label = region["solution"].get("unique_id", region["winner_idx"])
        print(f"  方案 {label}（idx={region['winner_idx']}）："
              f"{low if low is not None else '-∞'} <= w <= {high if high is not None else '+∞'}")
        if "arrival_value_per_hour" in region:
            money = region["arrival_value_per_hour"]
            print(f"    提前到达的价值：{money['min']} 至 "
                  f"{money['max'] if money['max'] is not None else '+∞'} {money['currency']}/小时")
    for boundary in result["boundaries"]:
        print(f"  w={boundary['weight']} 时并列：{boundary['winner_indices']}")
        if "arrival_value_per_hour" in boundary:
            print(f"    等价边界：{boundary['arrival_value_per_hour']} {boundary['currency']}/小时")
            for tradeoff in boundary["tradeoffs"]:
                print(f"    idx={tradeoff['earlier_idx']} 比 idx={tradeoff['later_idx']} "
                      f"早 {tradeoff['hours_earlier']} 小时，多付 {tradeoff['extra_price']} {boundary['currency']}")

