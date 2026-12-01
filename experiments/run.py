"""Chronological newsvendor backtests and controlled demand simulations."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "newsvendor-mpl"))
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt

COSTS = {"overage": (2, 1), "equal": (1, 1), "underage": (1, 2)}
METHODS = {
    "historical_mean": "Среднее",
    "last_week": "Прошлая неделя",
    "historical_quantile": "Общий квантиль",
    "weekday_quantile": "Квантиль по дням недели",
    "calendar_regression": "Только календарь",
    "history_regression": "Только история",
    "full_regression": "Календарь + история",
    "boosting": "Бустинг",
    "oracle": "Квантиль генератора",
}
LAGS = ["lag1", "lag7", "mean7", "mean28"]
REFERENCE = "historical_quantile"


def simulate(seed, regime, strength, dishes=6, days=336):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    weekday = np.array([0, -1, 1, 2, 5, 9, 6])
    frames = []
    for dish in range(dishes):
        base = 22 + 6 * dish + weekday[dates.dayofweek] * (1 + dish / 10)
        state = np.zeros(days)
        if regime == "persistent":
            for t, innovation in enumerate(rng.normal(0, 3.0, days)[1:], 1):
                state[t] = 0.9 * state[t - 1] + innovation
        sigma = 3.5
        demand = np.maximum(0, np.rint(base + state + rng.normal(0, sigma, days)))
        # Capacity draws are independent of latent shocks and shared across censoring levels.
        capacity = np.maximum(0, np.rint(base + rng.normal(strength, 4, days)))
        sales = demand if math.isinf(strength) else np.minimum(demand, capacity)
        frames.append(pd.DataFrame({
            "date": dates, "dish": f"dish_{dish + 1}", "sales": sales,
            "demand": demand, "signal": base + state, "sigma": sigma,
        }))
    return pd.concat(frames, ignore_index=True)


def load_panel(path):
    frame = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    required = ["date", "dish", "sales"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Required columns: {', '.join(required)}")
    frame = frame[required].copy()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    frame["sales"] = pd.to_numeric(frame["sales"], errors="raise")
    if frame.empty or frame.isna().any().any():
        raise ValueError("The daily panel must contain complete rows.")
    frame["date"] = frame["date"].dt.normalize()
    frame["dish"] = frame["dish"].astype(str).str.strip()
    sales = frame["sales"].to_numpy()
    if (frame["dish"] == "").any() or not (np.isfinite(sales) & (sales >= 0)
                                           & (sales == np.floor(sales))).all():
        raise ValueError("Dish IDs must be nonempty and sales must be finite nonnegative integers.")
    if frame.duplicated(["date", "dish"]).any():
        raise ValueError("Expected one row per calendar date and dish. Aggregate upstream.")
    return frame


def features(dish):
    panel = dish.set_index("date").sort_index().asfreq("D")
    history = panel["sales"].shift(1)
    panel["lag1"] = history
    panel["lag7"] = panel["sales"].shift(7)
    panel["mean7"] = history.rolling(7, min_periods=1).mean()
    panel["mean28"] = history.rolling(28, min_periods=1).mean()
    calendar = [f"weekday_{day}" for day in range(1, 7)]
    for day, column in enumerate(calendar, 1):
        panel[column] = (panel.index.dayofweek == day).astype(float)
    return panel.dropna(subset=["sales"]), calendar


def empirical_quantile(values, tau):
    return np.quantile(values, tau, method="inverted_cdf")


def evaluate(frame, cutoff, include_oracle=False):
    for dish_id, dish in frame.groupby("dish", sort=True):
        panel, calendar = features(dish)
        train = panel.loc[panel.index < cutoff]
        test = panel.loc[panel.index >= cutoff]
        if test.empty:
            continue
        if len(train) < 56:
            raise ValueError(f"{dish_id}: expected at least 56 observed training dates.")
        median = train["sales"].median()
        train_x = train[calendar + LAGS].fillna(median)
        test_x = test[calendar + LAGS].fillna(median)
        train_y = train["sales"]
        for scenario, (over, under) in COSTS.items():
            tau = under / (over + under)
            common = empirical_quantile(train_y, tau)
            weekdays = train_y.groupby(train.index.dayofweek).agg(
                empirical_quantile, tau=tau
            )
            quantities = {
                "historical_mean": np.full(len(test), train_y.mean()),
                "historical_quantile": np.full(len(test), common),
                "weekday_quantile": weekdays.reindex(test.index.dayofweek).fillna(common).to_numpy(),
                "last_week": test["lag7"].fillna(common).to_numpy(),
            }
            for method, columns in (
                ("calendar_regression", calendar),
                ("history_regression", LAGS),
                ("full_regression", calendar + LAGS),
            ):
                model = QuantileRegressor(quantile=tau, alpha=0, solver="highs")
                model.fit(train_x[columns], train_y)
                quantities[method] = model.predict(test_x[columns])
            boosting = HistGradientBoostingRegressor(
                loss="quantile", quantile=tau, max_iter=60, max_leaf_nodes=7,
                min_samples_leaf=15, l2_regularization=1, early_stopping=False, random_state=0,
            )
            boosting.fit(train_x, train_y)
            quantities["boosting"] = boosting.predict(test_x)
            if include_oracle:
                from statistics import NormalDist

                quantities["oracle"] = test["signal"] + test["sigma"] * NormalDist().inv_cdf(tau)

            for method, raw in quantities.items():
                target_names = ["sales", "demand"] if "demand" in test else ["sales"]
                for target in target_names:
                    if method == "oracle" and target == "sales":
                        continue
                    q = np.maximum(0, np.floor(np.asarray(raw) + 0.5))
                    error = q - test[target].to_numpy()
                    surplus = np.maximum(error, 0)
                    shortage = np.maximum(-error, 0)
                    yield pd.DataFrame({
                        "date": test.index, "dish": dish_id, "cost": scenario, "target": target,
                        "method": method, "quantity": q, "actual": test[target].to_numpy(),
                        "surplus": surplus, "shortage": shortage,
                        "loss": over * surplus + under * shortage,
                    })


def bootstrap(values, grouped_by_seed):
    rng = np.random.default_rng(901)
    numerators, denominators = values.T
    units = len(values)
    if grouped_by_seed:
        indices = rng.integers(units, size=(1000, units))
    else:
        # Resample contiguous 7-calendar-day blocks, retaining dependence across dishes.
        dates_per_block = 7
        starts = rng.integers(units, size=(1000, math.ceil(units / dates_per_block)))
        indices = ((starts[:, :, None] + np.arange(dates_per_block)) % units).reshape(
            1000, -1
        )[:, :units]
    weights = denominators[indices].sum(axis=1)
    valid = weights > 0
    delta = numerators[indices[valid]].sum(axis=1) / weights[valid]
    return np.quantile(delta, [0.025, 0.975])


def summarize(predictions, synthetic):
    rows = []
    group_columns = ["regime", "censoring", "cost", "target"]
    for keys, group in predictions.groupby(group_columns, sort=True):
        unit = "seed" if synthetic else "date"
        method_metrics = group.groupby("method")[["loss", "surplus", "shortage"]].mean()
        coverage = group.assign(covered=group["quantity"] >= group["actual"]).groupby(
            "method"
        )["covered"].mean()
        unit_losses = group.pivot_table(index=unit, columns="method", values="loss", aggfunc="sum")
        unit_counts = group[group["method"] == REFERENCE].groupby(unit).size()
        if not synthetic:
            calendar_days = pd.date_range(unit_losses.index.min(), unit_losses.index.max())
            unit_losses = unit_losses.reindex(calendar_days, fill_value=0)
            unit_counts = unit_counts.reindex(calendar_days, fill_value=0)
        base = method_metrics.loc[REFERENCE, "loss"]
        for method, metrics in method_metrics.iterrows():
            row = dict(zip(group_columns, keys))
            comparisons = {}
            references = [REFERENCE, "weekday_quantile"]
            if method == "full_regression":
                references += ["calendar_regression", "history_regression"]
            for reference in references:
                difference = (unit_losses[method] - unit_losses[reference]).to_numpy()
                low, high = bootstrap(np.column_stack([difference, unit_counts]), synthetic)
                comparisons.update({
                    f"delta_vs_{reference}": difference.sum() / unit_counts.sum(),
                    f"ci_low_vs_{reference}": low, f"ci_high_vs_{reference}": high,
                })
            row.update(
                method=method, n_predictions=int(unit_counts.sum()), mean_loss=metrics["loss"],
                mean_surplus=metrics["surplus"], mean_shortage=metrics["shortage"],
                coverage=coverage[method],
                improvement_pct=100 * (base - metrics["loss"]) / base if base else np.nan,
                **comparisons,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def figures(summary, output, synthetic):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    if synthetic:
        subset = summary.query("cost == 'equal' and target == 'demand' and censoring == 'none'")
        methods = list(METHODS)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, layout="constrained")
        for ax, regime, title in zip(axes, ["weekly", "persistent"],
                                    ["Недельный цикл", "Недельный цикл и инерция спроса"]):
            loss = subset[subset["regime"] == regime].set_index("method")["mean_loss"]
            ax.barh([METHODS[key] for key in methods], loss.reindex(methods),
                    color=["white" if key != "full_regression" else "0.35" for key in methods],
                    edgecolor="black")
            ax.invert_yaxis()
            ax.set(title=title, xlabel="Средние потери на блюдо-день")
        fig.savefig(output / "regimes.svg")
        fig.savefig(output / "regimes.png", dpi=180)
        plt.close(fig)

    comparison = ["weekday_quantile", "full_regression", "boosting"]
    subset = summary[(summary["cost"] == "equal") & summary["method"].isin(comparison)]
    regimes = ["weekly", "persistent"] if synthetic else ["observed"]
    rates = ["none", "mild", "strong"] if synthetic else ["unknown"]
    targets = ["sales", "demand"] if synthetic else ["sales"]
    fig, axes = plt.subplots(len(targets), len(regimes), squeeze=False,
                             figsize=(10 if synthetic else 6, 6 if synthetic else 4),
                             layout="constrained")
    target_labels = {"sales": "продажи", "demand": "потенциальный спрос"}
    regime_labels = {"weekly": "Недельный цикл", "persistent": "Инерция спроса",
                     "observed": "Наблюдаемые данные"}
    for i, target in enumerate(targets):
        for j, regime in enumerate(regimes):
            ax = axes[i, j]
            data = subset[(subset["target"] == target) & (subset["regime"] == regime)]
            for method, fmt, shift in zip(comparison, ["o-", "s--", "v:"], [-0.08, 0, 0.08]):
                points = data[data["method"] == method].set_index("censoring").reindex(rates)
                col = "vs_historical_quantile"
                y = points[f"delta_{col}"].to_numpy()
                errors = [y - points[f"ci_low_{col}"], points[f"ci_high_{col}"] - y]
                ax.errorbar(np.arange(len(rates)) + shift, y, yerr=np.maximum(0, errors),
                            fmt=fmt, capsize=3, color="black", label=METHODS[method])
            ax.axhline(0, color="0.6", linewidth=1)
            ax.set_title(f"{regime_labels[regime]} · {target_labels[target]}")
            ax.set_xticks(range(len(rates)), ["Без лимита", "Умеренное", "Сильное"] if synthetic
                          else ["Степень цензурирования неизвестна"])
            ax.set_ylabel("Изменение потерь от общего квантиля")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.savefig(output / "sensitivity.svg")
    fig.savefig(output / "sensitivity.png", dpi=180)
    plt.close(fig)


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    records, diagnostics = [], []
    synthetic = args.sales is None
    if synthetic:
        if args.seeds < 2:
            raise ValueError("Simulation needs at least two seeds for paired uncertainty.")
        levels = {"none": math.inf, "mild": 7, "strong": 1}
        cutoff = pd.Timestamp("2024-01-01") + pd.Timedelta(days=252)
        for regime in ["weekly", "persistent"]:
            for seed in range(args.seeds):
                for label, strength in levels.items():
                    frame = simulate(seed, regime, strength)
                    test = frame[frame["date"] >= cutoff]
                    gap = test["demand"] - test["sales"]
                    diagnostics.append(dict(regime=regime, censoring=label, seed=seed,
                                            fraction_censored=(gap > 0).mean(), mean_hidden=gap.mean()))
                    scored = pd.concat(evaluate(frame, cutoff, include_oracle=True), ignore_index=True)
                    records.append(scored.assign(regime=regime, censoring=label, seed=seed))
    else:
        frame = load_panel(args.sales)
        dates = frame["date"].drop_duplicates().sort_values().tolist()
        cutoff = pd.Timestamp(args.cutoff) if args.cutoff else dates[int(len(dates) * 0.75)]
        if frame.loc[frame["date"] >= cutoff, "date"].nunique() < 28:
            raise ValueError("Expected at least 28 observed dates in the test window.")
        scored = pd.concat(evaluate(frame, cutoff), ignore_index=True)
        records.append(scored.assign(regime="observed", censoring="unknown", seed=0))

    predictions = pd.concat(records, ignore_index=True)
    summary = summarize(predictions, synthetic)
    summary.to_csv(output / "summary.csv", index=False, float_format="%.8g")
    figures(summary, output, synthetic)
    metadata = dict(bootstrap_block_days=None if synthetic else 7,
                    dataset="synthetic" if synthetic else "observed_sales",
                    cutoff=cutoff.date().isoformat(), costs=COSTS,
                    paired_bootstrap_replicates=1000, seeds=args.seeds if synthetic else None)
    if synthetic:
        pd.DataFrame(diagnostics).to_csv(output / "censoring.csv", index=False)
        unit_summary = predictions.groupby(
            ["regime", "censoring", "seed", "cost", "target", "method"], as_index=False,
        ).agg(dish_days=("loss", "size"), mean_loss=("loss", "mean"))
        unit_summary.to_csv(output / "by_seed.csv", index=False, float_format="%.8g")
    else:
        predictions.to_csv(output / "predictions.csv", index=False)
        predictions.groupby(["dish", "cost", "method"], as_index=False).agg(
            dish_days=("loss", "size"), mean_loss=("loss", "mean"),
            mean_surplus=("surplus", "mean"), mean_shortage=("shortage", "mean"),
        ).to_csv(output / "by_dish.csv", index=False, float_format="%.8g")
        metadata.update(input_sha256=hashlib.sha256(args.sales.read_bytes()).hexdigest(),
                        first_date=frame["date"].min().date().isoformat(),
                        last_date=frame["date"].max().date().isoformat(),
                        dishes=int(frame["dish"].nunique()), rows=len(frame))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{len(predictions):,} scored rows, {len(summary)} aggregate rows in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, help="Daily CSV or XLSX with date, dish, sales")
    parser.add_argument("--cutoff", help="First test date (YYYY-MM-DD) for --sales")
    parser.add_argument("--seeds", default=20, type=int, help="Number of simulation replications")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.cutoff and not arguments.sales:
        parser.error("--cutoff requires --sales")
    run(arguments)
