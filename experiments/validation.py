"""Chronological YAZ and Sandwich II validation and paired censoring experiment."""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import ndtr, ndtri
from sklearn.linear_model import QuantileRegressor

from experiments.run import empirical_quantile, matplotlib, plt

COSTS = [(1, 4), (1, 1), (4, 1)]  # underage, overage
SEEDS = [11, 22, 33, 44, 55]
LEVELS = [60, 80, 100]
GROUPS = ["calendar", "history", "weather"]
WEATHER = ["temp_c", "precip_mm", "sunshine_min", "wind"]
BASES = ("mean", "quantile", "weekday_quantile")


def load(path):
    panel = pd.read_csv(path, dtype={"store_id": str, "product_id": str})
    panel["date"] = pd.to_datetime(panel["date"], format="%Y-%m-%d")
    keys = ["store_id", "product_id", "date"]
    if panel[keys].isna().any().any() or panel.duplicated(keys).any():
        raise ValueError(f"{path}: missing or duplicate store/product/date keys")
    sales = panel["sales_qty"].dropna().to_numpy()
    if not (np.isfinite(sales) & (sales >= 0)).all():
        raise ValueError(f"{path}: sales must be finite and nonnegative")
    return panel.sort_values(keys)


def open_rows(panel):
    if "is_closed" in panel:
        return panel.loc[~panel["is_closed"].eq(1)].dropna(subset=["sales_qty"])
    return panel.dropna(subset=["sales_qty"])


def design(product):
    daily = product.set_index("date").asfreq("D")
    ix = daily.index
    x = pd.DataFrame(index=ix)
    for day in range(1, 7):
        x[f"weekday{day}"] = (ix.dayofweek == day).astype(float)
    for month in range(2, 13):
        x[f"month{month}"] = (ix.month == month).astype(float)
    calendar = x.columns.tolist()
    if "is_holiday" in daily and daily["is_holiday"].notna().any():
        x["holiday"] = daily["is_holiday"]
        calendar.append("holiday")
    hist = daily["sales_qty"].shift(1)
    x["lag1"] = hist
    x["lag7"] = daily["sales_qty"].shift(7)
    for days in (7, 28):
        x[f"mean{days}"] = hist.rolling(days, min_periods=1).mean()
    weather = []
    for column in WEATHER:
        if column in daily and daily[column].notna().any():
            name = f"prev_{column}"
            x[name] = pd.to_numeric(daily[column], errors="raise").shift(1)
            weather.append(name)
    return x, dict(calendar=calendar, history=["lag1", "lag7", "mean7", "mean28"],
                   weather=weather)


def fit_predict(x, groups, combo, train, test, y, tau):
    columns = [column for group in combo for column in groups[group]]
    if columns:
        fitted = x.loc[train, columns]
        # An entirely unobserved training feature is excluded even if present in test.
        median = fitted.median().dropna()
        varying = fitted[median.index].fillna(median).nunique().gt(1)
        median = median[varying]
        if len(median):
            model = QuantileRegressor(quantile=tau, alpha=0, solver="highs")
            model.fit(fitted[median.index].fillna(median), y)
            return model.predict(x.loc[test, median.index].fillna(median))
    return np.repeat(empirical_quantile(y, tau), len(test))


def quantities(raw):
    return np.maximum(0, np.floor(np.asarray(raw) + 0.5))


def scores(raw, actual, under, over):
    q = quantities(raw)
    surplus = np.maximum(q - actual, 0)
    shortage = np.maximum(actual - q, 0)
    return pd.DataFrame(dict(surplus=surplus, shortage=shortage,
                             loss=over * surplus + under * shortage))


def combinations(names):
    return [combo for size in range(len(names) + 1)
            for combo in itertools.combinations(names, size)]


def name(combo):
    return "+".join(combo) if combo else "intercept"


def baseline(train, dates, tau):
    historical = empirical_quantile(train["sales_qty"], tau)
    weekday = train.groupby(train.index.dayofweek)["sales_qty"].agg(empirical_quantile, tau=tau)
    return (np.repeat(train["sales_qty"].mean(), len(dates)),
            np.repeat(historical, len(dates)),
            weekday.reindex(dates.dayofweek).fillna(historical).to_numpy())


def cut_windows(panel, dataset):
    dates = pd.DatetimeIndex(panel["date"].unique()).sort_values()
    ranks = [len(dates) * n // 100 for n in (65, 75, 85, 95)]
    for i, (start, end) in enumerate(zip(ranks, ranks[1:]), 1):
        yield (f"w{i}", dates[start], dates[end])
    if dataset == "yaz":
        first_test = panel.loc[panel["split"].eq("test"), "date"].min()
        if pd.isna(first_test) or not panel["split"].eq(
                np.where(panel["date"].lt(first_test), "train", "test")).all():
            raise ValueError("YAZ supplied split is missing or not chronological")
        yield ("supplied_80_20", first_test, dates[-1] + pd.Timedelta(days=1))


def summarize(rows, keys):
    return rows.groupby(keys, as_index=False, dropna=False).agg(
        n=("loss", "size"), mean_loss=("loss", "mean"), total_loss=("loss", "sum"),
        mean_surplus=("surplus", "mean"), total_surplus=("surplus", "sum"),
        mean_shortage=("shortage", "mean"), total_shortage=("shortage", "sum"),
    )


def backtest(panel, dataset):
    records, bounds, choices = [], [], []
    for store, store_panel in panel.groupby("store_id"):
        usable = open_rows(store_panel)
        products = {}
        for dish, values in store_panel.groupby("product_id"):
            observed = usable.loc[usable["product_id"].eq(dish)].set_index("date")
            features_panel = values.copy()
            if "is_closed" in values:
                features_panel.loc[values["is_closed"].eq(1), "sales_qty"] = np.nan
            x, groups = design(features_panel)
            products[dish] = observed, x, groups

        for window, start, end in cut_windows(store_panel, dataset):
            train_dates = pd.DatetimeIndex(usable.loc[usable["date"].lt(start), "date"].unique())
            train_dates = train_dates.sort_values()
            if len(train_dates) < 10:
                raise ValueError(f"{store}: insufficient training dates in {window}")
            inner = train_dates[len(train_dates) * 80 // 100]
            bounds.append(dict(dataset=dataset, store_id=store, window=window,
                               train_start=train_dates.min(), inner_validation_start=inner,
                               test_start=start, test_end_exclusive=end,
                               train_dates=len(train_dates)))
            names = GROUPS if dataset == "yaz" else GROUPS[:2]
            combos = combinations(names) if dataset == "yaz" else [tuple(names)]
            for under, over in COSTS:
                tau = under / (under + over)
                inner_loss = {combo: 0.0 for combo in combos}
                n_inner = 0
                for dish, (observed, x, groups) in products.items():
                    a = observed.loc[observed.index < inner]
                    b = observed.loc[(observed.index >= inner) & (observed.index < start)]
                    if a.empty or b.empty:
                        continue
                    n_inner += len(b)
                    for combo in combos:
                        q = fit_predict(x, groups, combo, a.index, b.index, a["sales_qty"], tau)
                        inner_loss[combo] += scores(q, b["sales_qty"].to_numpy(), under, over)["loss"].sum()
                if not n_inner:
                    raise ValueError(f"{store}: no paired inner rows in {window}")
                threshold = min(inner_loss.values()) * 1.02
                compact = min((combo for combo in combos if inner_loss[combo] <= threshold),
                              key=lambda combo: (len(combo), inner_loss[combo], combo))
                for combo, loss in inner_loss.items():
                    choices.append(dict(dataset=dataset, store_id=store, window=window,
                                        under=under, over=over, groups=name(combo),
                                        n=n_inner, mean_loss=loss/n_inner,
                                        selected=combo == compact))
                for dish, (observed, x, groups) in products.items():
                    train = observed.loc[observed.index < start]
                    test = observed.loc[(observed.index >= start) & (observed.index < end)]
                    if test.empty:
                        continue
                    if train.empty:
                        continue
                    forecasts = dict(zip(BASES, baseline(train, test.index, tau)))
                    for combo in combos:
                        forecasts[name(combo)] = fit_predict(
                            x, groups, combo, train.index, test.index, train["sales_qty"], tau)
                    forecasts["compact"] = forecasts[name(compact)]
                    for method, raw in forecasts.items():
                        metrics = scores(raw, test["sales_qty"].to_numpy(), under, over)
                        records.append(metrics.assign(dataset=dataset, store_id=store,
                                                      product_id=dish, date=test.index,
                                                      window=window, under=under, over=over,
                                                      method=method))
    return pd.concat(records, ignore_index=True), pd.DataFrame(bounds), pd.DataFrame(choices)


def rank_dependence(training):
    weekday = training.index.dayofweek
    ranks = training["sales_qty"].groupby(weekday).rank(method="average")
    sizes = training["sales_qty"].groupby(weekday).transform("size")
    z = pd.Series(ndtri((ranks - 0.5) / sizes), index=training.index)
    adjacent = pd.concat([z, z.shift(1, freq="D")], axis=1).dropna()
    rho = adjacent.iloc[:, 0].corr(adjacent.iloc[:, 1]) if len(adjacent) > 2 else 0
    return float(np.clip(rho, -0.95, 0.95)) if np.isfinite(rho) else 0.0


def simulated_demand(template, training, seed, rho):
    rng = np.random.default_rng(seed)
    date = pd.DatetimeIndex(template["date"])
    daily = pd.date_range(date.min(), date.max())
    innovations = rng.normal(size=len(daily))
    latent = innovations.copy()
    for i in range(1, len(latent)):
        latent[i] = rho * latent[i - 1] + np.sqrt(1 - rho**2) * innovations[i]
    uniforms = pd.Series(ndtr(latent), index=daily).loc[date].to_numpy()
    weekday = training.index.dayofweek
    all_sales = np.sort(training["sales_qty"].to_numpy())
    demand = np.empty(len(date))
    for day in range(7):
        mask = date.dayofweek == day
        values = np.sort(training.loc[weekday == day, "sales_qty"].to_numpy())
        if not len(values):
            values = all_sales
        demand[mask] = values[np.minimum((uniforms[mask] * len(values)).astype(int), len(values)-1)]
    return demand


def simulate_yaz(panel, cutoff):
    states, records, calibration = [], [], []
    for dish_index, (dish, template) in enumerate(open_rows(panel).groupby("product_id")):
        training = template.loc[template["date"].lt(cutoff)].set_index("date")
        fitted_rho = rank_dependence(training)
        for level in LEVELS:
            cap = empirical_quantile(training["sales_qty"], level/100)
            calibration.append(dict(product_id=dish, level=level, Q=cap, rho=fitted_rho,
                                    n_training=len(training)))
        for regime, rho in (("iid", 0), ("dependent", fitted_rho)):
            for seed in SEEDS:
                demand = simulated_demand(template, training, [seed, dish_index], rho)
                for level in LEVELS:
                    cap = empirical_quantile(training["sales_qty"], level/100)
                    sales = np.minimum(demand, cap)
                    history = template.assign(sales_qty=sales)
                    x, groups = design(history)
                    dates = pd.DatetimeIndex(history["date"])
                    test_mask = dates >= cutoff
                    train, test = dates[~test_mask], dates[test_mask]
                    states.append(pd.DataFrame(dict(regime=regime, seed=seed, level=level,
                                                    product_id=dish, date=dates, D=demand, Q=cap,
                                                    S=sales, unused_stock=np.maximum(cap-demand, 0),
                                                    unmet_demand=np.maximum(demand-cap, 0),
                                                    censored=demand > cap, test=test_mask)))
                    for under, over in COSTS:
                        tau = under / (under + over)
                        for training_label, target in (("S", sales), ("D", demand)):
                            for combo in (("calendar",), ("calendar", "history")):
                                raw = fit_predict(x, groups, combo, train, test, target[~test_mask], tau)
                                result = scores(raw, demand[test_mask], under, over)
                                records.append(result.assign(
                                    regime=regime, seed=seed, level=level, product_id=dish,
                                    date=test, under=under, over=over, train_target=training_label,
                                    method=name(combo), q=quantities(raw), censored=(demand > cap)[test_mask]))
    return pd.concat(states, ignore_index=True), pd.concat(records, ignore_index=True), pd.DataFrame(calibration)


def replay(synthetic_path, example_path):
    synthetic = load(synthetic_path)
    supplied = pd.read_csv(example_path)
    frames = []
    for dish, panel in synthetic.groupby("product_id"):
        sales = panel.loc[panel["split"].eq("train"), "sales_qty"]
        test = panel.loc[panel["split"].eq("test")]
        demand = test["demand_true"].fillna(0).to_numpy()
        for strategy, q in [("mean", sales.mean()), ("sales_quantile", sales.quantile(0.64))]:
            q = float(quantities(q))
            excess = np.maximum(q - demand, 0)
            shortage = np.maximum(demand - q, 0)
            frames.append(pd.DataFrame(dict(product_id=dish, date=test["date"].dt.strftime("%Y-%m-%d"),
                                            strategy=strategy, q=q, demand_eval=demand,
                                            sales_qty=np.minimum(q, demand), unsold_qty=excess, lost_qty=shortage,
                                            cost_overage=.36*excess, cost_underage=.64*shortage,
                                            total_cost=.36*excess+.64*shortage)))
    keys = ["product_id", "date", "strategy"]
    predicted = pd.concat(frames, ignore_index=True)
    paired = supplied.merge(predicted, on=keys, suffixes=("_file", "_replay"),
                            validate="one_to_one", how="outer", indicator=True)
    if not paired["_merge"].eq("both").all():
        raise ValueError("Replay and attached result keys differ")
    columns = ["q", "demand_eval", "sales_qty", "unsold_qty", "lost_qty",
               "cost_overage", "cost_underage", "total_cost"]
    rows = []
    for strategy, group in paired.groupby("strategy"):
        for column in columns:
            diff = (group[f"{column}_replay"] - group[f"{column}_file"]).abs()
            rows.append(dict(strategy=strategy, metric=column, n=len(group),
                             different_rows=int(diff.gt(1e-8).sum()), max_abs_delta=diff.max(),
                             supplied_total=group[f"{column}_file"].sum(),
                             replay_total=group[f"{column}_replay"].sum()))
    return pd.DataFrame(rows)


def figures(real, simulation, output):
    f, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    data = real.query("dataset == 'yaz' and window != 'supplied_80_20' and under == 1 and over == 1")
    for method, style, label in [
        ("quantile", "o-", "Общий квантиль"), ("weekday_quantile", "s--", "По дням недели"),
        ("calendar+history+weather", "^:", "Полная регрессия"), ("compact", "x-.", "Компактная регрессия"),
    ]:
        subset = data[data["method"].eq(method)].sort_values("window")
        ax.plot(subset["window"], subset["mean_loss"], style, color="black", label=label)
    ax.set(ylabel="Потери на блюдо-день", xlabel="Тестовое окно")
    ax.legend()
    f.savefig(output / "yaz_windows.svg")
    plt.close(f)

    f, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, regime, title in zip(axes, ["iid", "dependent"], ["Независимый спрос", "Временная зависимость"]):
        s = simulation.query("regime == @regime and under == 1 and over == 1 and method == 'calendar+history'")
        for target, style in [("D", "s--"), ("S", "o-")]:
            d = s[s["train_target"].eq(target)].sort_values("level")
            ax.errorbar(d["level"], d["mean_loss"], yerr=d["sd_loss"], fmt=style,
                        capsize=3, color="black", label=f"Обучение по {target}")
        ax.set(title=title, xlabel="Процентиль запаса")
        ax.set_xticks(LEVELS)
    axes[0].set_ylabel("Потери по полному спросу")
    axes[0].legend()
    f.savefig(output / "censoring.svg")
    plt.close(f)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    yaz = load(args.yaz)
    test_start = next(start for window, start, _ in cut_windows(yaz, "yaz")
                      if window == "supplied_80_20")
    inputs = {"yaz": args.yaz}
    panels = {"yaz": yaz}
    if args.sandwich:
        sandwich = load(args.sandwich)
        if sandwich["store_id"].nunique() != 6:
            raise ValueError("Sandwich II input must contain the six prepared stores")
        inputs["sandwich"] = args.sandwich
        panels["sandwich2"] = sandwich
    all_results = [backtest(panel, dataset) for dataset, panel in panels.items()]
    real, boundaries, selection = (pd.concat(items, ignore_index=True) for items in zip(*all_results))
    key = ["dataset", "store_id", "window", "under", "over"]
    summary = summarize(real, key + ["method"])
    summary.to_csv(out / "observed_summary.csv", index=False)
    summarize(real, key + ["product_id", "method"]).to_csv(out / "observed_by_product.csv", index=False)
    boundaries.to_csv(out / "windows.csv", index=False)
    selection.to_csv(out / "inner_selection.csv", index=False)
    pivot = summary.pivot(index=key, columns="method", values="mean_loss").reset_index()
    full = pivot["calendar+history+weather"].fillna(pivot["calendar+history"])
    for reference in ["quantile", "weekday_quantile"]:
        pivot[f"full_minus_{reference}"] = full - pivot[reference]
        pivot[f"compact_minus_{reference}"] = pivot["compact"] - pivot[reference]
    pivot.to_csv(out / "observed_comparisons.csv", index=False)
    yaz_pivot = pivot.loc[pivot["dataset"].eq("yaz")]
    ablations = []
    for dropped in GROUPS:
        ablated = name(tuple(group for group in GROUPS if group != dropped))
        ablations.append(yaz_pivot[key].assign(
            dropped_group=dropped, full_loss=yaz_pivot["calendar+history+weather"],
            ablated_loss=yaz_pivot[ablated],
            increase=yaz_pivot[ablated] - yaz_pivot["calendar+history+weather"],
        ))
    pd.concat(ablations, ignore_index=True).to_csv(out / "yaz_ablations.csv", index=False)
    point_keys = key + ["product_id", "date"]
    paired = real.groupby(key + ["method"]).size().unstack()
    if not paired.nunique(axis=1).eq(1).all() or real.duplicated(point_keys + ["method"]).any():
        raise AssertionError("Observed comparisons lack common rows")
    population = real[point_keys].drop_duplicates().groupby(key).size()
    if not paired.max(axis=1).eq(population).all():
        raise AssertionError("Observed predictions do not cover the same date/product population")
    if args.sandwich:
        external = pivot.loc[pivot["dataset"].eq("sandwich2")]
        counts = []
        for method in ["full"]:
            for reference in ["quantile", "weekday_quantile"]:
                win = external[f"{method}_minus_{reference}"].lt(-1e-9)
                pairs = external.assign(win=win)
                counts.append(dict(method=method, reference=reference, wins=int(win.sum()), cases=len(win),
                                   stores_with_win=int(pairs.groupby("store_id").win.any().sum()),
                                   windows_with_win=int(pairs.groupby("window").win.any().sum()),
                                   scenarios_with_win=int(pairs.groupby(["under","over"]).win.any().sum())))
        pd.DataFrame(counts).to_csv(out / "sandwich_wins.csv", index=False)
    states, outcomes, calibration = simulate_yaz(yaz, test_start)
    states.to_csv(out / "simulation_states.csv.gz", index=False,
                  compression=dict(method="gzip", mtime=0))
    calibration.to_csv(out / "simulation_calibration.csv", index=False)
    sim_key = ["regime", "level", "under", "over", "method", "train_target"]
    by_seed = summarize(outcomes, sim_key + ["seed"])
    by_seed.to_csv(out / "simulation_by_seed.csv", index=False)
    summarize(outcomes, sim_key + ["seed", "product_id"]).to_csv(
        out / "simulation_by_product_seed.csv.gz", index=False,
        compression=dict(method="gzip", mtime=0))
    sim = by_seed.groupby(sim_key, as_index=False).agg(mean_loss=("mean_loss","mean"),
        sd_loss=("mean_loss","std"), min_loss=("mean_loss","min"), max_loss=("mean_loss","max"),
        mean_surplus=("mean_surplus","mean"), mean_shortage=("mean_shortage","mean"),
        n_runs=("seed","size"))
    rates = states.loc[states["test"]].groupby(["regime","level","seed"], as_index=False).agg(
        fraction_D_gt_Q=("censored","mean"), mean_unmet_demand=("unmet_demand","mean"))
    rates.to_csv(out / "simulation_censoring_by_seed.csv", index=False)
    sim = sim.merge(rates.groupby(["regime","level"], as_index=False).agg(
        fraction_D_gt_Q=("fraction_D_gt_Q","mean")), on=["regime","level"])
    sim.to_csv(out / "simulation_summary.csv", index=False)
    paired_sim = by_seed.pivot(index=["regime", "level", "under", "over", "seed"],
                               columns=["train_target", "method"], values="mean_loss")
    effects = {}
    for method in ("calendar", "calendar+history"):
        effects[f"S_minus_D_{method}"] = paired_sim["S", method] - paired_sim["D", method]
    for target in ("S", "D"):
        effects[f"calendar_minus_history_{target}"] = (
            paired_sim[target, "calendar"] - paired_sim[target, "calendar+history"]
        )
    pd.DataFrame(effects).reset_index().to_csv(out / "simulation_paired_effects.csv", index=False)
    figures(summary, sim, out)
    if args.synthetic and args.example:
        replay(args.synthetic, args.example).to_csv(out / "attached_replay.csv", index=False)
        inputs.update(synthetic=args.synthetic, example=args.example)
    metadata = dict(
        inputs={key: dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                for key, path in inputs.items()},
        simulation_cutoff=str(test_start.date()), seeds=SEEDS, cap_percentiles=LEVELS,
        costs_under_over=COSTS, python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, sklearn=sklearn.__version__,
        scipy=scipy.__version__, matplotlib=matplotlib.__version__,
    )
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Observed evaluation rows: {len(real):,}; simulation state rows: {len(states):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaz", type=Path, required=True)
    parser.add_argument("--sandwich", type=Path)
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--example", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/validation"))
    args = parser.parse_args()
    if bool(args.synthetic) != bool(args.example):
        parser.error("--synthetic and --example must be passed together")
    run(args)
