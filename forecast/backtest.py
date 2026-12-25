"""滚动回测：模拟「站在过去，预测未来」。

    python -m forecast.backtest

2018 年用来选参数，2019 年只用来考试。每个月 1 号，用之前的全部数据重新训练，然后预测这个月的每一天。
不能随机抽一部分当测试集：那样训练数据里会有「明天」，考试前就看到了答案。
"""
import json
import time

import pandas as pd

from forecast.config import FIGURES, RESULTS, TIMEZONE
from forecast.data import load
from forecast.features import FEATURES, PERFECT_WEATHER, build, holiday_kind
from forecast.models import BoostedTrees, LinearModel, SeasonalNaive, score


def walk_forward(make, x: pd.DataFrame, y: pd.Series, start: str, end: str) -> pd.DataFrame:
    cuts = pd.date_range(start, end, freq="MS", tz=TIMEZONE)
    parts = []
    for begin, stop in zip(cuts[:-1], cuts[1:]):
        # 预测这个月第一天，是在前一天早上 8 点做的，所以训练数据到前一天 0 点为止
        past = (x.index < begin - pd.DateOffset(days=1)) & y.notna()
        month = (x.index >= begin) & (x.index < stop)
        parts.append(make().fit(x[past], y[past]).predict(x[month]))
    return pd.concat(parts)


class NotWidened(BoostedTrees):
    """实验：不放宽预测范围，看看真实值会有多少落在外面。"""
    name = "LightGBM（不放宽范围）"

    def fit(self, x, y):
        super().fit(x, y)
        self.widen = 0.0
        return self


def main() -> None:
    history = load()
    x = build(history, "2015-02-01", "2019-12-31")
    y = history["load"].reindex(x.index)
    table, predictions = {}, {}
    for name, make in {
        SeasonalNaive.name: SeasonalNaive, LinearModel.name: LinearModel, BoostedTrees.name: BoostedTrees, NotWidened.name: NotWidened,
        "LightGBM + 完全准确的天气预报": lambda: BoostedTrees(features=FEATURES + PERFECT_WEATHER),
    }.items():
        start = time.time()
        predictions[name] = walk_forward(make, x, y, "2019-01-01", "2020-01-01")
        table[name] = score(y.reindex(predictions[name].index), predictions[name]) | {"秒": round(time.time() - start)}
        print(name, table[name], flush=True)

    best = predictions[BoostedTrees.name]
    actual = y.reindex(best.index)
    error = ((actual - best["p50"]).abs() / actual * 100)
    kind = pd.Series([{0: "周末" if t.weekday() >= 5 else "工作日", 1: "圣诞新年", 2: "其他假日"}[holiday_kind(t.date())] for t in best.index], index=best.index)
    by_kind = error.groupby(kind).mean().round(2).to_dict()
    by_day = error.groupby(best.index.date).mean().sort_values(ascending=False)
    worst = [{"日期": str(d), "MAPE": round(v, 1), "星期": "一二三四五六日"[d.weekday()]} for d, v in by_day.head(8).items()]
    importance = BoostedTrees().fit(x[y.notna()], y[y.notna()]).importance().head(10).round(3).to_dict()
    result = {"测试": "2019 年全年，每月重新训练", "模型": table, "不同日子的 MAPE": by_kind, "错得最多的日子": worst, "最重要的特征": importance}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "backtest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(by_kind, worst, importance, sep="\n")
    draw({k: v for k, v in table.items() if k != NotWidened.name}, best, actual)


def draw(table: dict, best: pd.DataFrame, actual: pd.Series) -> None:
    import matplotlib.pyplot as plt

    from forecast.plot_style import BLUE, INK, MUTED, PALE, save, setup, title
    setup()
    FIGURES.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 2.9))
    names = list(table)[::-1]
    ax.barh(names, [table[n]["MAPE"] for n in names], color=[PALE if "天气" in n or n != BoostedTrees.name else BLUE for n in names], height=0.6)
    for i, n in enumerate(names):
        ax.text(table[n]["MAPE"] + 0.05, i, f"{table[n]['MAPE']:.2f}%", va="center")
    ax.set(xlabel="平均误差 MAPE（%），越短越好", xlim=(0, max(t["MAPE"] for t in table.values()) * 1.12))
    ax.grid(False)
    title(ax, "LightGBM 的误差大约是基准的一半", "2019 年，每天早上 8 点预测第二天 24 小时。最下面一行只是实验：真实情况下不可能提前知道准确的天气")
    save(fig, FIGURES / "fig1_models.png")

    week = slice("2019-06-07", "2019-06-13")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    b, a = best.loc[week], actual.loc[week]
    t = b.index.tz_localize(None)
    ax.fill_between(t, b["p10"], b["p90"], color=BLUE, alpha=0.18, lw=0, label="80% 的把握在这个范围里")
    ax.plot(t, b["p50"], color=BLUE, label="预测")
    ax.plot(t, a, color=INK, lw=1.2, label="实际")
    ax.annotate("圣灵降临节（假日）", (pd.Timestamp("2019-06-10 12:00"), a["2019-06-10"].max()), xytext=(0, 26), textcoords="offset points", ha="center", color=MUTED,
                arrowprops={"arrowstyle": "-", "color": MUTED})
    ax.set(ylabel="用电量（MW）", ylim=(180, None))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m-%d"))
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    title(ax, "假日那天是星期一，模型也能预测出用电会变少")
    save(fig, FIGURES / "fig2_week.png")


if __name__ == "__main__":
    main()
