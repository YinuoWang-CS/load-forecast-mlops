"""实验：哪种监控方法最好用？

    python -m forecast.experiments

用 2020 年 3 月 16 日瑞士封城当作真实的「突然变化」。好的方法应该：封城后很快发现，平时不乱报警。
公平起见，每种方法的报警线都用 2018 年来定（选最灵敏、但全年误报不超过 3 天的），再看 2019 年以后的表现。
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from forecast.backtest import walk_forward
from forecast.config import DATA, FIGURES, RESULTS, TIMEZONE
from forecast.data import load
from forecast.features import build, holiday_kind, swiss_holidays
from forecast.models import BoostedTrees
from forecast.monitor import Cusum, psi

LOCKDOWN = pd.Timestamp("2020-03-16")
CACHE = DATA / "raw" / "predictions_2018_2020.parquet"


def daily_errors(history: pd.DataFrame) -> pd.DataFrame:
    """2018 年 1 月到 2020 年 7 月，每天的误差。模型每月重新训练。"""
    if CACHE.exists():
        pred = pd.read_parquet(CACHE)
        pred.index = pred.index.tz_convert(TIMEZONE)
    else:
        x = build(history, "2015-02-01", "2020-07-31")
        pred = walk_forward(BoostedTrees, x, history["load"].reindex(x.index), "2018-01-01", "2020-08-01")
        CACHE.parent.mkdir(parents=True, exist_ok=True)                       # 刚下载的项目没有这个文件夹
        pred.to_parquet(CACHE)
    actual = history["load"].reindex(pred.index)
    error = (actual - pred["p50"]) / actual * 100
    day = pd.DatetimeIndex(pred.index.tz_localize(None).normalize())
    out = pd.DataFrame({"size": error.abs().groupby(day).mean(), "bias": error.groupby(day).mean()})
    one = pd.Timedelta(days=1)
    special = [holiday_kind(d.date()) > 0 or (d + one).date() in swiss_holidays() or (d - one).date() in swiss_holidays() for d in out.index]
    out[np.array(special)] = np.nan                                       # 假日和前后一天不参加监控
    return out


def signals(history: pd.DataFrame, errors: pd.DataFrame) -> dict[str, tuple[pd.Series, list]]:
    """每种方法每天早上得到一个数，数越大越可疑。返回（每天的数，可以选的报警线）。

    看误差的方法，今天早上最多知道昨天的误差，所以结果要往后移一天。
    """
    usual = errors.loc["2018"]
    cusum = {}
    for limit in (3, 4, 5, 6, 7, 8):
        c, alarms = Cusum(usual["bias"].mean(), usual["bias"].std(), slack=1.0, limit=limit), []
        for bias in errors["bias"]:
            alarms.append(False if np.isnan(bias) else c.update(bias))
        cusum[limit] = pd.Series(alarms, errors.index).shift(1, fill_value=False)

    psi_load, ks_load, psi_temp = {}, {}, {}
    for d in errors.index:                                                # 最近 14 天，和之前一整年比
        now = pd.Timestamp(d, tz=TIMEZONE)
        recent = history[(history.index >= now - pd.DateOffset(days=14)) & (history.index < now)]
        before = history[(history.index >= now - pd.DateOffset(days=379)) & (history.index < now - pd.DateOffset(days=14))]
        psi_load[d] = psi(before["load"].to_numpy(), recent["load"].to_numpy())
        ks_load[d] = ks_2samp(before["load"].dropna(), recent["load"].dropna()).statistic
        psi_temp[d] = psi(before["temp"].to_numpy(), recent["temp"].to_numpy())
    grid = [round(0.05 * i, 2) for i in range(2, 200)]
    return {
        "CUSUM（一直偏高或偏低）": (cusum, [3, 4, 5, 6, 7, 8]),
        "最近 7 天的平均误差": (errors["size"].rolling(7, min_periods=3).mean().shift(1) / usual["size"].mean(), [round(1.1 + 0.1 * i, 1) for i in range(30)]),
        "PSI：用电量的分布": (pd.Series(psi_load), grid), "KS：用电量的分布": (pd.Series(ks_load), grid), "PSI：温度的分布": (pd.Series(psi_temp), grid)}


def episodes(alarm: pd.Series) -> int:
    """连续几天的报警算 1 次。"""
    return int((alarm & ~alarm.shift(1, fill_value=False)).sum())


def draw(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    from forecast.plot_style import BLUE, INK, PALE, save, setup, title
    setup()
    names = [r["方法"] for r in rows][::-1]
    colors = [BLUE if n.startswith("CUSUM") else PALE for n in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, nothing in ((left, "误报天数", ""), (right, "封城后几天发现", "没有发现")):
        values = [r[key] for r in rows][::-1]
        ax.barh(names, [v or 0 for v in values], color=colors, height=0.6)
        for i, v in enumerate(values):
            ax.annotate(nothing if v is None else f"{v} 天", (v or 0, i), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
        ax.set(xticks=[], xlim=(0, max(v or 0 for v in values) * 1.2))
        ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False)
    title(left, "看误差的方法最快发现封城，也很少误报", "平时误报了几天（2019-01-01 到 2020-03-15，共 440 天）")
    right.set_title("封城后第几天发现", loc="left", fontsize=10, color="#666666")
    FIGURES.mkdir(exist_ok=True)
    save(fig, FIGURES / "fig4_detectors.png")


def main() -> None:
    history = load()
    errors = daily_errors(history)
    rows, found = [], signals(history, errors)
    # 很多教程建议 PSI 超过 0.25 就报警。也看看照着做会怎样
    found["PSI：用电量，固定用 0.25"] = (found["PSI：用电量的分布"][0], [0.25])
    for name, (values, limits) in found.items():
        alarm_at = (lambda limit: values[limit]) if isinstance(values, dict) else (lambda limit: values > limit)
        limit = next((v for v in limits if alarm_at(v).loc["2018"].sum() <= 3), limits[-1])
        alarm = alarm_at(limit)
        quiet, after = alarm.loc["2019-01-01":"2020-03-15"], alarm.loc[LOCKDOWN:"2020-06-30"]
        rows.append({"方法": name, "报警线": limit, "误报次数": episodes(quiet), "误报天数": int(quiet.sum()),
                     "封城后几天发现": int((after[after].index[0] - LOCKDOWN).days) if after.any() else None})
        print(rows[-1], flush=True)
    usual = errors.loc["2018"]
    result = {"平时每天的偏差": {"平均": round(float(usual["bias"].mean()), 2), "标准差": round(float(usual["bias"].std()), 2)}, "平时的 MAPE": round(float(usual["size"].mean()), 2), "方法": rows}
    (RESULTS / "detectors.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["平时每天的偏差"], result["平时的 MAPE"])
    draw(rows)


if __name__ == "__main__":
    main()
