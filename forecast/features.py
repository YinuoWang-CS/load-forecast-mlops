"""特征：预测明天每个小时的用电量时，能用哪些信息。

最重要的规则：只用「今天早上 8 点」已经知道的数据。
例如明天下午 3 点，可以用昨天下午 3 点的用电量，但不能用今天下午 3 点的，因为那时还没发生。
这条规则由 tests/test_features.py 检查：把 8 点以后的数据全部改掉，特征不能有任何变化。
"""
from datetime import date
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from forecast.config import ISSUE_HOUR, TIMEZONE

LAGS = {"load_2d": 48, "load_7d": 168, "load_14d": 336, "load_21d": 504, "load_28d": 672}       # 几小时以前的用电量
CATEGORY = ["hour", "weekday", "holiday_kind"]
FEATURES = [*CATEGORY, "month", "day_of_year", "before_holiday", "after_holiday", *LAGS, "mean_4w", "same_day_2d", "same_day_7d",
            "level_24h", "ratio_24h", "ratio_morning", "temp_24h", "temp_2d", "temp_7d"]
PERFECT_WEATHER = ["temp_target", "sun_target"]                                                 # 只用来做实验，见 backtest.py


@lru_cache
def swiss_holidays() -> dict[date, str]:
    days = holidays.country_holidays("CH", subdiv="ZH", years=range(2014, 2024))
    # 1 月 2 日（Berchtoldstag）不是法定假日，但它是工作日的时候，用电量比后面三周的同一天低 17% 到 21%，和法定假日差不多，所以加进来
    return {**days, **{date(y, 1, 2): "Berchtoldstag" for y in range(2014, 2024)}}


def holiday_kind(day: date) -> int:
    """0 = 普通日子，1 = 圣诞和新年期间，2 = 其他假日。"""
    if (day.month, day.day) >= (12, 24) or (day.month, day.day) <= (1, 2):
        return 1
    return 2 if day in swiss_holidays() else 0


def issue_time(target_day: pd.Timestamp) -> pd.Timestamp:
    """预测 target_day 这一天时，是在什么时候做的预测：前一天早上 8 点。"""
    return pd.Timestamp(target_day).tz_localize(None).normalize().tz_localize(TIMEZONE) - pd.DateOffset(days=1) + pd.DateOffset(hours=ISSUE_HOUR)


def earlier(index: pd.DatetimeIndex, hours: int) -> pd.DatetimeIndex:
    """往前推几个小时，按当地的钟表时间算。

    直接减 24 小时，经过夏令时那天会差 1 小时：昨天早上 7 点会变成 6 点或 8 点。
    每年 3 月有一个凌晨 2 点不存在（钟直接跳到 3 点），这时用 3 点代替。
    """
    return (index.tz_localize(None) - pd.Timedelta(hours=hours)).tz_localize(TIMEZONE, ambiguous=True, nonexistent="shift_forward")


def build(history: pd.DataFrame, first: str | pd.Timestamp, last: str | pd.Timestamp) -> pd.DataFrame:
    """给 first 到 last 每一天的每个小时准备特征。history 是每小时数据，需要包含之前至少 5 周。"""
    start = pd.Timestamp(first).tz_localize(None).normalize().tz_localize(TIMEZONE)
    end = pd.Timestamp(last).tz_localize(None).normalize().tz_localize(TIMEZONE) + pd.DateOffset(days=1)
    index = pd.date_range(start, end, freq="1h", inclusive="left")
    load, temp = history["load"], history["temp"]
    x = pd.DataFrame(index=index)

    # ---- 日历：永远提前知道 ----
    days = pd.Series(index.date, index=index)
    x["hour"], x["weekday"], x["month"], x["day_of_year"] = index.hour, index.day_of_week, index.month, index.day_of_year
    x["holiday_kind"] = days.map(holiday_kind)
    off = lambda shift: days.map(lambda d: (d + pd.Timedelta(days=shift)) in swiss_holidays()).astype(int)
    x["before_holiday"], x["after_holiday"] = off(1), off(-1)

    # ---- 以前同一小时的用电量 ----
    def lag(series: pd.Series, hours: int) -> np.ndarray:
        return series.reindex(earlier(index, hours)).to_numpy()
    for name, hours in LAGS.items():
        x[name] = lag(load, hours)
    x["mean_4w"] = np.nanmean(x[["load_7d", "load_14d", "load_21d", "load_28d"]].to_numpy(), axis=1)
    # 两天前、七天前是不是和目标日同一类（都是工作日，或都是假日）。如果不是，那天的用电量参考价值不大
    kind = lambda d: 0 if d.weekday() < 5 and d not in swiss_holidays() else (1 if d.weekday() == 5 and d not in swiss_holidays() else 2)
    target_kind = days.map(kind)
    for name, back in (("same_day_2d", 2), ("same_day_7d", 7)):
        x[name] = (days.map(lambda d, b=back: kind(d - pd.Timedelta(days=b))) == target_kind).astype(int)

    # ---- 最近的整体水平：每天早上 8 点算一次 ----
    issue = pd.DatetimeIndex([issue_time(d) for d in pd.date_range(first, last, freq="D")])
    known = pd.DataFrame(index=[t.date() for t in issue + pd.DateOffset(days=1)])
    mean = lambda s, begin, stop: s[(s.index >= begin) & (s.index < stop)].mean()
    day, week = pd.DateOffset(days=1), pd.DateOffset(days=7)
    known["level_24h"] = [mean(load, t - day, t) for t in issue]
    known["ratio_24h"] = known["level_24h"].to_numpy() / [mean(load, t - day - week, t - week) for t in issue]        # 比上周高还是低
    midnight = issue.normalize()
    known["ratio_morning"] = [mean(load, m, t) / mean(load, m - week, t - week) for m, t in zip(midnight, issue)]
    known["temp_24h"] = [mean(temp, t - day, t) for t in issue]
    for c in known:
        x[c] = days.map(known[c]).to_numpy()
    x["temp_2d"], x["temp_7d"] = lag(temp, 48), lag(temp, 168)

    # ---- 目标时间的真实天气：真实情况下只有天气预报，不可能提前知道。默认不使用 ----
    x["temp_target"], x["sun_target"] = temp.reindex(index).to_numpy(), history["sun"].reindex(index).to_numpy()
    return x
