import numpy as np
import pandas as pd
import pytest

from forecast.config import TIMEZONE
from forecast.data import load
from forecast.features import FEATURES, build, holiday_kind, issue_time


@pytest.fixture(scope="module")
def history():
    return load()


def test_没有用到未来的数据(history):
    """把早上 8 点以后的数据全部改成离谱的数，特征不能有任何变化。只要有一个特征偷看了未来，这里就会失败。"""
    for day in ("2019-06-05", "2020-03-30", "2019-10-28"):               # 后两天在夏令时切换的前后
        cheat = history.copy()
        cheat.loc[cheat.index >= issue_time(pd.Timestamp(day)), ["load", "temp", "sun"]] = 99999
        pd.testing.assert_frame_equal(build(history, day, day)[FEATURES], build(cheat, day, day)[FEATURES])


def test_早上8点以前的最后一个小时会被用到(history):
    """反过来检查：8 点以前的数据一变，特征就应该变。不然上面的测试没有意义。"""
    changed = history.copy()
    last = issue_time(pd.Timestamp("2019-06-05")) - pd.Timedelta(hours=1)
    assert last == pd.Timestamp("2019-06-04 07:00", tz=TIMEZONE)
    changed.loc[last, "load"] += 100
    assert (build(history, "2019-06-05", "2019-06-05")["ratio_morning"] != build(changed, "2019-06-05", "2019-06-05")["ratio_morning"]).all()


def test_夏令时_一天可能有23或25小时_同一小时对得上(history):
    assert [len(build(history, d, d)) for d in ("2019-03-31", "2019-10-27", "2019-06-05")] == [23, 25, 24]
    x = build(history, "2019-04-02", "2019-04-02")                        # 7 天前还是冬令时
    want = history["load"].loc[pd.Timestamp("2019-03-26 07:00", tz=TIMEZONE)]
    assert x.loc[pd.Timestamp("2019-04-02 07:00", tz=TIMEZONE), "load_7d"] == want


def test_一次算很多天_和一天一天算_结果一样(history):
    together = build(history, "2019-12-20", "2020-01-05")
    one_by_one = pd.concat([build(history, d, d) for d in pd.date_range("2019-12-20", "2020-01-05")])
    pd.testing.assert_frame_equal(together, one_by_one, check_freq=False)


def test_错误数据那天是空值_不会让程序崩溃(history):
    x = build(history, "2018-01-02", "2018-01-02")                        # 两天前就是 2017-12-31
    assert x["load_2d"].isna().all() and np.isfinite(x["mean_4w"]).all()


@pytest.mark.parametrize("day, kind", [("2019-01-02", 1), ("2019-12-24", 1), ("2019-04-19", 2), ("2019-08-01", 2), ("2019-06-05", 0)])
def test_假日(day, kind):
    assert holiday_kind(pd.Timestamp(day).date()) == kind
