"""流程测试。用一个很快的假模型代替 LightGBM，只检查流程对不对。"""
from datetime import date, timedelta

import pandas as pd
import pytest

from forecast.config import TIMEZONE
from forecast.data import load
from forecast.pipeline import Pipeline
from forecast.store import Store
from tests.helpers import QuickModel


@pytest.fixture(scope="module")
def history():
    return load()


@pytest.fixture
def make(tmp_path, history):
    def build(data=None, **options):
        store = Store(tmp_path / f"{len(list(tmp_path.iterdir()))}.db")
        return Pipeline(store, history if data is None else data, use_registry=False, make=options.pop("model", QuickModel), **options), store
    return build


def run(pipeline, first, days):
    return [pipeline.run_day(date.fromisoformat(first) + timedelta(days=i)) for i in range(days)]


def test_第一天训练并预测明天_第三天开始打分(make):
    p, store = make()
    results = run(p, "2019-06-03", 3)
    assert len(store.forecasts("2019-06-04", "2019-06-04")) == 24
    assert "mape" not in results[0] and "mape" not in results[1]             # 6 月 5 日才知道 6 月 4 日的真实用电量
    assert results[2]["mape"] > 0


def test_同一天运行两次_结果一样_不会重复训练(make):
    p, store = make(approve=lambda day: True)
    run(p, "2019-06-29", 3)                                                  # 包括 7 月 1 日：每月定期重训
    before = (store.forecasts("2019-06-30", "2019-07-02"), store.daily(), store.events())
    p.run_day(date(2019, 7, 1))
    after = (store.forecasts("2019-06-30", "2019-07-02"), store.daily(), store.events())
    pd.testing.assert_frame_equal(before[0], after[0])
    pd.testing.assert_frame_equal(before[2], after[2])
    assert len(before[1]) == len(after[1])


def test_封城后会报警_但默认等人来决定要不要修正(make):
    p, store = make()
    run(p, "2020-03-02", 20)
    alarms = store.events().query("kind == '报警'")["day"]
    assert "2020-03-17" <= alarms.iloc[0] <= "2020-03-20"
    assert "打开应急修正" not in store.events()["kind"].tolist()


class Before(QuickModel):
    """假装模型不知道封城：一直比真实用电高 12%。"""
    factor = 1.12


def test_人打开修正后_马上重算明天的预测_误差变小_恢复后自动关闭(make):
    p, store = make(model=Before, on_alarm=False)
    run(p, "2019-05-13", 10)
    today = date(2019, 5, 22)
    before = store.forecasts("2019-05-23", "2019-05-23")
    p.switch(True, today, "人工操作")
    p.run_day(today)
    after = store.forecasts("2019-05-23", "2019-05-23")
    assert (after["p50"] / before["p50"]).round(3).nunique() == 1 and 0.85 < after["p50"].sum() / before["p50"].sum() < 0.93
    pd.testing.assert_series_equal(after["raw"], before["raw"])               # 没修正的预测也留着，用来比较哪个更准
    run(p, "2019-05-23", 5)
    done = store.daily().loc["2019-05-23":]
    assert (done["mape"] < done["raw_mape"]).all() and done["correcting"].all()
    p.model.factor = 1.0                                                     # 模型自己恢复了
    run(p, "2019-05-28", 10)
    assert store.get("correcting") == "0" and store.events()["kind"].iloc[-1] == "关闭应急修正"


def test_新模型考试不通过_就继续用旧的(make):
    p, store = make()
    run(p, "2019-05-10", 22)                                                 # 旧模型至少要有两周的成绩，才能比较
    good = p.version

    class BadModel(QuickModel):
        factor = 1.5                                                         # 总是高估 50%

    p.make = BadModel
    p.run_day(date(2019, 6, 1))
    assert p.version == good and store.events()["kind"].iloc[-1] == "新模型没通过考试"


def test_数据有问题时_记录下来_并且不训练(make, history):
    broken = history.copy()
    span = (broken.index >= pd.Timestamp("2019-06-30 08:00", tz=TIMEZONE)) & (broken.index < pd.Timestamp("2019-07-01 08:00", tz=TIMEZONE))
    broken.loc[span, "load"] *= 1000                                         # 有人把单位换成了千瓦
    p, store = make(broken)
    run(p, "2019-06-25", 7)
    events = store.events()
    assert "数据有问题" in events["kind"].tolist()
    assert not ((events["day"] == "2019-07-01") & events["kind"].isin(["上线新模型", "新模型没通过考试"])).any()


def test_夏令时那两天_不会出错(make):
    p, _ = make()
    run(p, "2019-03-28", 6)
    run(p, "2019-10-24", 6)


def test_检查数据_只和以前比_不会因为上周是假日误报(make):
    p, _ = make()
    assert p.check_data(pd.Timestamp("2020-01-09 08:00", tz=TIMEZONE)) == []  # 上周同一天是 1 月 2 日，大家都在放假
    assert p.check_data(pd.Timestamp("2018-01-01 08:00", tz=TIMEZONE))        # 2017-12-31 的数据是空的
