import numpy as np
import pandas as pd
import pytest

from forecast import experiments
from forecast.data import clean, find_bad, load
from forecast.models import BoostedTrees, score
from forecast.monitor import Cusum, psi
from tests.helpers import QuickModel


def test_CUSUM_正常波动不报警_一直偏一点会报警():
    rng = np.random.default_rng(0)
    quiet = Cusum(0, 1, slack=1, limit=5)
    assert not any(quiet.update(z) for z in rng.normal(0, 1, 365))
    drift = Cusum(0, 1, slack=1, limit=5)
    days = next(i for i in range(1, 100) if drift.update(-2.5))               # 每天都偏低 2.5 个标准差
    assert days == 4                                                         # 1.5 × 4 = 6 > 5


def test_CUSUM_一天特别大的误差_不会报警():
    c = Cusum(0, 1, slack=1, limit=5)
    assert not c.update(5.5) and not c.update(0)


def test_PSI():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02                              # 分布一样
    assert psi(a, rng.normal(1, 1, 5000)) > 0.25                              # 整体变大
    assert np.isfinite(psi(a, np.full(100, 99.0)))                            # 全部落在参考范围外，也不会出错


def test_监控实验_刚下载的项目没有缓存文件夹_也能运行(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "CACHE", tmp_path / "raw" / "predictions.parquet")
    monkeypatch.setattr(experiments, "BoostedTrees", QuickModel)
    history = load()
    first = experiments.daily_errors(history)                                 # 第一次：算出来，再存起来
    again = experiments.daily_errors(history)                                 # 第二次：直接读存好的
    pd.testing.assert_frame_equal(first, again, check_freq=False)


def test_时间是UTC_换成瑞士时间后_早高峰全年都在同一时间():
    df = load()
    def rush(month):
        week = df["load"].loc[month]
        week = week[week.index.day_of_week < 5]
        return week.groupby(week.index.hour).mean().diff().loc[4:10].idxmax()
    assert rush("2019-02") == rush("2019-06") == 7


def test_单位换算_和错误数据():
    index = pd.date_range("2020-01-01", periods=9, freq="15min", name="Timestamp")
    raw = pd.DataFrame({"Value_NE5": 1000.0, "Value_NE7": 1500.0, "T [°C]": 1.0, "StrGlo [W/m2]": 0.0}, index=index)
    assert clean(raw)["load"].tolist() == [10.0, 10.0]                        # 2500 千瓦时 / 15 分钟 = 10 兆瓦；最后不完整的一小时去掉
    hours = pd.date_range("2020-01-01", periods=24 * 7 * 6, freq="1h", tz="UTC")
    fine = pd.DataFrame({"load": 300.0}, index=hours)
    fine.iloc[500, 0] = 80
    assert find_bad(fine).sum() == 1


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(0)
    index = pd.date_range("2019-01-01", periods=24 * 200, freq="1h", tz="Europe/Zurich")
    x = pd.DataFrame({"hour": index.hour, "weekday": index.day_of_week, "holiday_kind": 0, "a": rng.normal(size=len(index))}, index=index)
    y = pd.Series(300 + 30 * np.sin(index.hour / 24 * 2 * np.pi) + 10 * x["a"].to_numpy() + rng.normal(0, 8, len(index)), index)
    return x, y


def test_模型的范围_大约包住80的真实值_而且不会交叉(noisy):
    x, y = noisy
    model = BoostedTrees(features=["hour", "weekday", "holiday_kind", "a"], n_estimators=60).fit(x.iloc[:4000], y.iloc[:4000])
    p = model.predict(x.iloc[4000:])
    assert (p["p10"] <= p["p50"]).all() and (p["p50"] <= p["p90"]).all()
    assert 72 < score(y.iloc[4000:], p)["覆盖率"] < 88


def test_评分_和手算一样():
    y, p = pd.Series([100.0, 200.0]), pd.DataFrame({"p10": [90.0, 190.0], "p50": [110.0, 200.0], "p90": [120.0, 195.0]})
    s = score(y, p)
    assert s["MAPE"] == 5.0 and s["RMSE"] == 7.1 and s["覆盖率"] == 50.0
