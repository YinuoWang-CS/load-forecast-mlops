"""登记中心和接口的测试。每个测试都用自己的临时文件夹，不影响真正的 store/。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from forecast import api, registry
from forecast.data import load
from forecast.features import build
from forecast.pipeline import Pipeline
from forecast.store import Store
from tests.helpers import QuickModel


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "STORE", tmp_path)
    monkeypatch.setattr(registry, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    return tmp_path


@pytest.fixture(scope="module")
def history():
    return load()


def trained(history, factor=1.0):
    x = build(history, "2019-01-01", "2019-03-31")
    model = QuickModel().fit(x, history["load"].reindex(x.index))
    model.factor = factor
    return model


def test_登记两个版本_上线_再回滚(folder, history):
    assert registry.champion_version() is None
    first = registry.save(trained(history, 1.0), {"exam_mape": 2.0}, {"day": "2020-01-01", "reason": "第一次训练", "passed": "True"})
    assert registry.champion_version() is None                               # 只是登记，还没有上线
    registry.promote(first)
    second = registry.save(trained(history, 1.1), {"exam_mape": 1.9, "champion_mape": 2.0}, {"day": "2020-02-01", "reason": "每月定期", "passed": "True"})
    registry.promote(second)
    assert (registry.champion()[0], registry.champion()[1].factor) == (2, 1.1)
    registry.promote(first)
    assert (registry.champion()[0], registry.champion()[1].factor) == (1, 1.0)
    table = registry.versions()
    assert table["版本"].tolist() == [2, 1] and table["正在使用"].tolist() == [False, True]


def test_流程重新启动后_会从登记中心读回正在使用的模型(folder, history):
    Pipeline(Store(folder / "ops.db"), history, make=QuickModel).run_day(date(2019, 6, 3))
    again = Pipeline(Store(folder / "ops.db"), history, make=QuickModel)     # 新的进程，内存里没有模型
    assert again.run_day(date(2019, 6, 4))["version"] == 1
    assert len(registry.versions()) == 1                                     # 没有重新训练


def test_接口_没有模型时说还没准备好(folder):
    with TestClient(api.create_app(Store(folder / "ops.db"))) as c:
        assert c.get("/health").status_code == 200                           # 程序活着
        assert c.get("/ready").status_code == 503                            # 但还不能接请求
        assert c.get("/forecast", params={"day": "2020-06-30"}).status_code == 503


@pytest.fixture
def running(folder, history):
    store = Store(folder / "ops.db")
    p = Pipeline(store, history, make=QuickModel)
    for i in range(10):
        p.run_day(date(2019, 6, 3) + timedelta(days=i))
    with TestClient(api.create_app(store)) as c:
        yield c


def test_接口_存好的预测和现算的预测(running):
    saved = running.get("/forecast", params={"day": "2019-06-05"}).json()
    assert (saved["source"], saved["model_version"], len(saved["hours"])) == ("saved", 1, 24)
    live = running.get("/forecast", params={"day": "2022-08-31"}).json()     # 数据的最后一天是 8 月 31 日
    assert live["source"] == "live" and all(h["p10"] <= h["p50"] <= h["p90"] for h in live["hours"])
    assert len(running.get("/forecast", params={"day": "2021-10-31"}).json()["hours"]) == 25      # 夏令时结束那天有 25 小时


@pytest.mark.parametrize("day, code", [("2030-01-01", 404), ("2015-01-03", 404), ("not-a-day", 422)])
def test_接口_不能预测的日子(running, day, code):
    assert running.get("/forecast", params={"day": day}).status_code == code


def test_接口_状态和监控指标(running):
    status = running.get("/status").json()
    assert status["model_version"] == 1 and status["last_day"] == "2019-06-11" and 0 < status["mape_7d"] < 20
    text = running.get("/metrics").text
    assert "forecast_mape_7d " in text and 'api_requests_total{path="/status",status="200"} 1.0' in text


def test_很多请求同时读记录_不会出错(running):
    """压测时发现过：所有请求共用一个 SQLite 连接，几千个请求里会有几个失败。"""
    with ThreadPoolExecutor(16) as pool:
        codes = list(pool.map(lambda _: running.get("/forecast", params={"day": "2019-06-05"}).status_code, range(600)))
    assert set(codes) == {200}
