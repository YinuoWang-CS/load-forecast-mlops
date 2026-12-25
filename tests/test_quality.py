"""模型质量也要测：代码没有报错，不代表预测是准的。

有人改坏了特征（例如把时间弄错一小时），其他测试可能都通过，但误差会变大，这里会发现。
"""
from forecast.backtest import walk_forward
from forecast.data import load
from forecast.features import build
from forecast.models import BoostedTrees, SeasonalNaive, score


def test_2019年春天_误差不能变大():
    history = load()
    x = build(history, "2015-02-01", "2019-06-30")
    y = history["load"].reindex(x.index)
    result = {m.name: score(y, walk_forward(m, x, y, "2019-05-01", "2019-07-01")) for m in (SeasonalNaive, BoostedTrees)}
    print(result)
    assert result["LightGBM"]["MAPE"] < 2.4
    assert result["LightGBM"]["MAPE"] < result["上周同一时间"]["MAPE"] * 0.7
    assert 70 < result["LightGBM"]["覆盖率"] < 90
