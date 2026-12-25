import pandas as pd


class QuickModel:
    """预测 = 上周同一时间 × factor。"""
    factor = 1.0

    def fit(self, x, y):
        recent = x.index >= x.index[-1] - pd.DateOffset(weeks=8)
        self.exam = self._middle(x[recent])
        return self

    def _middle(self, x):
        return x["load_7d"].fillna(x["load_14d"]) * self.factor

    def predict(self, x):
        middle = self._middle(x)
        return pd.DataFrame({"p10": middle * 0.95, "p50": middle, "p90": middle * 1.05})
