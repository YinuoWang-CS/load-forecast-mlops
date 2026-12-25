"""三种模型，用法一样：fit(特征, 用电量)，predict(特征) 返回 p10、p50、p90 三列。"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from forecast.config import QUANTILES
from forecast.features import CATEGORY, FEATURES

COLUMNS = ["p10", "p50", "p90"]


class WithErrorBand:
    """只会预测一个数的模型，用「训练时每个小时的误差有多大」来估计范围。"""

    def _learn_band(self, x: pd.DataFrame, y: pd.Series, fitted: np.ndarray) -> None:
        error = pd.Series(y.to_numpy() - fitted, index=x["hour"].to_numpy())
        self.band = error.groupby(level=0).quantile(list(QUANTILES)).unstack()

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        middle = self._middle(x)
        band = self.band.loc[x["hour"]].to_numpy()
        return pd.DataFrame({"p10": middle + band[:, 0], "p50": middle, "p90": middle + band[:, 2]}, index=x.index)


class SeasonalNaive(WithErrorBand):
    """基准：和上周同一天、同一小时一样。任何模型都要先赢过它。"""
    name = "上周同一时间"

    def fit(self, x, y):
        self._learn_band(x, y, self._middle(x))
        return self

    def _middle(self, x):
        return x["load_7d"].fillna(x["load_14d"]).to_numpy()


class LinearModel(WithErrorBand):
    """Ridge 线性回归。日历信息变成一个个开关（例如「周一 8 点」是一个开关），其他数字直接用。"""
    name = "Ridge 线性回归"

    def __init__(self, features=FEATURES):
        self.features = features

    def _prepare(self, x):
        x = x[self.features].copy()
        x["slot"] = x["weekday"] * 100 + x["hour"]                        # 每周的第几个小时
        x["holiday_hour"] = x["holiday_kind"] * 100 + x["hour"]
        return x

    def fit(self, x, y):
        switches = ["slot", "holiday_hour", "month"]
        numbers = [f for f in self.features if f not in {*CATEGORY, "month", "day_of_year"}]
        self.model = make_pipeline(
            make_column_transformer((OneHotEncoder(handle_unknown="ignore"), switches),
                                    (make_pipeline(SimpleImputer(), StandardScaler()), numbers)),
            Ridge(alpha=10)).fit(self._prepare(x), y)
        self._learn_band(x, y, self._middle(x))
        return self

    def _middle(self, x):
        return self.model.predict(self._prepare(x))


class BoostedTrees:
    """LightGBM 分位数回归：P10、P50、P90 各训练一个模型。

    分位数损失：预测 P90 时，低估的惩罚是高估的 9 倍，所以模型会偏向高一点，让 90% 的真实值落在它下面。
    """
    name = "LightGBM"

    def __init__(self, features=FEATURES, **params):
        self.features = features
        self.params = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1,
                       "colsample_bytree": 0.8, "reg_lambda": 1.0, "random_state": 0, "n_jobs": -1, "verbose": -1} | params

    def _fit_quantiles(self, x, y, quantiles):
        return {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(x[self.features], y, categorical_feature=CATEGORY) for q in quantiles}

    def fit(self, x, y):
        # 模型对见过的数据总是太自信，范围会偏窄。所以留出最近 8 周不参加训练，看真实误差有多大，再把范围放宽（保形校准，CQR）
        recent = x.index >= x.index[-1] - pd.DateOffset(weeks=8)
        trial = self._fit_quantiles(x[~recent], y[~recent], QUANTILES)
        low, middle, high = (trial[q].predict(x.loc[recent, self.features]) for q in QUANTILES)
        self.exam = pd.Series(middle, index=x.index[recent])                              # 顺便当作考试：新模型在没见过的 8 周里预测得怎么样
        miss = np.maximum(low - y[recent].to_numpy(), y[recent].to_numpy() - high)       # 正数 = 落在范围外面多少，负数 = 离边界还有多远
        self.widen = float(np.quantile(miss, QUANTILES[-1] - QUANTILES[0]))
        self.models = self._fit_quantiles(x, y, QUANTILES)                                # 正式的模型用全部数据训练
        return self

    def predict(self, x):
        p10, p50, p90 = (self.models[q].predict(x[self.features]) for q in QUANTILES)
        out = np.sort(np.column_stack([p10 - self.widen, p50, p90 + self.widen]), axis=1)  # 三个模型分开训练，偶尔会 P10 > P50，排一下顺序
        return pd.DataFrame(out, columns=COLUMNS, index=x.index)

    def importance(self) -> pd.Series:
        gain = self.models[0.5].booster_.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.features).sort_values(ascending=False)


def score(actual: pd.Series, pred: pd.DataFrame) -> dict:
    """MAPE：平均错百分之几。RMSE：大错误惩罚更重。pinball：三个分位数一起评分。覆盖率：真实值有多少落在范围里（目标 80%）。"""
    ok = actual.notna() & pred["p50"].notna()
    y, p = actual[ok], pred[ok]
    pinball = np.mean([np.maximum(q * (y - p[c]), (q - 1) * (y - p[c])).mean() for q, c in zip(QUANTILES, COLUMNS)])
    return {"MAPE": round(float(((y - p["p50"]).abs() / y).mean() * 100), 2), "RMSE": round(float(np.sqrt(((y - p["p50"]) ** 2).mean())), 1),
            "pinball": round(float(pinball), 2), "覆盖率": round(float(((y >= p["p10"]) & (y <= p["p90"])).mean() * 100), 1),
            "范围宽度": round(float((p["p90"] - p["p10"]).mean()), 1)}
