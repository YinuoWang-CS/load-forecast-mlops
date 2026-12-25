"""每天早上 8 点运行一次的流程。

    python -m forecast.pipeline --date 2020-03-18
    python -m forecast.pipeline --next              接着上一次，运行下一天（定时任务用）
    python -m forecast.pipeline --correct on        打开应急修正，重新算明天的预测（看板上也有这个按钮）

    检查数据 → 给昨天的预测打分 → 有没有报警 → 需要时重新训练 → 预测明天

同一天运行两次，结果一样，不会重复训练。
"""
import argparse
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from forecast import registry
from forecast.config import BIAS_MEAN, BIAS_STD, COOLDOWN_DAYS, CORRECT_DAYS, CUSUM_LIMIT, GATE, TIMEZONE
from forecast.data import load
from forecast.features import build, earlier, holiday_kind, issue_time, swiss_holidays
from forecast.models import BoostedTrees
from forecast.monitor import Cusum
from forecast.store import Store


def mape(actual: pd.Series, predicted: pd.Series) -> float:
    both = pd.concat([actual, predicted], axis=1, keys=["y", "p"]).dropna()
    return float(((both["y"] - both["p"]).abs() / both["y"]).mean() * 100)


class Pipeline:
    def __init__(self, store: Store, history: pd.DataFrame | None = None, monthly=True, on_alarm=True, approve=None, use_registry=True, make=BoostedTrees, features=None):
        """monthly：每月 1 号定期重训。on_alarm：报警后也重训。两个都关掉 = 上线后再也不管。

        approve(日期)：报警后要不要马上打开应急修正。默认不打开，等人来决定，原因见 README.zh-CN.md「报警之后」。
        features：提前算好的特征，模拟很多天时用，速度快很多（测试证明过，和一天一天算的结果一样）。
        """
        self.store, self.monthly, self.on_alarm, self.make = store, monthly, on_alarm, make
        self.approve = approve or (lambda day: False)
        self.history = load() if history is None else history
        self.use_registry, self.model, self.version = use_registry, None, 0
        self.ready = features

    def features(self, first, last) -> pd.DataFrame:
        if self.ready is None:
            return build(self.history, first, last)
        end = pd.Timestamp(last, tz=TIMEZONE) + pd.DateOffset(days=1)
        return self.ready[(self.ready.index >= pd.Timestamp(first, tz=TIMEZONE)) & (self.ready.index < end)]

    # ---------- 1. 检查数据 ----------
    def check_data(self, now: pd.Timestamp) -> list[str]:
        """过去 24 小时的数据有没有问题。只能和以前比，因为不知道以后会怎样。"""
        recent = self.history["load"][(self.history.index >= now - pd.DateOffset(days=1)) & (self.history.index < now)]
        problems = []
        if recent.isna().sum() > 3:
            problems.append(f"缺少 {int(recent.isna().sum())} 小时的数据")
        # 和前 5 周同一时间的中位数比。只看 1 周或 3 周的话，圣诞节和新年会连着出现，1 月初就会误报
        usual = np.nanmedian([self.history["load"].reindex(earlier(recent.index, 168 * k)) for k in range(1, 6)], axis=0)
        strange = int((np.abs(recent.to_numpy() / usual - 1) > 0.5).sum())
        if strange > 3:
            problems.append(f"{strange} 小时的用电量和平时差了一半以上")
        return problems

    # ---------- 2. 打分 ----------
    def grade(self, day: date) -> dict | None:
        done = self.store.forecasts(str(day), str(day))
        if done.empty:
            return None
        actual = self.history["load"].reindex(done.index)
        if actual.isna().all():
            return None
        naive = pd.Series(self.history["load"].reindex(earlier(done.index, 168)).to_numpy(), done.index)
        return {"mape": mape(actual, done["p50"]), "raw_mape": mape(actual, done["raw"]), "naive_mape": mape(actual, naive),
                "bias": float(((actual - done["raw"]) / actual).mean() * 100), "covered": float(((actual >= done["p10"]) & (actual <= done["p90"])).mean()),
                "correcting": int((done["p50"] != done["raw"]).any())}

    # ---------- 3. 监控 ----------
    def watch(self, day: date, bias: float) -> dict:
        """从前一天的累积值接着算。不能用「当前的累积值」：同一天运行两次，就会加两次。"""
        before = self.store.daily().loc[:str(day - timedelta(days=1))].tail(1)
        high, low = (float(before["cusum_high"].iloc[0]), float(before["cusum_low"].iloc[0])) if len(before) else (0.0, 0.0)
        cusum = Cusum(BIAS_MEAN, BIAS_STD, limit=CUSUM_LIMIT, high=high, low=low)
        # 假日本来就难预测，不放进监控，不然每个假日都会报警
        near_holiday = holiday_kind(day) or day + timedelta(days=1) in swiss_holidays() or day - timedelta(days=1) in swiss_holidays()
        alarm = False if near_holiday else cusum.update(bias)
        return {"alarm": int(alarm), "cusum_high": cusum.high, "cusum_low": cusum.low}

    # ---------- 4. 重训 ----------
    def retrain(self, today: date, reason: str) -> bool:
        """训练新模型，考试通过才上线。返回有没有上线。"""
        midnight = pd.Timestamp(today, tz=TIMEZONE)
        x = self.features("2015-02-01", today - timedelta(days=1))
        y = self.history["load"].reindex(x.index)
        ok = y.notna() & (x.index < midnight)
        model = self.make().fit(x[ok], y[ok])
        exam = mape(y, model.exam)
        # 旧模型在同一段时间的真实表现。比较的都是没有修正过的预测，这样才公平
        old = self.store.forecasts(str(model.exam.index[0].date()), str(today - timedelta(days=1)))
        old_mape = mape(y, old["raw"]) if len(old) > 24 * 14 else None
        passed = old_mape is None or exam <= old_mape * GATE
        detail = f"{reason}，新模型 {exam:.2f}%" + (f"，旧模型 {old_mape:.2f}%" if old_mape is not None else "")
        version = self.version + 1
        if self.use_registry:
            version = registry.save(model, {"exam_mape": exam} | ({"champion_mape": old_mape} if old_mape is not None else {}), {"day": str(today), "reason": reason, "passed": str(passed)})
        if passed:
            self.model, self.version = model, version
            if self.use_registry:
                registry.promote(version)
        self.store.set("last_train", today)
        self.store.event(str(today), "上线新模型" if passed else "新模型没通过考试", f"第 {version} 版，{detail}")
        return passed

    # ---------- 5. 预测 ----------
    def forecast(self, now: pd.Timestamp, target: date) -> pd.DataFrame:
        if self.model is None:
            self.version, self.model = registry.champion()
        out = self.model.predict(self.features(target, target))
        out["raw"] = out["p50"]
        if self.store.get("correcting") == "1":
            out[["p10", "p50", "p90"]] *= self.correction(now)
        return out

    def correction(self, now: pd.Timestamp) -> float:
        """应急修正：最近 7 天，实际用电一共是预测的几倍？明天的预测也乘上这个数。"""
        done = self.store.forecasts(str((now - pd.DateOffset(days=CORRECT_DAYS + 1)).date()), str(now.date()))
        done = done[(done.index < now) & (done.index >= now - pd.DateOffset(days=CORRECT_DAYS))]
        actual = self.history["load"].reindex(done.index)
        ok = actual.notna()
        return float(actual[ok].sum() / done["raw"][ok].sum()) if ok.sum() > 24 else 1.0

    def run_day(self, today: date) -> dict:
        now, yesterday = issue_time(pd.Timestamp(today + timedelta(days=1))), today - timedelta(days=1)
        problems = self.check_data(now)
        for p in problems:
            self.store.event(str(today), "数据有问题", p)

        result = self.grade(yesterday)
        alarm = False
        if result:
            result |= self.watch(yesterday, result["bias"])
            alarm = bool(result["alarm"])
            self.store.save_daily(str(yesterday), **result)
        if alarm and self.store.get("correcting") != "1":                    # 已经在处理了，就不再重复通知
            self.store.event(str(today), "报警", f"预测一直{'偏低' if result['bias'] > 0 else '偏高'}，昨天的平均偏差 {result['bias']:+.1f}%")
            if self.approve(today):
                self.switch(True, today)
        self._close_when_recovered(today)
        last = self.store.get("last_train")
        waited = (today - date.fromisoformat(last)).days if last else 10**6
        # 数据有问题时不训练：用错误的数据训练，模型会学坏
        if not problems and waited > 0:
            if not last:
                self.retrain(today, "第一次训练")
            elif self.monthly and today.day == 1:
                self.retrain(today, "每月定期")
            elif self.on_alarm and alarm and waited >= COOLDOWN_DAYS:
                self.retrain(today, "报警")

        tomorrow = today + timedelta(days=1)
        self.store.save_forecast(str(tomorrow), self.forecast(now, tomorrow), self.version)
        self.store.set("last_run", today)                                    # 放在最后：中间出错时，重试的还是同一天
        return {"day": str(today), "problems": problems, "version": self.version, **(result or {})}

    def switch(self, on: bool, today: date, why: str = "") -> None:
        """打开或关闭应急修正。"""
        if on != (self.store.get("correcting") == "1"):
            self.store.set("correcting", int(on))
            self.store.set("correct_since", today)
            self.store.event(str(today), "打开应急修正" if on else "关闭应急修正", why)

    def _close_when_recovered(self, today: date) -> None:
        """打开以后不用人记着关。满一周后，只要不修正反而更准，就自动关掉。"""
        if self.store.get("correcting") == "1" and (today - date.fromisoformat(self.store.get("correct_since"))).days > CORRECT_DAYS:
            week = self.store.daily().tail(CORRECT_DAYS)
            if week["raw_mape"].mean() <= week["mape"].mean():
                self.switch(False, today, "不修正已经更准")


def main() -> None:
    p = argparse.ArgumentParser()
    when = p.add_mutually_exclusive_group(required=True)
    when.add_argument("--date", type=date.fromisoformat, help="假装今天是哪一天")
    when.add_argument("--next", action="store_true", help="上一次运行的后一天")
    when.add_argument("--correct", choices=["on", "off"], help="打开或关闭应急修正")
    args = p.parse_args()
    store = Store()
    last, pipeline = date.fromisoformat(store.get("last_run", "2019-12-31")), Pipeline(store)
    if args.correct:
        pipeline.switch(args.correct == "on", last, "人工操作")
    today = args.date or (last if args.correct else last + timedelta(days=1))
    result = {k: round(v, 2) if isinstance(v, float) else v for k, v in pipeline.run_day(today).items()}
    print(json.dumps(result, ensure_ascii=False))                               # 一行 JSON，方便日志系统搜索


if __name__ == "__main__":
    main()
