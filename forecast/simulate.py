"""时间机器：从 2020-01-01 开始，一天一天运行到 2022-08-30，好像真的上线了一样。

    python -m forecast.simulate               五种维护方式各跑一遍，比较结果（约 10 分钟）
    python -m forecast.simulate --demo        只跑推荐的方式，并把每个版本登记到 MLflow（给接口和看板用，约 2 分钟）
"""
import argparse
import json
import re
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from forecast.config import FIGURES, RESULTS, ROOT, STORE
from forecast.data import load
from forecast.features import build
from forecast.models import BoostedTrees
from forecast.pipeline import Pipeline
from forecast.store import Store

START, END = date(2020, 1, 1), date(2022, 8, 29)


def in_lockdown(day: date) -> bool:
    """模拟人的判断：人看新闻就知道现在是封城，所以封城期间报警就打开应急修正。其他时候（例如热浪）不打开。"""
    return date(2020, 3, 16) <= day <= date(2020, 4, 26)


# 每一种都是在上一种的基础上多做一件事，这样能看出每件事有多少用
WAYS = {"上线后不管": dict(monthly=False, on_alarm=False), "每月定期重训": dict(on_alarm=False), "＋ 报警后马上重训": dict(),
        "＋ 自动打开应急修正": dict(approve=lambda day: True), "＋ 由人决定要不要修正": dict(approve=in_lockdown)}
PERIODS = {"封城前（1 月 1 日 – 3 月 15 日）": ("2020-01-01", "2020-03-15"), "封城（3 月 16 日 – 4 月 26 日）": ("2020-03-16", "2020-04-26"),
           "之后到 2020 年底": ("2020-04-27", "2020-12-31"), "2021 年": ("2021-01-01", "2021-12-31"), "2022 年 1 – 8 月": ("2022-01-01", "2022-08-31")}


class Remember(BoostedTrees):
    """几种方式在同一天训练出来的模型完全一样，所以每一天只训练一次。"""
    done: dict = {}

    def fit(self, x, y):
        if x.index[-1] not in self.done:
            self.done[x.index[-1]] = super().fit(x, y)
        return self.done[x.index[-1]]


def run(store: Store, history, features, end: date = END, **options) -> None:
    pipeline = Pipeline(store, history, features=features, **options)
    day = START
    while day <= end:
        pipeline.run_day(day)
        if day.day == 1:
            print(" ", day, flush=True)
        day += timedelta(days=1)


def compare() -> None:
    history = load()
    features = build(history, "2015-02-01", "2022-08-30")
    table, daily, events = {}, {}, {}
    for name, options in WAYS.items():
        print(name)
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "ops.db")
            run(store, history, features, use_registry=False, make=Remember, **options)
            d, events[name] = store.daily(), store.events()
        daily[name] = d
        trained = events[name]["kind"].isin(["上线新模型", "新模型没通过考试"]).sum()
        table[name] = {p: round(d.loc[a:b, "mape"].mean(), 2) for p, (a, b) in PERIODS.items()} | {
            "全部": round(d["mape"].mean(), 2), "覆盖率": round(d["covered"].mean() * 100, 1), "训练次数": int(trained)}
    d = daily["每月定期重训"]
    table["上周同一时间（基准）"] = {p: round(d.loc[a:b, "naive_mape"].mean(), 2) for p, (a, b) in PERIODS.items()} | {"全部": round(d["naive_mape"].mean(), 2), "覆盖率": None, "训练次数": 0}
    log = events["＋ 自动打开应急修正"]
    result = {"结果": table, "每次打开修正，有没有用": episodes(daily, log), "没通过考试": int((log["kind"] == "新模型没通过考试").sum()),
              "事件": {name: e[e["kind"] != "上线新模型"].to_dict("records") for name, e in events.items() if len(e)}}
    (RESULTS / "simulation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat({k: v["mape"] for k, v in daily.items()} | {"基准": d["naive_mape"]}, axis=1).round(3).to_csv(RESULTS / "simulation_daily.csv")
    fill_readme(table)
    print(pd.DataFrame(table).T.to_string())
    print(*result["每次打开修正，有没有用"], sep="\n")
    draw(daily)


def fill_readme(table: dict) -> None:
    """把结果填进两份 README 的表格（英文和中文），不用手抄数字。"""
    english = {"上线后不管": "Deploy and leave it", "每月定期重训": "Retrain every month", "＋ 报警后马上重训": "+ Retrain right after an alarm",
               "＋ 自动打开应急修正": "+ Turn on the emergency correction automatically", "＋ 由人决定要不要修正": "+ Let a person decide on the correction",
               "上周同一时间（基准）": "Same hour last week (baseline)"}
    headers = {"README.md": ["Maintenance approach", "Error, 6 weeks of lockdown", "Error, 32 months", "Actuals inside the forecast range", "Trainings"],
               "README.zh-CN.md": ["维护方式", "封城 6 周的误差", "32 个月的误差", "真实值落在预测范围里", "训练次数"]}
    for file, header in headers.items():
        lines = ["| " + " | ".join(header) + " |", "|---|---|---|---|---|"]
        for name, row in table.items():
            lockdown = next(v for k, v in row.items() if k.startswith("封城（"))
            label = english[name] if file == "README.md" else name
            lines.append(f"| {label} | {lockdown:.2f}% | {row['全部']:.2f}% | " + (f"{row['覆盖率']}%" if row["覆盖率"] else "—") + f" | {row['训练次数'] or '—'} |")
        path = ROOT / file
        text = path.read_text(encoding="utf-8")
        path.write_text(re.sub(r"(<!-- simulation:开始 -->\n).*?(<!-- simulation:结束 -->)", lambda m: m[1] + "\n".join(lines) + "\n" + m[2], text, flags=re.S), encoding="utf-8")


def episodes(daily: dict[str, pd.DataFrame], log: pd.DataFrame) -> list[dict]:
    """自动修正每次打开的那段时间，和同一段时间不修正的方式比。"""
    opened, closed = (log.loc[log["kind"] == k, "day"].tolist() for k in ("打开应急修正", "关闭应急修正"))
    rows = []
    for a, b in zip(opened, closed):
        span = slice(pd.Timestamp(a) + pd.Timedelta(days=1), pd.Timestamp(b))                 # 今天打开，影响的是明天的预测
        rows.append({"打开": a, "关闭": b, "不修正": round(float(daily["每月定期重训"].loc[span, "mape"].mean()), 2), "修正后": round(float(daily["＋ 自动打开应急修正"].loc[span, "mape"].mean()), 2)})
    return rows


def draw(daily: dict[str, pd.DataFrame]) -> None:
    import matplotlib.pyplot as plt

    from forecast.plot_style import BLUE, MUTED, ORANGE, PALE, save, setup, title
    setup()
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    span = slice("2020-02-15", "2020-05-31")
    lines = [(name, color, daily[name]["mape"]) for name, color in (("上线后不管", PALE), ("每月定期重训", ORANGE), ("＋ 由人决定要不要修正", BLUE))]
    for name, color, series in lines:
        ax.plot(series.rolling(7).mean().loc[span], color=color, label=name.replace("＋ 由人决定要不要修正", "定期重训 ＋ 人工打开应急修正"), lw=2.4 if color == BLUE else 1.8)
    ax.axvline(pd.Timestamp("2020-03-16"), color=MUTED, lw=1, ls="--")
    ax.text(pd.Timestamp("2020-03-15"), ax.get_ylim()[1] * 0.97, "3 月 16 日封城", ha="right", va="top", color=MUTED)
    ax.set(ylabel="最近 7 天的平均误差（%）", ylim=(0, None))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m-%d"))
    ax.legend(loc="upper right")
    title(ax, "只靠定期重训救不了急，应急修正让误差更快降下来")
    save(fig, FIGURES / "fig3_lockdown.png")


def demo() -> None:
    shutil.rmtree(STORE, ignore_errors=True)
    history = load()
    run(Store(), history, build(history, "2015-02-01", "2022-08-30"), end=date(2020, 6, 30), approve=in_lockdown)
    print("已生成 store/。现在可以启动接口和看板了")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    demo() if p.parse_args().demo else compare()
