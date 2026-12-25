"""看板：调度员看明天要用多少电，维护模型的人看模型还准不准。

    streamlit run dashboard/app.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forecast import registry  # noqa: E402
from forecast.config import CUSUM_LIMIT, TIMEZONE  # noqa: E402
from forecast.data import load  # noqa: E402
from forecast.features import earlier, issue_time  # noqa: E402
from forecast.pipeline import Pipeline  # noqa: E402
from forecast.store import Store  # noqa: E402

BLUE, ORANGE, RED, INK, MUTED, PALE = "#257de0", "#f47230", "#dc3c3d", "#191919", "#666666", "#b9c0c9"
WEEK = "一二三四五六日"

st.set_page_config("苏黎世用电量预测", "⚡", layout="wide")
st.markdown("<style>.block-container{max-width:1100px;padding-top:2.5rem}</style>", unsafe_allow_html=True)
history = st.cache_data(load)()
store = Store()


def clock(df: pd.DataFrame) -> pd.DataFrame:
    """去掉时区，图上就显示瑞士当地的时间，而不是看图的人电脑上的时间。"""
    out = df.copy()
    out.index = out.index.tz_localize(None)
    return out.rename_axis("时间").reset_index()


def chart(*layers, height=320):
    st.altair_chart(alt.layer(*layers).properties(height=height).configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#e6e6e6", domain=False, ticks=False)
                    .configure_view(strokeWidth=0).configure_legend(orient="top", title=None, labelColor=INK, offset=6), width="stretch")


def cn(day: date) -> str:
    return f"{day.month} 月 {day.day} 日（周{WEEK[day.weekday()]}）"


last_run = store.get("last_run")
if not last_run:
    st.warning("还没有数据。先运行 `python -m forecast.simulate --demo`，大约 2 分钟。")
    st.stop()
last_run = date.fromisoformat(last_run)

tomorrow_tab, health_tab = st.tabs(["明天要用多少电", "模型还准不准"])

with tomorrow_tab:
    today = st.columns(4)[0].date_input("回放到哪一天", last_run, min_value=date(2020, 1, 1), max_value=last_run)
    target, now = today + timedelta(days=1), issue_time(pd.Timestamp(today + timedelta(days=1)))
    rows = store.forecasts(str(target), str(target))
    if rows.empty:
        st.info("这一天没有预测记录")
        st.stop()
    top = rows["p50"].idxmax()
    st.subheader(f"{cn(target)}最高用电 {rows.loc[top, 'p50']:.0f} 兆瓦，在 {top.hour} 点")
    lastweek = pd.Series(history["load"].reindex(earlier(rows.index, 168)).to_numpy(), rows.index)
    diff = rows["p50"].sum() / lastweek.sum() - 1
    st.write(f"八成把握在 {rows.loc[top, 'p10']:.0f} 到 {rows.loc[top, 'p90']:.0f} 之间。全天用电比上周同一天{'多' if diff > 0 else '少'} {abs(diff):.1%}。"
             + ("现在开着应急修正：预测已经按最近 7 天的真实用电调整过。" if (rows["p50"] != rows["raw"]).any() else ""))

    actual = history["load"][(history.index >= now - pd.DateOffset(days=3)) & (history.index < now)].to_frame("用电量")
    line = pd.concat([clock(actual).assign(线="实际用电"), clock(rows.rename(columns={"p50": "用电量"})).assign(线="预测"),
                      clock(lastweek.to_frame("用电量")).assign(线="上周同一天")])
    color = alt.Color("线:N", scale=alt.Scale(domain=["实际用电", "预测", "上周同一天"], range=[INK, BLUE, PALE]))
    x = alt.X("时间:T", title=None, axis=alt.Axis(format="%m-%d %H:%M", labelOverlap=True))
    y = alt.Y("用电量:Q", title="兆瓦", scale=alt.Scale(zero=False))
    chart(alt.Chart(clock(rows)).mark_area(color=BLUE, opacity=0.18).encode(x, alt.Y("p10:Q", title="兆瓦", scale=alt.Scale(zero=False)), alt.Y2("p90:Q")),
          alt.Chart(line).mark_line(strokeWidth=2).encode(x, y, color, tooltip=[alt.Tooltip("时间:T", format="%m-%d %H:%M"), "线:N", alt.Tooltip("用电量:Q", format=".0f")]))
    st.caption("浅蓝色区域：八成把握的范围。中间空着的一段是今天 8 点以后，预测时还不知道。")
    table = rows[["p10", "p50", "p90"]].round(1).rename(columns={"p10": "偏低的情况", "p50": "预测", "p90": "偏高的情况"})
    table.index = [t.strftime("%Y-%m-%d %H:%M") for t in rows.index]
    st.download_button("下载 24 小时预测（CSV）", table.to_csv(index_label="时间").encode("utf-8-sig"), f"预测_{target}.csv", "text/csv")
    with st.expander("看每小时的数字"):
        st.dataframe(table, height=300)

with health_tab:
    daily, events = store.daily(), store.events()
    week = daily.tail(7)
    if week.empty:
        st.info("运行满 3 天后，这里会显示误差")
        st.stop()
    correcting = store.get("correcting") == "1"
    recent_alarms = events[(events["kind"] == "报警") & (events["day"] > str(last_run - timedelta(days=14)))]
    better = 1 - week["mape"].mean() / week["naive_mape"].mean()
    st.subheader(("应急修正开着。" if correcting else "两周内有报警。" if len(recent_alarms) else "模型正常。") + f"最近 7 天平均误差 {week['mape'].mean():.2f}%")
    st.write(f"比「和上周一样」的办法{'小' if better > 0 else '大'} {abs(better):.0%}。真实用电有 {week['covered'].mean():.0%} 落在预测范围里，目标是 80%。正在使用第 {store.forecasts(str(last_run), str(last_run + timedelta(days=1)))['version'].iloc[-1]:.0f} 版模型。")

    # 报警只能说明「不对劲」，不知道原因。封城这种长期变化适合修正，热浪这种几天就过去的不适合，所以让人来决定
    if correcting or len(recent_alarms):
        with st.container(border=True):
            if len(recent_alarms):
                st.write(f"**{recent_alarms['day'].iloc[-1]} 报警**：{recent_alarms['detail'].iloc[-1]}")
            if correcting:
                st.write(f"修正之后，最近 7 天的误差是 {week['mape'].mean():.2f}%；如果不修正，是 {week['raw_mape'].mean():.2f}%。不修正更准时，会自动关闭。")
            else:
                st.write("先想一想原因：是会持续很久的变化（封城、大工厂搬走），还是几天就会过去的天气？只有第一种才适合打开应急修正。")
            if st.button("关闭应急修正" if correcting else "打开应急修正", type="primary"):
                with st.spinner("正在重新计算明天的预测"):
                    pipeline = Pipeline(store, history)
                    pipeline.switch(not correcting, last_run, "人工操作")
                    pipeline.run_day(last_run)
                st.rerun()

    st.markdown("**平均误差（最近 7 天，%）**")
    smooth = daily[["mape", "naive_mape"]].rolling(7).mean().rename(columns={"mape": "模型", "naive_mape": "和上周一样"}).rename_axis("日期").reset_index().melt("日期", var_name="线", value_name="误差")
    alarms = pd.DataFrame({"日期": pd.to_datetime(events.loc[events["kind"] == "报警", "day"])})
    day = alt.X("日期:T", title=None, axis=alt.Axis(format="%Y-%m-%d", labelOverlap=True, tickCount=8))
    rule = alt.Chart(alarms).mark_rule(color=RED, strokeDash=[4, 3]).encode(day, tooltip=[alt.Tooltip("日期:T", title="报警", format="%Y-%m-%d")])
    chart(alt.Chart(smooth.dropna()).mark_line(strokeWidth=2).encode(day, alt.Y("误差:Q", title=None), alt.Color("线:N", scale=alt.Scale(domain=["模型", "和上周一样"], range=[BLUE, PALE])),
                                                            tooltip=[alt.Tooltip("日期:T", format="%Y-%m-%d"), "线:N", alt.Tooltip("误差:Q", format=".2f")]), rule, height=240)

    st.markdown("**累积偏差（一直偏高或一直偏低，就会越来越大）**")
    level = daily[["cusum_high", "cusum_low"]].max(axis=1).to_frame("累积偏差").rename_axis("日期").reset_index()
    chart(alt.Chart(level).mark_area(color=ORANGE, opacity=0.35, line={"color": ORANGE, "strokeWidth": 1.5}).encode(day, alt.Y("累积偏差:Q", title=None),
                                                                                                                  tooltip=[alt.Tooltip("日期:T", format="%Y-%m-%d"), alt.Tooltip("累积偏差:Q", format=".1f")]),
          alt.Chart(pd.DataFrame({"y": [CUSUM_LIMIT]})).mark_rule(color=RED).encode(y="y:Q"), rule, height=160)
    st.caption(f"红色横线是报警线（{CUSUM_LIMIT:.0f}）。红色虚线是报警的日子，报警后从 0 重新开始算。")

    st.markdown("**发生过的事**")
    st.dataframe(events.iloc[::-1].rename(columns={"day": "日期", "kind": "事情", "detail": "说明"}), hide_index=True, height="content")
    st.markdown("**模型版本**")
    table = registry.versions()
    for c in ("考试误差（%）", "旧模型误差（%）"):
        table[c] = table[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(table, hide_index=True, height="content")
    st.caption("要换回旧版本：`python -m forecast.registry --use 版本号`。接口 30 秒内会自动换上。")
