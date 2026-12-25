"""预测接口。

    uvicorn forecast.api:app --port 8000

GET /forecast?day=2020-06-30   一天 24 小时的预测
GET /status                    现在用哪个模型、最近准不准
GET /health  /ready            给 Kubernetes 用
GET /metrics                   给 Prometheus 用
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from forecast import registry
from forecast.data import load
from forecast.features import build
from forecast.store import Store

log = logging.getLogger("forecast")
RELOAD_SECONDS = 30


class Hour(BaseModel):
    time: str
    p10: float
    p50: float
    p90: float


class DayForecast(BaseModel):
    day: date
    model_version: int
    source: str                             # saved = 每天早上存好的；live = 现在算的
    unit: str = "MW"
    hours: list[Hour]


def create_app(store: Store | None = None) -> FastAPI:
    state: dict = {"model": None, "version": None}
    metrics = CollectorRegistry()
    requests = Counter("api_requests_total", "请求数量", ["path", "status"], registry=metrics)
    seconds = Histogram("api_request_seconds", "响应时间", ["path"], registry=metrics)
    version = Gauge("model_version", "正在使用的模型版本", registry=metrics)
    error = Gauge("forecast_mape_7d", "最近 7 天的平均误差（%）", registry=metrics)
    covered = Gauge("forecast_coverage_7d", "最近 7 天，真实值落在预测范围里的比例", registry=metrics)
    cusum = Gauge("forecast_cusum", "累积偏差，超过 5 会报警", registry=metrics)
    correcting = Gauge("forecast_correcting", "应急修正是不是开着", registry=metrics)

    def reload() -> None:
        """有新的 champion 就换上。先把新模型读进来再替换，换的时候不会影响正在处理的请求。"""
        latest = registry.champion_version()
        if latest is not None and latest != state["version"]:
            number, model = registry.champion()
            state.update(model=model, version=number)
            version.set(number)
            log.warning("已换成第 %s 版模型", number)

    async def keep_checking() -> None:
        while True:
            await asyncio.sleep(RELOAD_SECONDS)
            try:
                await asyncio.to_thread(reload)
            except Exception:
                log.exception("检查新模型失败，继续用旧的")            # 登记中心坏了，接口也要能继续工作

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state.update(store=store or Store(), history=load())
        try:
            reload()
        except Exception:
            log.exception("启动时没有读到模型")
        task = asyncio.create_task(keep_checking())
        yield
        task.cancel()

    app = FastAPI(title="苏黎世用电量预测", lifespan=lifespan)

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = route.path if route else "unknown"
        requests.labels(path, response.status_code).inc()
        seconds.labels(path).observe(time.perf_counter() - start)
        return response

    @app.get("/forecast")
    def forecast(day: date) -> DayForecast:
        saved = state["store"].forecasts(str(day), str(day))
        if not saved.empty:
            rows, number, source = saved, int(saved["version"].iloc[0]), "saved"
        else:
            if state["model"] is None:
                raise HTTPException(503, "还没有可以用的模型")
            first, last = state["history"].index[0].date(), state["history"].index[-1].date()
            if not (day.toordinal() - first.toordinal() >= 35 and day.toordinal() - last.toordinal() <= 1):
                raise HTTPException(404, f"只能预测 {first} 的 5 周后，到 {last} 的第二天")
            rows, number, source = state["model"].predict(build(state["history"], day, day)), state["version"], "live"
        return DayForecast(day=day, model_version=number, source=source,
                           hours=[Hour(time=t.isoformat(), p10=round(r.p10, 1), p50=round(r.p50, 1), p90=round(r.p90, 1)) for t, r in rows.iterrows()])

    @app.get("/status")
    def status() -> dict:
        week = state["store"].daily().tail(7)
        return {"model_version": state["version"], "last_day": str(week.index[-1].date()) if len(week) else None,
                "mape_7d": round(float(week["mape"].mean()), 2) if len(week) else None, "correcting": state["store"].get("correcting") == "1"}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        if state["model"] is None:
            raise HTTPException(503, "模型还没有准备好")
        return {"status": "ok", "model_version": state["version"]}

    @app.get("/metrics")
    def prometheus() -> Response:
        week = state["store"].daily().tail(7)
        if len(week):
            error.set(week["mape"].mean())
            covered.set(week["covered"].mean())
            cusum.set(week[["cusum_high", "cusum_low"]].iloc[-1].max())
            correcting.set(week["correcting"].iloc[-1])
        return Response(generate_latest(metrics), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
