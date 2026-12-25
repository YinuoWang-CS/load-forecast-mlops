# 接口、看板、每天的流程用同一个镜像，只是启动命令不一样
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 STORE_DIR=/store
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*   # LightGBM 需要
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit .streamlit
COPY data/hourly.parquet data/
COPY forecast forecast
COPY dashboard dashboard
# 不用管理员身份运行。编号写死成 1000，Kubernetes 里要用到
RUN useradd -u 1000 -m app && mkdir /store && chown app /store
USER app
VOLUME /store
EXPOSE 8000 8501
# 每次健康检查都写一行日志太多了，请求数量和速度看 /metrics
CMD ["uvicorn", "forecast.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
