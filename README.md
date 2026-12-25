# Electricity Load Forecasting with MLOps

English | [中文](README.zh-CN.md)

[![Tests](https://github.com/YinuoWang-CS/load-forecast-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/YinuoWang-CS/load-forecast-mlops/actions/workflows/ci.yml)

Every morning at 8:00, forecast how much electricity the city of Zurich will use in each hour of tomorrow. The point is not only the model. It is what happens after go-live: how to notice that the model is no longer accurate, and what to do then.

![Dashboard: day 3 of the lockdown](docs/images/health.png)

*The dashboard on 18 March 2020: an alarm, with a button that turns on the emergency correction. The interface is in Chinese.*

## The problem

Electricity is hard to store in large amounts, so a supplier buys tomorrow's power a day ahead. Buy too little and you pay a high price at the last minute. Buy too much and you sell it cheaply. So you need to know roughly how much will be used in each hour.

Training a model is not hard. Keeping it useful is. Switzerland went into lockdown on 16 March 2020, factories and offices stopped, and within days the model's error went from 2% to 7%. A model cannot know by itself that something has happened. This project uses real Zurich data from 2015 to 2022 and plays out "32 months after go-live" from start to end.

## Results

### 1. How accurate is it?

For the whole of 2019, at 8:00 every morning, forecast the 24 hours of the next day using only what was known at that moment:

| Model | Mean error (MAPE) | Large errors (RMSE, MW) | Actuals inside the forecast range |
|---|---|---|---|
| Baseline: same hour last week | 4.13% | 23.1 | 79.0% |
| Ridge linear regression | 2.50% | 11.3 | 79.5% |
| **LightGBM** | **2.14%** | **9.5** | **79.2%** (target 80%) |
| LightGBM + perfect weather (experiment only) | 1.61% | 7.3 | 79.1% |

![One week of forecasts](figures/fig2_week.png)

*One week in June 2019: the band is the 80% range, blue is the forecast, black is actual use. Chart labels are in Chinese.*

The last row of the table shows that the most useful next step is not a more complex model. It is adding a weather forecast.

### 2. How to notice that the model is off

I used the lockdown as a real exam and compared 5 monitoring methods. A good method should find the lockdown quickly and should not raise false alarms in normal times:

![Comparison of monitoring methods](figures/fig4_detectors.png)

*Left: days with a false alarm in the 440 days before the lockdown. Right: days needed to detect the lockdown. Rows from the top: CUSUM, mean error of the last 7 days, PSI of load, KS of load, PSI of temperature (never detected), PSI of load with a fixed threshold of 0.25.*

I chose CUSUM. It adds up each day's deviation: a high day and a low day cancel out, but a steady drift in one direction raises an alarm. Many tutorials suggest monitoring the distribution of the input data (alarm when PSI goes above 0.25). Electricity use changes with the seasons anyway, so that rule raises false alarms on 200 of the 440 days.

### 3. What to do after an alarm

Starting on 1 January 2020, the system runs day by day until 30 August 2022, as if it were really live. Each row does one more thing than the row above it (the last row is a baseline):

<!-- simulation:开始 -->
| Maintenance approach | Error, 6 weeks of lockdown | Error, 32 months | Actuals inside the forecast range | Trainings |
|---|---|---|---|---|
| Deploy and leave it | 5.04% | 2.27% | 71.9% | 1 |
| Retrain every month | 4.87% | 2.21% | 79.4% | 32 |
| + Retrain right after an alarm | 4.88% | 2.21% | 79.7% | 35 |
| + Turn on the emergency correction automatically | 4.08% | 2.21% | 79.6% | 35 |
| + Let a person decide on the correction | 4.08% | 2.17% | 80.0% | 35 |
| Same hour last week (baseline) | 5.35% | 3.65% | — | — |
<!-- simulation:结束 -->

The emergency correction is simple: look at the last 7 days, work out how many times the forecast the actual use was, and multiply tomorrow's forecast by that number.

![Error during the lockdown](figures/fig3_lockdown.png)

*Mean error of the last 7 days around the lockdown of 16 March. Grey: deploy and leave it. Orange: retrain every month. Blue: retrain every month, plus the correction turned on by a person.*

What the table shows:

- **Regular retraining mainly keeps the forecast range reliable** (72% → 79%). The mean error drops only a little.
- **Retraining right after an alarm does not help.** At the time of the alarm there are only two days of lockdown data. Mixed with five years of earlier data, the model cannot learn the new pattern.
- **The emergency correction helps in a lockdown but hurts in normal times.** In 32 months it turned on automatically 5 times. Only the lockdown case got better (5.31% → 4.05%); the other 4 got worse. For example, after a sudden cold spell in April 2022 the weather recovered within days, but the correction was still based on the week before (1.55% → 2.95%).
- **So let a person decide.** An alarm only says that something is wrong, not why. The dashboard asks the person to think: is this a change that will last, or weather that will pass in a few days? There is no need to remember to turn the correction off; it switches off by itself once the model has recovered. The last row assumes a person turns it on only during the lockdown.

![Dashboard: tomorrow's forecast](docs/images/forecast.png)

*Tomorrow's forecast with its 80% range. The interface is in Chinese.*

## Architecture

```mermaid
flowchart LR
  subgraph daily["Every morning at 8:00"]
    A[Check data] --> B[Score yesterday's forecast] --> C{"CUSUM<br/>drifting?"}
    C -->|alarm or 1st of month| D[Retrain] --> E{"Exam<br/>no worse than old model?"}
    C -->|normal| G[Forecast tomorrow]
    E -->|pass| F[Switch to new model] --> G
    E -->|fail| G
  end
  F --> M[(MLflow<br/>model versions)]
  G --> S[(SQLite<br/>forecasts, errors, events)]
  M --> P[FastAPI service]
  S --> P & W[Streamlit dashboard]
  P --> R[Prometheus metrics]
  W -.->|a person decides on the emergency correction| S
```

| Part | Files |
|---|---|
| Data cleaning, features | `forecast/data.py`, `features.py` |
| Three models, rolling backtest | `forecast/models.py`, `backtest.py` |
| The daily routine | `forecast/pipeline.py` |
| Monitoring methods and their comparison | `forecast/monitor.py`, `experiments.py` |
| Model registry and rollback | `forecast/registry.py` |
| The 32-month simulation | `forecast/simulate.py` |
| API and dashboard | `forecast/api.py`, `dashboard/app.py` |
| Deployment | `Dockerfile`, `docker-compose.yml`, `deploy/k8s/` |

## Key decisions

**No peeking into the future.** At 8:00, when forecasting 15:00 tomorrow, 15:00 today has not happened yet, so it cannot be used. A test checks this: it changes all data after 8:00 to absurd values, and the features must not change at all.

**Forecast a range, not just one number.** "396 MW at 11:00 tomorrow, 80% sure it will be between 388 and 410" is more useful than a single number. The model is too confident about itself and its raw range is too narrow: it claimed 80%, but in 2019 only 62.9% of actual values fell inside. So the range is widened using the real errors of the last 8 weeks (conformal calibration), which gives 79.2%.

**A new model must pass an exam first.** If its error on the last 8 weeks is more than 1.05 times that of the old model, it does not go live. The model trained on 1 February 2020 failed.

**No training on bad data.** A model trained on wrong data learns wrong things. For example, if someone changes the unit from MW to kW, the routine records it and keeps using the old model.

**Each thread has its own database connection.** A load test found a few failures among thousands of requests, because all requests shared one SQLite connection. After the fix I added a test with many requests arriving at once.

**Running twice on the same day is safe.** A failed scheduled job is retried automatically, so every step overwrites by date and never adds twice. Testing found one bug: the CUSUM total was added twice on a retry. It now continues from the previous day's record.

**Changing the model needs no redeployment.** Every 30 seconds the API checks which version MLflow's `champion` points to and loads a new one. If something goes wrong, one command points it back to the old version.

## Traps in the data

- The file does not state a time zone. The morning peak moves by 1 hour between winter and summer, and compared with working hours the times should be UTC, which matches the darts documentation. Reading them as Swiss time would be wrong by 1 hour all winter and 2 hours in summer.
- The whole of 31 December 2017 is wrong. I found it by comparing with the median of the same hour in the weeks around it, and set it to missing instead of guessing a number.
- 2 January is not a public holiday. But when it falls on a working day, use is 17% to 21% lower than on the same weekday in the next three weeks, so it is treated as a holiday.
- On the days the clocks change, a day has 23 or 25 hours. Subtracting 24 hours would be off by 1 hour, so local clock time is used.

## Run it

You need Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m forecast.simulate --demo          # simulate the first half of 2020, about 2 minutes
streamlit run dashboard/app.py              # dashboard at http://localhost:8501
uvicorn forecast.api:app                    # API at http://localhost:8000/docs
```

Or with Docker: `docker compose up --build`, which also starts MLflow (http://localhost:5001).

Common commands:

```bash
python -m forecast.pipeline --next          # move forward one day
python -m forecast.pipeline --correct on    # turn on the emergency correction
python -m forecast.registry                 # list all model versions
python -m forecast.registry --use 3         # go back to version 3

python -m forecast.backtest                 # recompute part 1, about 6 minutes
python -m forecast.experiments              # part 2, about 6 minutes
python -m forecast.simulate                 # part 3, about 10 minutes
```

The data is included in `data/hourly.parquet` (1.3 MB). To rebuild it from the original files, run `python -m forecast.data`.

## Tests

```bash
pytest
```

36 tests. They check that the code is correct and also that the model is accurate: the error for spring 2019 must be below 2.4% and at least 30% lower than the baseline. If someone breaks a feature, these tests notice.

## Deploy to Kubernetes

```bash
kubectl apply -k deploy/k8s
```

- The API has 2 replicas and scales up to 6 when there are many requests
- `/ready` checks that a model exists. Until the first models are trained, the cluster sends no requests
- A scheduled job runs every morning at 8:00 (Swiss time)
- Updates cause no downtime. Measured: when updating under 20 requests per second, 12 of 1,501 requests failed at first; after making the old container wait 5 seconds before shutting down, none failed

GitHub Actions really deploys everything to a temporary Kubernetes cluster and requests one forecast.

## Limitations

- There is no weather forecast. Errors are larger during heat waves and sudden cold days.
- Forecast records live in SQLite, so all containers must run on one machine. For several machines, switch to Postgres and keep model files in S3.
- There was only one lockdown. "CUSUM found it in two days" is a real result, but it does not promise the next case will be as fast.
- The data is historical; each run moves forward one day. It is not live data.

## Data source

Electricity use and weather from [Open Data Zürich](https://data.stadt-zuerich.ch/), prepared by the [darts](https://github.com/unit8co/darts) project.
