from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from benchmarks.copilot_eval import cases, reference, score
from src.ai.tools import MoveIQToolbox
from src.analytics.chart_service import MoveIQChartService
from src.analytics.copilot_engine import HistoricalCopilotAnalytics
from src.analytics.historical_engine import HistoricalAnalytics
from src.api.main import create_app


@pytest.fixture
def dataset(tmp_path):
    # Tiny, explicitly artificial fixture. Both roles represent the same trips.
    rows = []
    for day, zone_id, borough, count, fare in [
        ("2026-05-31", 161, "Manhattan", 4, 40.25),
        ("2026-06-01", 161, "Manhattan", 10, 125.75),
        ("2026-06-01", 132, "Queens", 5, 90.50),
        ("2026-06-02", 132, "Queens", 12, 125.25),
    ]:
        for role in ("pickup", "dropoff"):
            rows.append(dict(
                pickup_date=pd.Timestamp(day).date(), pickup_hour=pd.Timestamp(day+" 06:00"),
                pickup_hour_of_day=6, location_role=role, location_id=zone_id,
                zone_name="Midtown Center" if zone_id==161 else "JFK Airport",
                borough=borough, total_trips=count, valid_fare_trips=count, fare_sum=fare,
                valid_distance_trips=count, distance_sum=count*3,
                valid_duration_trips=count, duration_seconds_sum=count*300,
            ))
    path = tmp_path/"fixture.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_dashboard_filters_and_previous_period(dataset):
    engine = HistoricalAnalytics(dataset)
    try:
        result = engine.get_dashboard(date(2026,6,1),date(2026,6,1))
        assert result["total_trips"] == 15  # not 30
        assert result["previous_trips"] == 4
        assert result["change_pct"] == 275
        assert [r["location_id"] for r in result["zones"]] == [161,132]
        filtered = engine.get_dashboard(date(2026,6,1),date(2026,6,2),borough="queens")
        assert filtered["total_trips"] == 17
        assert filtered["zone_count"] == 1
        assert filtered["change_pct"] is None  # comparison outside coverage
        assert engine.get_dashboard()["total_trips"] == 27
        with pytest.raises(ValueError):
            engine.get_dashboard(date(2025,1,1),date(2026,6,1))
    finally:
        engine.close()


def test_chart_weekdays_and_hourly_revenue_keep_cents(dataset):
    engine = HistoricalCopilotAnalytics(dataset)
    try:
        chart = MoveIQChartService(engine).build_chart({
            "metric":"fare_revenue","group_by":"hour","chart_type":"line",
            "filters":{"start_date":"2026-06-01","end_date":"2026-06-01","weekdays":[1]},
        })
        assert chart["data"] == [{"category":6,"value":216.25}]
        assert engine.get_filtered_demand(weekdays=["monday"],borough="queens")["trip_count"].sum() == 5
    finally:
        engine.close()


def test_api_dashboard_and_forecast_map(dataset):
    class Forecast:
        def forecast_zones(self, as_of=None):
            return pd.DataFrame([{"zone_id":161,"borough":"Manhattan","hours_ahead":1,
                                  "forecast_origin":pd.Timestamp("2026-06-01 00:00"),
                                  "target_timestamp":pd.Timestamp("2026-06-01 01:00"),
                                  "predicted_demand":4.5}])

    class Agent:
        def __init__(self):
            self.toolbox=MoveIQToolbox(HistoricalCopilotAnalytics(dataset), Forecast())
        def close(self):
            self.toolbox.close()

    with TestClient(create_app(Agent, lambda: HistoricalAnalytics(dataset))) as client:
        response=client.get("/api/v1/historical/dashboard",params={"start_date":"2026-06-01","end_date":"2026-06-01"})
        assert response.status_code==200
        assert response.json()["total_trips"]==15
        assert client.get("/api/v1/historical/dashboard",params={"start_date":"2026-06-02","end_date":"2026-06-01"}).status_code==400
        response=client.get("/api/v1/forecasts/map")
        assert response.status_code==200
        assert response.json()["data"][0]["zone_name"]=="Midtown Center"


def test_benchmark_checks_full_chart_not_just_tool_selection(dataset):
    import duckdb
    case=next(c for c in cases() if c.start=="2026-06-01" and c.chart_type=="line")
    with duckdb.connect() as connection:
        expected=reference(connection,dataset,case)
    filters={"start_date":case.start,"end_date":case.end}
    calls=[{"name":"generate_chart","args":{"request":{"filters":filters}},"result":{}}]
    chart={"chart_type":"line","metadata":{"metric":"trip_count","group_by":"hour"},
           "x_key":"category","series":[{"data_key":"value"}],"data":[{"category":6,"value":27}]}
    assert score(case,expected,{"answer":"Ready","charts":[chart]},calls)["passed"]
    chart["data"][0]["value"]=28
    assert not score(case,expected,{"answer":"Ready","charts":[chart]},calls)["passed"]
    assert len(cases())==132


def test_agent_chart_path_without_live_groq(dataset, monkeypatch):
    import json
    from types import SimpleNamespace as NS
    from src.ai.agent import MoveIQAgent
    from src.ai.context_budget import ContextBudget
    import src.ai.agent as agent_module

    request = {"metric":"fare_revenue","group_by":"borough","chart_type":"bar",
               "filters":{"start_date":"2026-06-01","end_date":"2026-06-02"}}
    class Message:
        tool_calls = [NS(id="chart", function=NS(name="generate_chart",
                       arguments=json.dumps({"request":request})))]
        def model_dump(self, **kwargs):
            return {"role":"assistant","tool_calls":[{"id":"chart","type":"function",
                      "function":{"name":"generate_chart","arguments":json.dumps({"request":request})}}]}
    class FakeGroq:
        def __init__(self, **kwargs):
            self.chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=Message())])))
        def close(self):
            pass
    class Budget:
        estimate_tokens=staticmethod(ContextBudget.estimate_tokens)
        trim_to_budget=staticmethod(ContextBudget.trim_to_budget)
        def reserve(self, *args):
            pass
    monkeypatch.setenv("GROQ_API_KEY","test-not-a-real-key")
    monkeypatch.setattr(agent_module, "Groq", FakeGroq)
    toolbox=MoveIQToolbox(HistoricalCopilotAnalytics(dataset), object())
    agent=MoveIQAgent(toolbox=toolbox, context_budget=Budget())
    try:
        output=agent.ask("Generate a bar chart of fare revenue by borough in June 2026")
        assert len(output["charts"])==1
        assert "Queens" in output["answer"]
        assert "215.75" in output["answer"]
        assert "busiest hour" not in output["answer"]
    finally:
        agent.close()
        toolbox.close()
