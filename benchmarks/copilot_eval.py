"""Opt-in benchmark against independent SQL reference answers from the local Parquet.

Run: python -m benchmarks.copilot_eval --limit 12
The real agent uses configured Groq/Redis credentials and consumes API quota.
No requests are sent by the offline tests.
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    start: str
    end: str
    group: str
    metric: str
    chart_type: str | None
    tool: str


def cases():
    result = []
    for year in range(2024, 2027):
        for month in range(1, 10 if year == 2026 else 13):
            start = date(year, month, 1).isoformat()
            end = date(year, month, calendar.monthrange(year, month)[1]).isoformat()
            label = f"{start} through {end} inclusive"
            for group, metric, chart_type, prompt in [
                ("hour", "trip_count", "line", "Generate a line chart of pickup trips by hour"),
                ("weekday", "trip_count", "bar", "Generate a bar chart of pickup trips by weekday"),
                ("borough", "fare_revenue", "bar", "Generate a bar chart of total pickup fare revenue by borough"),
                ("hour", "trip_count", None, "Give the exact total number of taxi pickups"),
            ]:
                tool = "generate_chart" if chart_type else "get_demand_analysis"
                result.append(Case(f"{year}-{month:02}-{group}-{metric}-{chart_type or 'total'}",
                                   f"{prompt} from {label}.", start, end, group, metric, chart_type, tool))
    return result


def reference(connection, dataset, case):
    # SQL expression selection is allowlisted; dates and file path are parameters.
    dimensions = {"hour": "pickup_hour_of_day", "weekday": "dayname(pickup_date)", "borough": "borough"}
    metrics = {"trip_count": "total_trips", "fare_revenue": "fare_sum"}
    dimension, metric = dimensions[case.group], metrics[case.metric]
    rows = connection.execute(
        f"""SELECT {dimension}, SUM({metric}) FROM read_parquet(?)
             WHERE location_role='pickup' AND pickup_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
             GROUP BY 1""", [str(dataset), case.start, case.end]
    ).fetchall()
    return {str(category if category is not None else "Unknown").strip(): float(value)
            for category, value in rows if value is not None}


def score(case, expected, response, calls):
    answer = response.get("answer", "")
    charts = response.get("charts", [])
    successful = [c for c in calls if c["name"] == case.tool and not c["result"].get("error")]
    tool_correct = bool(successful)
    filter_correct = False
    for call in successful:
        args = call["args"]
        filters = args.get("request", {}).get("filters", {}) if case.chart_type else args
        if filters.get("start_date") == case.start and filters.get("end_date") == case.end:
            filter_correct = True
    if case.chart_type:
        chart_correct = False
        for chart in charts:
            meta = chart.get("metadata", {})
            if (chart.get("chart_type"), meta.get("metric"), meta.get("group_by")) != (case.chart_type, case.metric, case.group):
                continue
            series = chart.get("series", [])
            if not series:
                continue
            try:
                actual = {str(row[chart["x_key"]]): float(row[series[0]["data_key"]]) for row in chart["data"]}
            except (KeyError, ValueError, TypeError):
                continue
            if expected and len(actual) == len(chart["data"]) and actual.keys() == expected.keys() and all(
                math.isclose(actual[k], expected[k], rel_tol=1e-9, abs_tol=.01) for k in expected
            ):
                chart_correct = True
        numeric_correct = chart_correct
    else:
        chart_correct = None
        total = int(sum(expected.values()))
        values = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w.])", answer)
        numeric_correct = bool(expected) and any(float(v.replace(",", "")) == total for v in values)
    return {"tool_correct":tool_correct, "filter_correct":filter_correct,
            "numeric_correct":numeric_correct, "chart_correct":chart_correct,
            "passed":tool_correct and filter_correct and numeric_correct and (case.chart_type is not None or not charts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--all", action="store_true", help="Run all 132 cases; consumes Groq quota.")
    parser.add_argument("--output", type=Path, default=Path("copilot-evaluation.json"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    import duckdb
    from src.ai.agent import MoveIQAgent
    from src.analytics.copilot_engine import HistoricalCopilotAnalytics

    dataset = HistoricalCopilotAnalytics.DEFAULT_DATASET
    agent = MoveIQAgent()
    connection = duckdb.connect()
    connection.execute("SET memory_limit='256MB'")
    connection.execute("SET threads=1")
    calls = []
    execute = agent._execute_tool
    def traced(name, arguments):
        result = execute(name, arguments)
        calls.append({"name":name, "args":arguments, "result":result})
        return result
    agent._execute_tool = traced
    records = []
    try:
        for case in cases()[:None if args.all else args.limit]:
            agent.reset()
            calls.clear()
            start = time.monotonic()
            try:
                expected = reference(connection, dataset, case)
                response = agent.ask(case.question)
                record = score(case, expected, response, calls)
                record.update(answer=response.get("answer"), tools=[c["name"] for c in calls])
            except Exception as error:
                record = {"passed": False, "error": str(error)}
            records.append({"case":case.id, "latency_seconds":round(time.monotonic()-start,3), **record})
            print(f"{case.id}: {'PASS' if record['passed'] else 'FAIL'}")
    finally:
        agent.close()
        connection.close()
    metrics = {}
    for name in ("tool_correct","filter_correct","numeric_correct","chart_correct","passed"):
        measured = [row[name] for row in records if row.get(name) is not None]
        metrics[name] = {"passed":sum(measured), "evaluated":len(measured),
                         "rate":sum(measured)/len(measured) if measured else None}
    report = {"case_count":len(records), "error_count":sum("error" in r for r in records), "metrics":metrics, "results":records}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
