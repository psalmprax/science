"""The UI shows what the measured discovery routes conclude, beside the template engine's verdict.

Until 2026-11-20 the UI called the template engines only. The main search path
is the default route since PREREG-MAIN-SEARCH; these tests pin that the
endpoints carry its reading, that return-like data gets the series route and
not the main path alone (audit M-16), and that an unchallenged law is never
shown as a confirmed one (audit M-14).
"""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from apedp_dyn.discovery_l2 import default_route
from apedp_dyn.ui import route_endpoint
from apedp_dyn.ui.server import app

client = TestClient(app, raise_server_exceptions=False)


def _kinetic(n: int = 240, seed: int = 0) -> tuple[dict[str, list[float]], list[float]]:
    rng = np.random.default_rng(seed)
    m, v = rng.uniform(0.5, 5.0, n), rng.uniform(1.0, 10.0, n)
    return {"m": m.tolist(), "v": v.tolist()}, (0.5 * m * v**2 + rng.normal(0.0, 0.05, n)).tolist()


def test_the_reading_runs_the_default_route_and_finds_the_law():
    columns, target = _kinetic()
    reading = route_endpoint.route_reading(columns, target)
    assert reading["route"] == default_route.DEFAULT_ROUTE == "refined"
    assert reading["action"] in ("confirmed", "equivalent_class", "unchallenged")
    assert "m*v**2" in reading["law_as_confirmed"]
    assert reading["search_stage"].startswith("off")
    assert reading["complete"] is False          # PySR did not run: a partial reading, and the record says so
    assert reading["evidence"].endswith("RESULT-REFINED-SEARCH-2026-11.md")
    earlier = route_endpoint.route_reading(columns, target, route_name="main_search")
    assert earlier["route"] == "main_search" and earlier["evidence"].endswith("RESULT-MAIN-SEARCH-2026-11.md")


def test_a_law_found_without_the_search_stage_is_tentative_and_not_reported():
    """Without PySR the refined path's only rivals are the first pass and the polynomial library (and M-14)."""
    columns, target = _kinetic()
    reading = route_endpoint.route_reading(columns, target)
    assert reading["reported"] is False and reading["tentative"] is True
    assert reading["tentative_reason"] in (default_route.NO_SEARCH_STAGE, default_route.NOTHING_CHALLENGED)
    earlier = route_endpoint.route_reading(columns, target, route_name="main_search")
    assert earlier["tentative"] == (earlier["action"] == "unchallenged")
    assert not (earlier["reported"] and earlier["tentative"])


def test_the_second_version_of_the_last_checks_is_in_force(monkeypatch):
    """In force since 2026-11-23 (RESULT-VOUCHING-V2); ``=off`` turns the checks off, ``=first``/``=on`` the first version."""
    from pathlib import Path

    from apedp_dyn.discovery_l2 import vouched_route_v2, vouching, vouching_v2

    monkeypatch.delenv(vouched_route_v2.ENVIRONMENT_VARIABLE, raising=False)

    def as_if_reported(*args, **kwargs):
        out = real(*args, **kwargs)
        out.update({"law": out["law_as_confirmed"], "reported": True, "tentative_law": None, "tentative_reason": None})
        return out

    real = default_route.discover_law
    monkeypatch.setattr(default_route, "discover_law", as_if_reported)
    monkeypatch.setattr(vouching_v2, "vouch", lambda law, *a, **k: vouching_v2.Vouched(None, "every candidate failed a test of its residuals"))
    monkeypatch.setattr(vouching, "vouch", lambda law, *a, **k: vouching.Vouched(None, "every candidate left structure in its residuals"))
    columns, target = _kinetic()
    # by default the second version runs, and a law it does not vouch for is shown as tentative, with the reason
    withheld = route_endpoint.route_reading(columns, target)
    assert withheld["vouching"]["applied"] is True and withheld["vouching"]["version"] == "second"
    assert withheld["reported"] is False and withheld["law"] is None
    assert withheld["tentative_reason"] == "not vouched for: every candidate failed a test of its residuals"
    assert "m*v**2" in withheld["law_as_confirmed"]
    block = route_endpoint.status_block()["last_step"]
    assert block["in_force"] is True and block["version"] == "second" and "2026-11-23" in block["decision"]
    assert block["switch"] == "APEDP_TABLE_VOUCHING=off" and block["first_version"] == "APEDP_TABLE_VOUCHING=first"
    assert block["measured"].startswith("Cost first") and (Path(__file__).resolve().parents[1] / block["cost"]).is_file()
    assert block["claim"] == vouched_route_v2.CLAIM and "refuses nothing" in block["measured_range"]
    assert withheld["claim"] is None and withheld["measured_range"]["state"] in ("inside", "edge", "outside", "unknown")
    # switched off, the route's law is reported as it is, and the record says why
    monkeypatch.setenv(vouched_route_v2.ENVIRONMENT_VARIABLE, "off")
    plain = route_endpoint.route_reading(columns, target)
    assert plain["reported"] is True and "m*v**2" in plain["law"] and plain["claim"] == vouched_route_v2.CLAIM
    assert plain["vouching"]["in_force"] is False and plain["vouching"]["applied"] is False
    assert route_endpoint.status_block()["last_step"]["in_force"] is False
    # "on", which asked for the first version while it was on request only, still does
    monkeypatch.setenv(vouched_route_v2.ENVIRONMENT_VARIABLE, "on")
    first = route_endpoint.route_reading(columns, target)
    assert first["vouching"]["version"] == "first" and first["vouching"]["applied"] is True
    assert first["tentative_reason"] == "not vouched for: every candidate left structure in its residuals"


def test_bad_data_gives_a_record_with_the_reason_and_no_law():
    for columns, target in (({"x": [1.0, 2.0, 3.0]}, [1.0, 2.0, 3.0]),          # too few rows
                            ({"x": [1.0] * 40}, [1.0] * 39),                     # misaligned
                            ({}, [1.0] * 40)):                                   # no inputs
        reading = route_endpoint.route_reading(columns, target)
        assert reading["action"] == "not_run" and reading["law"] is None and reading["reported"] is False
        assert reading["error"]


def test_the_series_reading_reports_nothing_in_pure_noise():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((600, 3))
    reading = route_endpoint.series_reading({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2]}, rng.standard_normal(600))
    assert reading["route"] == "series_route"
    assert reading["reported"] is False and reading["law"] is None
    assert reading["evidence"].endswith("RESULT-MARKET-PLANTED-2026-11.md")


def test_the_series_reading_reports_a_law_that_forecasts_the_later_rows():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(900)
    reading = route_endpoint.series_reading({"x": x}, 0.5 * x + rng.standard_normal(900))
    assert reading["action"] == "predictive_law" and reading["reported"] is True
    assert reading["forecast_test"]["passed"] is True
    assert reading["rows_development"] == 540 and reading["rows_later"] == 360


def test_the_status_page_names_the_default_route_and_the_retired_engines():
    r = client.get("/api/status")
    assert r.status_code == 200, r.text[:200]
    discovery = r.json()["discovery"]
    assert discovery["default_route"] == "refined"
    assert discovery["routes"][0]["name"] == "refined"
    assert {entry["name"] for entry in discovery["routes"]} >= {"refined", "main_search", "ode", "series_route", "l2"}
    assert "gagp" in discovery["retired_engines"]
    for entry in discovery["routes"]:
        assert entry["evidence"].startswith("preregistration/RESULT-")
    assert "/api/discover/route" in r.json()["api_endpoints"]


def test_the_physics_endpoint_carries_the_route_reading():
    r = client.post("/api/discover/physics", json={"system": "kinetic", "noise": 0.01, "multiterm": False})
    assert r.status_code == 200, r.text[:200]
    reading = r.json()["route_reading"]
    assert reading["route"] == "refined" and reading["action"] != "not_run", reading
    assert "m*v**2" in (reading["law_as_confirmed"] or "")
    assert reading["reported"] is False          # no PySR in this request: shown as tentative


def test_the_route_endpoint_takes_a_table_of_the_callers_own():
    columns, target = _kinetic()
    r = client.post("/api/discover/route", json={"columns": columns, "target": target})
    assert r.status_code == 200, r.text[:200]
    assert "m*v**2" in r.json()["law_as_confirmed"]
    ordered = client.post("/api/discover/route", json={"columns": columns, "target": target, "time_ordered": True})
    assert ordered.status_code == 200 and ordered.json()["route"] == "series_route"


def test_the_route_endpoint_refuses_a_bad_body_without_raising():
    for body in ({}, {"columns": {"x": [1, 2]}}, {"columns": [1, 2], "target": [1, 2]},
                 {"columns": {f"x{i}": [1.0] for i in range(13)}, "target": [1.0]}):
        r = client.post("/api/discover/route", json=body)
        assert r.status_code == 200, r.text[:200]
        assert r.json()["action"] == "not_run" and r.json()["error"]


def test_a_search_budget_without_pysr_is_reported_and_does_not_fail(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pysr(name, *args, **kwargs):
        if name == "pysr" or name.startswith("pysr."):
            raise ImportError("no PySR here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pysr)
    columns, target = _kinetic()
    reading = route_endpoint.route_reading(columns, target, search_seconds=5.0)
    assert reading["search_stage"].startswith("unavailable") and reading["complete"] is False
    assert "m*v**2" in reading["law_as_confirmed"]


def test_the_search_budget_is_bounded():
    assert route_endpoint._search_budget(1e9) == route_endpoint.MAX_SEARCH_SECONDS
    assert route_endpoint._search_budget(-5.0) == 0.0
    assert route_endpoint._search_budget(None) == 0.0


def test_the_status_says_which_endpoints_still_run_the_template_engine_alone():
    endpoints = route_endpoint.status_block()["endpoints"]
    assert "template engine and referee only" in endpoints["/api/discover/registry"]
    assert "route_reading" in endpoints["/api/discover/physics"]


def test_the_page_renders_the_reading_without_parsing_it_as_html():
    page = client.get("/").text
    start = page.index("function renderRouteReading")
    body = page[start:page.index("function renderSandboxResults")]
    assert "innerHTML" not in body
    assert "renderRouteReading('promoted-equation-box', data.route_reading)" in page
    assert "renderRouteReading('market-equation-box', data.series_reading)" in page
    assert 'id="search-stage-toggle"' in page and 'id="discovery-status-strip"' in page
    strip = page[page.index("async function loadDiscoveryStatus"):page.index("loadDiscoveryStatus();")]
    assert "innerHTML" not in strip


def test_the_market_endpoint_carries_the_series_reading_beside_the_template_verdict():
    r = client.post("/api/discover/market", json={"asset": "nasdaq100", "window_id": "W3_COVID"})
    assert r.status_code == 200, r.text[:200]
    body = r.json()
    reading = body["series_reading"]
    assert reading["route"] == "series_route" and reading["action"] != "not_run", reading
    assert reading["rows_development"] + reading["rows_later"] > 100
    # a law is shown as reported only if it passed the forecast test on the later rows
    assert reading["reported"] == bool(reading["forecast_test"]["passed"])
    assert "epistemic_verdict" in body and "competition" in body          # what the endpoint returned before is still there


def test_the_server_file_did_not_grow_past_its_ceiling():
    """The endpoint lives in route_endpoint.py because ui/server.py is at its size ceiling."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ceiling = json.loads((root / "benchmarks" / "exception_hygiene_baseline.json").read_text())["size_budget"]["apedp_dyn/ui/server.py"]
    assert len((root / "apedp_dyn" / "ui" / "server.py").read_text(encoding="utf-8").splitlines()) <= ceiling


def test_a_report_is_labelled_a_screened_predictive_equation_with_its_track_record() -> None:
    """The owner's decision of 2026-12-01 (docs/DECISION_MEMORY.md, D-13): never "the law" on one table, and always the
    three kinds of report the route in force gives, as its committed record says."""
    import json
    from collections import Counter
    from pathlib import Path

    from apedp_dyn.ui import route_endpoint as ep

    record = json.loads((Path(__file__).resolve().parents[1] / ep.TRACK_RECORD_SOURCE).read_text(encoding="utf-8"))
    for noise, key in ((0.0, "noise 0"), (0.01, "noise 1 %")):
        rows = [r for r in record["rows"] if r["noise"] == noise]
        kinds = Counter(r["outcomes"]["in_force"] for r in rows)
        assert ep.TRACK_RECORD[key] == {"tables": len(rows), "reported": len(rows) - kinds["nothing"],
                                        "the law": kinds["the law"],
                                        "accurate, not the law": kinds["accurate beyond its table"],
                                        "wrong": kinds["wrong"]}
    out = ep.route_reading({"x": [1.0, 2.0]}, [1.0, 2.0])
    assert out["reported"] is False and out["label"] is None
    assert out["track_record"]["noise 1 %"]["wrong"] == 24 and out["track_record"]["source"] == ep.TRACK_RECORD_SOURCE
    assert ep.LABEL == "screened predictive equation" and "law" not in ep.LABEL


def test_asked_for_the_reading_names_a_row_to_measure_and_the_readings_decide(monkeypatch) -> None:
    """The owner's decision of 2026-12-05: an opt-in mode that asks for measurements beyond the table
    (``discovery_l2/ask_mode.py``). The reading itself is unchanged; a check is added and settled reading by reading."""
    from apedp_dyn.discovery_l2 import ask_mode, vouched_route_v2

    def as_if_reported(*args, **kwargs):
        out = real(*args, **kwargs)
        out.update({"law": out["law_as_confirmed"], "reported": True, "tentative_law": None, "tentative_reason": None})
        return out

    columns, target = _kinetic()
    plain = route_endpoint.route_reading(columns, target)
    assert "confirmation" not in plain                                    # not asked for: the reading is what it was
    quiet = route_endpoint.route_reading(columns, target, ask=True)       # no search stage: nothing is reported
    assert quiet["reported"] is False and quiet["confirmation"]["status"] == "no report" and quiet["confirmation"]["id"] is None
    assert {k: v for k, v in quiet.items() if k not in ("confirmation", "seconds")} == {k: v for k, v in plain.items() if k != "seconds"}

    real = default_route.discover_law
    monkeypatch.setattr(default_route, "discover_law", as_if_reported)
    monkeypatch.setenv(vouched_route_v2.ENVIRONMENT_VARIABLE, "off")
    r = client.post("/api/discover/route", json={"columns": columns, "target": target, "ask": True})
    assert r.status_code == 200, r.text[:200]
    reading = r.json()
    assert reading["reported"] is True and reading["label"] == route_endpoint.LABEL
    check = reading["confirmation"]
    assert check["status"] == "ask" and check["id"] and set(check["ask"]["row"]) == {"m", "v"}
    assert not (0.5 <= check["ask"]["row"]["m"] <= 5.0 and 1.0 <= check["ask"]["row"]["v"] <= 10.0)      # beyond the table
    readings = []
    for _ in range(ask_mode.MEASUREMENTS + 1):
        if check["status"] != "ask":
            break
        row = check["ask"]["row"]
        readings.append({"row": row, "value": 0.5 * row["m"] * row["v"] ** 2})          # the caller runs the experiment
        answer = client.post("/api/discover/confirm", json={"id": check["id"], "measurements": readings})
        assert answer.status_code == 200, answer.text[:200]
        check = answer.json()
    assert check["status"] == "confirmed" and check["label"] == ask_mode.LABEL and "m*v**2" in check["law"]
    assert len(readings) == ask_mode.MEASUREMENTS and check["track_record"]["source"] == ask_mode.RECORD
    # a reading that contradicts the report refutes it, and nothing takes its place
    off = [{"row": readings[0]["row"], "value": 2.0 * readings[0]["value"]}]
    refuted = route_endpoint.confirm_request({"id": check["id"], "measurements": off})
    assert refuted["status"] == "refuted" and refuted["law"] is None and refuted["label"] is None
    # what cannot be answered says why and raises nothing
    for body in ({"id": "no such check", "measurements": []}, {"measurements": []}, {"id": check["id"], "measurements": "x"},
                 {"id": check["id"], "measurements": [{}] * 3}, {"id": check["id"], "measurements": [{"row": {"m": 1.0, "v": 1.0}, "value": 1.0}]},
                 {"id": check["id"], "measurements": [{"row": readings[0]["row"], "value": "many"}]}):
        answer = client.post("/api/discover/confirm", json=body)
        assert answer.status_code == 200 and answer.json()["status"] == "not available" and answer.json()["error"], body
    # only the plain value true asks: anything else leaves the reading as it was
    assert "confirmation" not in client.post("/api/discover/route", json={"columns": columns, "target": target, "ask": "yes"}).json()
