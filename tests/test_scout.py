from types import SimpleNamespace

import pytest
from langgraph.types import Command
from scout import graph, source
from scout.analysis import Brief, Extraction, Finding, extract, markdown
from scout.web import create_app


class Model:
    def bind_tools(self, tools):
        return SimpleNamespace(
            invoke=lambda prompt: SimpleNamespace(
                tool_calls=[
                    {
                        "name": tools[0].name,
                        "args": {"title_variant": "Software Engineer"},
                    }
                ]
            )
        )

    def with_structured_output(self, schema, method):
        def invoke(prompt):
            import json

            rows = json.loads(prompt.split("\n", 1)[1])
            return Extraction(
                postings=[
                    Finding(index=i, skills=["Postgres", "fictional skill"])
                    for i, _ in rows
                ]
            )

        return SimpleNamespace(invoke=invoke)


def row(i, title="Software Engineer"):
    return {
        "url": f"https://example.org/{i}",
        "title": title,
        "company": "example",
        "published": "2026-12-10",
        "location": "San Francisco",
        "excerpt": "Postgres and PostgreSQL, Python.",
        "disclosed": True,
        "annual_midpoint": 100000 + i,
    }


def run(flow, role="Software Engineer", loc="San Francisco", thread="t"):
    cfg = {"configurable": {"thread_id": thread}}
    state = graph.initial(role, loc)
    state["as_of"] = "2026-12-13"
    return flow.invoke(state, cfg), cfg


def test_resume_keeps_thread_and_reasks(monkeypatch):
    calls = []

    def lookup(*args):
        calls.append(args)
        return [], []

    monkeypatch.setattr(source, "search", lookup)
    flow = graph.build(Model())
    r, cfg = run(flow, "Engineer", "Texas")
    assert set(r["__interrupt__"][0].value) == {"role", "location"} and not calls
    r = flow.invoke(Command(resume={"role": "unsure", "location": "all of Texas"}), cfg)
    assert set(r["__interrupt__"][0].value) == {"role"} and not calls
    r = flow.invoke(Command(resume={"role": "Software Engineer"}), cfg)
    assert len(r["history"]) == 3 and len(calls) == 3
    assert [a[2] for a in calls] == [90, 180, 365] and all(
        a[1] == "Texas" for a in calls
    )
    assert r["brief"]["run_notes"]["postings_analysed"] == 0


def test_clear_and_large_sample(monkeypatch):
    jobs = [row(i) for i in range(211)]
    monkeypatch.setattr(source, "search", lambda *args: (jobs + [jobs[0]], []))
    r, _ = run(graph.build(Model()))
    b = Brief.model_validate(r["brief"])
    assert len(r["searches"]) == 1 and not r["history"]
    assert len(b.evidence) == 211 and len({e.id for e in b.evidence}) == 211
    assert b.recommendations.annual_band == (100052, 100158)
    assert b.recommendations.skills == ["PostgreSQL", "Python"]
    assert (
        sum(i.postings for i in b.insights if i.finding.startswith("PostgreSQL")) == 211
    )
    assert all(i.postings == len(i.evidence) for i in b.insights)
    assert "https://example.org/0" in markdown(b)


@pytest.mark.parametrize(
    "interval,currency,lo,hi,mid",
    [
        ("1 HOUR", "USD", 10, 20, 31200),
        ("1 YEAR", "EUR", 10, 20, None),
        ("1 YEAR", "USD", 100, 10, None),
        ("1 MONTH", "USD", 1000, 2000, 18000),
        ("1 YEAR", "USD", None, 20, None),
        ("unknown", "USD", 1, 2, None),
    ],
)
def test_pay(interval, currency, lo, hi, mid):
    comp = {
        "compensationType": "Salary",
        "interval": interval,
        "currencyCode": currency,
        "minValue": lo,
        "maxValue": hi,
    }
    assert source.pay({"compensation": {"summaryComponents": [comp]}}, "USD")[:2] == (
        True,
        mid,
    )
    assert source.pay({}, "USD") == (False, None, None)


def test_partial_board_failure_and_filters(monkeypatch):
    from requests import Timeout
    from datetime import date

    def board(name, day):
        if name == "ashby":
            raise Timeout()
        j = {
            "isListed": True,
            "title": "Senior Software Engineer",
            "location": "Seattle",
            "workplaceType": "Hybrid",
            "secondaryLocations": [{"location": "San Francisco"}],
            "jobUrl": "https://example.org/job",
            "publishedAt": "2026-12-01",
        }
        return [
            j,
            {**j, "isListed": False, "jobUrl": "other"},
            {**j, "publishedAt": "wrong", "jobUrl": "bad"},
            {**j, "location": "York", "secondaryLocations": [], "jobUrl": "elsewhere"},
        ]

    monkeypatch.setattr(source, "board", board)
    rows, errors = source.search(
        ["Software Engineer"], "SF", 90, "USD", "2026-12-13", "Senior", "Hybrid"
    )
    assert len(rows) == 1 and len(errors) == 1 and "Timeout" in errors[0]


def test_invalid_model_fallback(monkeypatch):
    monkeypatch.setattr(source, "search", lambda *args: ([row(0)], []))
    r, _ = run(graph.build(object()))
    assert r["brief"]["recommendations"]["annual_band"] is None
    assert len(r["rows"]) == 1 and len(r["searches"]) == 3
    assert any("vocabulary fallback" in w for w in r["warnings"])


def test_browser_session_and_exports(monkeypatch):
    monkeypatch.setattr(source, "search", lambda *args: ([row(0)], []))
    client = create_app(graph.build(Model())).test_client()
    assert client.get("/download/json").status_code == 404
    r = client.post(
        "/",
        data={"role": "Engineer", "location": "San Francisco"},
        follow_redirects=True,
    )
    assert b"Refine the search" in r.data
    r = client.post(
        "/",
        data={"action": "resume", "role": "Software Engineer"},
        follow_redirects=True,
    )
    assert b"Market snapshot" in r.data
    assert client.get("/download/json").json["run_notes"]["postings_analysed"] == 1
    assert "attachment" in client.get("/download/md").headers["Content-Disposition"]
    client.post("/reset")
    assert client.get("/download/md").status_code == 404


def test_prose_pay_requires_currency_and_period():
    text = "For roles based in New York, the estimated base salary range for this role is $100,000 - $140,000 per year."
    disclosed, midpoint, raw = source.pay({"descriptionPlain": text}, "USD")
    assert disclosed and midpoint == 120000 and raw.minimum == 100000
    for variant in [text.replace("per year", ""), text.replace("New York", "Sydney")]:
        assert source.pay({"descriptionPlain": variant}, "USD") == (True, None, None)


def test_independent_paused_threads(monkeypatch):
    monkeypatch.setattr(source, "search", lambda *args: ([row(0)], []))
    flow = graph.build(Model())
    first, a = run(flow, "Engineer", "New York", "first")
    second, b = run(flow, "Analyst", "Texas", "second")
    assert "location" not in first["__interrupt__"][0].value
    assert "location" in second["__interrupt__"][0].value
    done = flow.invoke(Command(resume={"role": "Software Engineer"}), a)
    assert done["brief"]["run_notes"]["original_request"]["location"] == "New York"
    paused = flow.get_state(b)
    assert paused.next == ("clarify",) and paused.values["history"] == []
