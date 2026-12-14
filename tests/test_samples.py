"""Independent audit of the two committed, live-generated example briefs."""

from collections import Counter
from pathlib import Path
from statistics import median, quantiles

import pytest
from scout.analysis import Brief, markdown


@pytest.mark.parametrize("name", ["clear", "clarified"])
def test_published_sample(name):
    folder = Path(__file__).parents[1] / "samples" / name
    brief = Brief.model_validate_json(
        (folder / "brief.json").read_text(encoding="utf8")
    )
    assert (folder / "brief.md").read_text(encoding="utf8") == markdown(brief)
    rows = brief.evidence
    ids = {r.id: r for r in rows}
    notes = brief.run_notes
    assert (
        len(ids) == len({r.url for r in rows}) == len(rows) == notes.postings_analysed
    )
    assert all(r.url.startswith("https://jobs.ashbyhq.com/") for r in rows)
    assert bool(notes.clarifications) == (name == "clarified")
    assert 1 <= len(notes.searches) <= 3
    assert all(s.tool_choice == "model" for s in notes.searches)
    assert notes.searches[-1].cumulative == len(rows)
    assert all(
        i.postings == len(set(i.evidence)) and set(i.evidence) <= ids.keys()
        for i in brief.insights
    )
    values = [r.annual_midpoint for r in rows if r.annual_midpoint is not None]
    for row in rows:
        if row.annual_midpoint is not None:
            source = row.source_range
            assert source is not None and source.currency == notes.currency
            multiplier = {"1 YEAR": 1, "1 MONTH": 12, "1 HOUR": 2080}[source.period]
            assert (
                row.annual_midpoint
                == (source.minimum + source.maximum) / 2 * multiplier
            )
    if len(values) >= 3:
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        assert brief.recommendations.annual_band == (round(q1), round(q3))
        assert any(f"{round(median(values)):,}" in i.finding for i in brief.insights)
    else:
        assert brief.recommendations.annual_band is None
    skills = Counter(s for r in rows for s in set(r.skills))
    assert (
        brief.recommendations.skills
        == sorted(skills, key=lambda s: (-skills[s], s))[:5]
    )
