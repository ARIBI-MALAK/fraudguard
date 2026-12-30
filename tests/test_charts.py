"""Les graphiques du tableau de bord gardent les bons chiffres."""

from __future__ import annotations

from app.components.charts import activity_chart, decisions_bar, risk_levels_horizontal, score_distribution, verdict_donut


def test_dashboard_charts_show_the_given_numbers():
    assert list(verdict_donut(16, 14).data[0].values) == [16, 14]
    assert list(decisions_bar({"PENDING_REVIEW": 12, "CONFIRMED_FRAUD": 1, "FALSE_POSITIVE": 1, "NOT_REQUIRED": 16}).data[0].x) == [12, 1, 1, 16]
    assert list(risk_levels_horizontal({"LOW": 15, "MEDIUM": 1, "HIGH": 1, "CRITICAL": 13}).data[0].x) == [15, 1, 1, 13]
    points = [{"bucket_start": "2026-12-30T09:00:00+00:00", "total": 30, "normal": 16, "suspicious": 14}]
    assert [list(bar.y) for bar in activity_chart(points).data] == [[16], [14]]
    bins = [{"bin_start": 0, "bin_end": 5, "count": 14}, {"bin_start": 95, "bin_end": 100, "count": 13}]
    assert list(score_distribution(bins).data[0].y) == [14, 13]


def test_charts_accept_empty_data():
    activity_chart([])
    decisions_bar({})
    verdict_donut(0, 0)
