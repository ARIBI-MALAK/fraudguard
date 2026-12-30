"""Le guide du projet est servi par l'API et reste lisible sans Internet."""

from __future__ import annotations

import re

from tests.test_api import client, pipeline, repo  # noqa: F401 (fixtures pytest)


def test_guide_page_is_served(client):
    r = client.get("/guide")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Guide du projet FraudGuard" in r.text


def test_guide_loads_nothing_from_outside(client):
    page = client.get("/guide").text
    assert not re.search(r'(?:src="|url\()https?://', page)
    assert "@@" not in page


def test_guide_is_never_cached_and_has_a_way_back(client):
    r = client.get("/guide")
    assert r.headers["cache-control"] == "no-store"
    assert "Retour à l'application" in r.text


def test_guide_team_roles(client):
    page = client.get("/guide").text
    assert "<b>Aicha Benabdelhanine</b><span>Interface de l'application" in page
    assert "<b>Mohtada Yacour</b><span>API et base de données" in page
    for branch in ("malak", "oumaima", "aicha", "mohtada", "badr"):
        assert f"/tree/{branch}\"" in page
