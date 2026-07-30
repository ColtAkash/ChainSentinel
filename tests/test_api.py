"""API contract tests (blueprint Step 17 - API)."""

from __future__ import annotations

import pytest


def test_meta_reports_split_and_threshold(api_client):
    response = api_client.get("/api/meta")
    assert response.status_code == 200
    body = response.json()
    assert body["temporal_split"]["train"] == [1, 34]
    assert body["temporal_split"]["val"] == [35, 42]
    assert body["temporal_split"]["test"] == [43, 49]
    assert 0.0 <= body["threshold"] <= 1.0
    assert body["serving_model"] in body["available_models"]


def test_predict_valid_node_returns_expected_schema(api_client):
    response = api_client.get("/api/predict/0")
    assert response.status_code == 200
    body = response.json()
    for field in (
        "node_id", "tx_id", "illicit_probability", "predicted_class",
        "threshold", "ground_truth", "time_step", "split",
    ):
        assert field in body, f"missing field {field}"
    assert 0.0 <= body["illicit_probability"] <= 1.0
    assert body["predicted_class"] in {"illicit", "licit"}
    assert body["ground_truth"] in {"illicit", "licit", "unknown"}


def test_predicted_class_is_consistent_with_threshold(api_client):
    body = api_client.get("/api/predict/0").json()
    expected = "illicit" if body["illicit_probability"] >= body["threshold"] else "licit"
    assert body["predicted_class"] == expected


def test_predict_accepts_a_real_tx_id(api_client):
    node = api_client.get("/api/predict/0").json()
    by_tx = api_client.get(f"/api/predict/{node['tx_id']}")
    assert by_tx.status_code == 200
    assert by_tx.json()["node_id"] == node["node_id"]


def test_predict_unknown_node_returns_404(api_client):
    response = api_client.get("/api/predict/999999999999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_predict_malformed_node_returns_422(api_client):
    assert api_client.get("/api/predict/not-a-number").status_code == 422
    assert api_client.get("/api/predict/1.5").status_code == 422


def test_predict_unknown_model_returns_422(api_client):
    response = api_client.get("/api/predict/0?model=does_not_exist")
    assert response.status_code == 422


def test_subgraph_schema_and_centre(api_client):
    response = api_client.get("/api/subgraph/0")
    assert response.status_code == 200
    body = response.json()
    assert {"node_id", "nodes", "edges", "statistics", "num_hops"} <= set(body)

    centres = [n for n in body["nodes"] if n["is_center"]]
    assert len(centres) == 1
    assert centres[0]["node_id"] == body["node_id"]

    for node in body["nodes"]:
        assert {"node_id", "tx_id", "illicit_probability", "predicted_class",
                "ground_truth", "hop"} <= set(node)
        assert 0 <= node["hop"] <= body["num_hops"]


def test_subgraph_edges_reference_included_nodes(api_client):
    body = api_client.get("/api/subgraph/0").json()
    ids = {n["node_id"] for n in body["nodes"]}
    for edge in body["edges"]:
        assert edge["source"] in ids
        assert edge["target"] in ids


def test_subgraph_respects_max_nodes(api_client):
    body = api_client.get("/api/subgraph/0?max_nodes=10").json()
    assert len(body["nodes"]) <= 10


def test_subgraph_rejects_out_of_range_parameters(api_client):
    assert api_client.get("/api/subgraph/0?num_hops=9").status_code == 422
    assert api_client.get("/api/subgraph/0?max_nodes=1").status_code == 422


def test_subgraph_unknown_node_returns_404(api_client):
    assert api_client.get("/api/subgraph/999999999999").status_code == 404


def test_random_high_risk_is_above_threshold(api_client):
    response = api_client.get("/api/random_high_risk")
    assert response.status_code == 200
    body = response.json()
    assert body["illicit_probability"] >= body["threshold"]
    assert body["predicted_class"] == "illicit"


def test_openapi_docs_are_served(api_client):
    assert api_client.get("/api/docs").status_code == 200
    schema = api_client.get("/api/openapi.json").json()
    assert "/api/predict/{node_id}" in schema["paths"]
    assert "/api/subgraph/{node_id}" in schema["paths"]


def test_health_endpoint(api_client):
    assert api_client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("node_id", [0, 1, 100, 50000])
def test_predict_is_stable_across_repeated_calls(api_client, node_id):
    first = api_client.get(f"/api/predict/{node_id}").json()
    second = api_client.get(f"/api/predict/{node_id}").json()
    assert first == second
