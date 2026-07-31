"""Run the blueprint's demo test set against a live Hugging Face Space.

    python deploy/verify_space.py https://<user>-<space>.hf.space

Checks the deployed API contract end to end: valid lookups, error codes, subgraph
schema, the reliability disclosure, and response latency. Exits non-zero if any
check fails, so it can gate a deployment.
"""

from __future__ import annotations

import sys
import time

import httpx

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    base = sys.argv[1].rstrip("/")
    client = httpx.Client(base_url=base, timeout=60.0, follow_redirects=True)

    print(f"Verifying {base}\n")

    print("== availability ==")
    try:
        health = client.get("/health")
        check("health endpoint", health.status_code == 200 and health.json()["status"] == "ok")
    except Exception as exc:  # noqa: BLE001
        check("health endpoint", False, str(exc))
        print("\nSpace unreachable - it may still be building.")
        return 1

    print("== metadata and honest disclosure ==")
    meta = client.get("/api/meta").json()
    check("serving model reported", bool(meta.get("serving_model")), meta.get("serving_model", ""))
    check("temporal split published", meta["temporal_split"]["test"] == [43, 49])
    perf = meta.get("measured_performance", {})
    check("test-window performance disclosed", "test_43_49" in perf,
          f"PR-AUC {perf.get('test_43_49', {}).get('pr_auc')}")
    check("validation flagged as biased",
          "selection" in perf.get("validation_35_42", {}).get("note", "").lower())

    print("== prediction contract ==")
    node = client.get("/api/predict/0").json()
    for field in ("node_id", "tx_id", "illicit_probability", "predicted_class",
                  "threshold", "ground_truth", "split", "reliability"):
        check(f"field '{field}' present", field in node)
    check("probability in range", 0.0 <= node["illicit_probability"] <= 1.0)
    check("class matches threshold",
          node["predicted_class"] == ("illicit" if node["illicit_probability"]
                                      >= node["threshold"] else "licit"))

    print("== lookup by txId ==")
    by_tx = client.get(f"/api/predict/{node['tx_id']}").json()
    check("txId resolves to same node", by_tx["node_id"] == node["node_id"])

    print("== error handling ==")
    check("unknown id -> 404", client.get("/api/predict/123456789012").status_code == 404)
    check("malformed id -> 422", client.get("/api/predict/not-an-int").status_code == 422)
    check("unknown model -> 422",
          client.get("/api/predict/0?model=nope").status_code == 422)

    print("== subgraph ==")
    sub = client.get("/api/subgraph/0").json()
    ids = {n["node_id"] for n in sub["nodes"]}
    check("exactly one centre", sum(1 for n in sub["nodes"] if n["is_center"]) == 1)
    check("edges reference included nodes",
          all(e["source"] in ids and e["target"] in ids for e in sub["edges"]))
    check("graph is capped for readability", len(sub["nodes"]) <= 60,
          f"{len(sub['nodes'])} nodes")

    print("== random high-risk + reliability warning ==")
    rnd = client.get("/api/random_high_risk").json()
    check("above threshold", rnd["illicit_probability"] >= rnd["threshold"])
    rel = rnd.get("reliability", {})
    check("carries a reliability verdict", bool(rel.get("level")), rel.get("level", ""))
    if rnd["split"] == "test":
        check("test-window score flagged low reliability", rel.get("level") == "low")

    print("== docs and UI ==")
    check("OpenAPI docs", client.get("/api/docs").status_code == 200)
    schema = client.get("/api/openapi.json").json()
    check("predict route documented", "/api/predict/{node_id}" in schema["paths"])
    check("Gradio UI serves", client.get("/").status_code == 200)

    print("== latency (20 lookups) ==")
    start = time.perf_counter()
    for i in range(20):
        client.get(f"/api/predict/{i}")
    avg_ms = (time.perf_counter() - start) / 20 * 1000
    check("average < 2000 ms over the network", avg_ms < 2000, f"{avg_ms:.0f} ms")

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
