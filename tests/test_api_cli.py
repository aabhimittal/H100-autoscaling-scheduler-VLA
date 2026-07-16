import pytest

from h100sched import cli


# ---------------------------------------------------------------------- CLI
def test_cli_route_runs():
    rc = cli.main(["route", "--requests", "50", "--seed", "1"])
    assert rc == 0


def test_cli_bench_meets_sla():
    rc = cli.main(["bench", "--requests", "200", "--mock", "--sla", "10"])
    assert rc == 0


def test_cli_sim_runs():
    rc = cli.main(["sim", "--minutes", "5", "--seed", "2"])
    assert rc == 0


def test_cli_gen_triton(tmp_path):
    out = str(tmp_path / "mr")
    rc = cli.main(["gen-triton", "--out", out])
    assert rc == 0


# ---------------------------------------------------------------------- API
@pytest.fixture()
def client():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from h100sched.api.server import app

    return fastapi_testclient.TestClient(app)


def test_healthz(client):
    assert client.get("/healthz").json()["status"] == "ok"


def test_infer_endpoint(client):
    r = client.post("/v1/infer", json={"instruction": "pick up the red block", "num_objects": 2})
    body = r.json()
    assert r.status_code == 200
    assert len(body["action"]) == 7
    assert body["tier"]
    assert body["latency_ms"] > 0


def test_submit_job_and_cluster(client):
    r = client.post("/v1/jobs", json={"gpus": 4, "duration_s": 60, "priority": 1})
    assert r.status_code == 200
    assert r.json()["job_id"] > 0
    c = client.get("/v1/cluster").json()
    assert "gpu_utilization" in c


def test_job_too_big_rejected(client):
    r = client.post("/v1/jobs", json={"gpus": 999, "duration_s": 60})
    assert r.status_code == 422


def test_metrics_endpoint(client):
    text = client.get("/metrics").text
    assert "h100_gpu_utilization" in text
    assert "vla_router_requests_total" in text
