"""API tests. Run from backend/:  pytest -q   (uses the mock engine, no GPU needed)."""
import io
import os
import tempfile
import time

os.environ["T2I_MOCK"] = "1"
os.environ["T2I_OUTPUT_DIR"] = tempfile.mkdtemp(prefix="t2i-test-")

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def wait_for(client, job_id, states=("done", "failed", "cancelled"), timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in states:
            return job
        time.sleep(0.05)
    raise AssertionError("job timed out")


def test_health(client):
    d = client.get("/api/health").json()
    assert d["mock"] is True
    assert d["limits"]["max_side"] == 768


def test_txt2img_flow_and_gallery(client):
    r = client.post("/api/generate", json={"prompt": "a neon city", "steps": 8, "num_images": 2, "seed": 100})
    assert r.status_code == 200
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "done"
    assert [i["seed"] for i in job["images"]] == [100, 101]
    assert client.get(job["images"][0]["url"]).status_code == 200
    img = Image.open(io.BytesIO(client.get(job["images"][0]["url"]).content))
    assert img.size == (512, 512) and "parameters" in img.text
    items = client.get("/api/gallery").json()["items"]
    assert any(i["id"] == job["images"][0]["id"] for i in items)
    assert client.delete(f"/api/gallery/{job['images'][0]['id']}").status_code == 200
    assert client.get(job["images"][0]["url"]).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "   "},
        {"prompt": "x", "width": 1000},
        {"prompt": "x", "width": 500},
        {"prompt": "x", "width": 768, "height": 768, "num_images": 3},
        {"prompt": "x", "steps": 500},
    ],
)
def test_validation(client, body):
    r = client.post("/api/generate", json=body)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_img2img_resizes_input(client):
    buf = io.BytesIO()
    Image.new("RGB", (1600, 900), (200, 80, 40)).save(buf, "PNG")
    r = client.post(
        "/api/img2img",
        files={"image": ("in.png", buf.getvalue(), "image/png")},
        data={"prompt": "oil painting", "steps": 20, "strength": 0.5},
    )
    assert r.status_code == 200, r.text
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "done"
    assert job["total_steps"] == 10  # steps * strength
    assert max(job["images"][0]["width"], job["images"][0]["height"]) <= 768


def test_img2img_rejects_non_image(client):
    r = client.post("/api/img2img", files={"image": ("x.png", b"not an image", "image/png")}, data={"prompt": "x"})
    assert r.status_code == 400


def test_cancel_running_and_queued(client):
    a = client.post("/api/generate", json={"prompt": "slow", "steps": 60}).json()["id"]
    b = client.post("/api/generate", json={"prompt": "queued", "steps": 60}).json()["id"]
    time.sleep(0.3)
    assert client.post(f"/api/jobs/{b}/cancel").json()["status"] == "cancelled"
    client.post(f"/api/jobs/{a}/cancel")
    assert wait_for(client, a)["status"] == "cancelled"


def test_unknown_job_and_delete_guard(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.delete("/api/gallery/..%2Fetc%2Fpasswd").status_code in (404, 405)
    assert client.delete("/api/gallery/not-a-real-id").status_code == 404
