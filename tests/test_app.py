import re

import pytest

from app import create_app
from ml.predict import get_bundle, predict_one, validate


def sample():
    return dict(get_bundle()["typical"])


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "test.db")
    app.config["TESTING"] = True
    return app.test_client()


def token(client, url):
    return re.search(r'name="csrf" value="(\w+)"', client.get(url).text).group(1)


def login(client):
    data = {"username": "tester", "password": "secret123"}
    client.post("/register", data={**data, "csrf": token(client, "/register")})
    client.post("/login", data={**data, "csrf": token(client, "/login")})


def test_prediction_is_a_percentage():
    clean, errors = validate(sample())
    assert not errors
    result = predict_one(clean)
    assert 0 <= result["probability"] <= 100
    assert result["level"] in {"Low", "Medium", "High"}


def test_bad_input_is_rejected():
    _, errors = validate({**sample(), "age": "abc", "housing": "castle"})
    assert len(errors) == 2


def test_login_is_required(client):
    assert client.get("/").status_code == 302


def test_form_without_csrf_token_is_refused(client):
    assert client.post("/register", data={"username": "x"}).status_code == 400


def test_full_flow(client):
    login(client)
    form = {**sample(), "applicant_name": "Asha", "csrf": token(client, "/")}
    assert "probability of default" in client.post("/", data=form).text
    assert "Asha" in client.get("/history").text
    assert "Asha" in client.get("/history.csv").text
    assert client.get("/dashboard").status_code == 200


def test_api(client):
    login(client)
    assert client.post("/api/predict", json=sample()).status_code == 200
    assert client.post("/api/predict", json={}).status_code == 400


def test_batch(client):
    login(client)
    csv_file = client.get("/sample.csv").data
    import io
    page = client.post("/batch", data={"csrf": token(client, "/batch"),
                                       "file": (io.BytesIO(csv_file), "s.csv")})
    assert "12 applicants scored" in page.text
