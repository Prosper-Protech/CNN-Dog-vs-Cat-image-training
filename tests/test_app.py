"""
Unit Tests for Flask Server and REST API Endpoints.
"""

import pytest
import io
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Dog vs Cat Classifier" in response.data


def test_health_api(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data["status"] == "healthy"
    assert "version" in json_data


def test_stats_api(client):
    response = client.get("/api/v1/stats")
    assert response.status_code == 200
    json_data = response.get_json()
    assert "dataset_statistics" in json_data


def test_predict_endpoint_no_file(client):
    response = client.post("/predict")
    assert response.status_code == 400
    assert b"No file" in response.data
