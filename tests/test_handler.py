import json

import pytest

import handler

SAMPLES = json.load(open("tests/samples.json"))


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setattr(handler, "_api_key", lambda: "test-key")


def make_event(body, key="test-key"):
    headers = {"x-api-key": key} if key else {}
    raw = body if isinstance(body, str) else json.dumps(body)
    return {"headers": headers, "body": raw, "isBase64Encoded": False}


def call(body, key="test-key"):
    resp = handler.lambda_handler(make_event(body, key), None)
    return resp["statusCode"], json.loads(resp["body"])


def test_missing_key_is_rejected():
    assert call(SAMPLES["normal"][0], key=None)[0] == 401


def test_wrong_key_is_rejected():
    assert call(SAMPLES["normal"][0], key="nope")[0] == 401


def test_fraud_samples_are_flagged():
    for sample in SAMPLES["fraud"]:
        status, out = call(sample)
        assert status == 200 and out["is_fraud"] is True


def test_normal_samples_are_not_flagged():
    for sample in SAMPLES["normal"]:
        status, out = call(sample)
        assert status == 200 and out["is_fraud"] is False


def test_missing_feature_is_400():
    bad = json.loads(json.dumps(SAMPLES["normal"][0]))
    bad["features"].pop("Amount")
    assert call(bad)[0] == 400


def test_non_numeric_feature_is_400():
    bad = json.loads(json.dumps(SAMPLES["normal"][0]))
    bad["features"]["V1"] = "abc"
    assert call(bad)[0] == 400


def test_malformed_json_is_400():
    assert call("{not json")[0] == 400
