"""Fraud scoring Lambda behind a Function URL."""
import base64
import hmac
import json
import math
import os
import time

import boto3
import numpy as np
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))

# Loaded once per cold start, reused across invocations
BOOSTER = xgb.Booster()
BOOSTER.load_model(os.path.join(HERE, "model.json"))
with open(os.path.join(HERE, "config.json")) as f:
    CONFIG = json.load(f)
FEATURES = CONFIG["features"]
THRESHOLD = CONFIG["threshold"]

_API_KEY = None


def _api_key():
    """Fetch the API key from SSM once and cache it."""
    global _API_KEY
    if _API_KEY is None:
        ssm = boto3.client("ssm")
        resp = ssm.get_parameter(Name=os.environ["API_KEY_PARAM"], WithDecryption=True)
        _API_KEY = resp["Parameter"]["Value"]
    return _API_KEY


def _response(status, payload):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _emit(txn_id, score, flagged):
    """One CloudWatch Embedded Metric Format line. Never log request features."""
    print(json.dumps({
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [{
                "Namespace": "FraudDemo",
                "Dimensions": [[]],
                "Metrics": [
                    {"Name": "PredictionCount", "Unit": "Count"},
                    {"Name": "FlaggedCount", "Unit": "Count"},
                ],
            }],
        },
        "PredictionCount": 1,
        "FlaggedCount": int(flagged),
        "txn": txn_id,
        "score": round(score, 4),
    }))


def lambda_handler(event, context):
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    supplied = headers.get("x-api-key", "")
    if not hmac.compare_digest(supplied.encode(), _api_key().encode()):
        return _response(401, {"error": "unauthorized"})

    try:
        raw = event.get("body") or ""
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode("utf-8")
        body = json.loads(raw)
        txn_id = str(body.get("transaction_id", ""))[:64]
        feats = body["features"]
        row = []
        for name in FEATURES:
            value = feats[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"invalid value for {name}")
            row.append(float(value))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return _response(400, {"error": "invalid request", "detail": str(exc)[:100]})

    dmatrix = xgb.DMatrix(np.array([row], dtype=np.float32), feature_names=FEATURES)
    score = float(BOOSTER.predict(dmatrix)[0])
    flagged = score >= THRESHOLD

    _emit(txn_id, score, flagged)
    return _response(200, {
        "transaction_id": txn_id,
        "fraud_score": round(score, 4),
        "is_fraud": flagged,
        "threshold": round(THRESHOLD, 4),
    })
