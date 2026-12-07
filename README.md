# Serverless Fraud Detection on AWS (Zero-Cost Build)

![Architecture](fraud-detection-architecture.png)

A real-time credit card fraud scoring API built on AWS services that stay inside the always-free limits. It extends the ideas from the AWS SageMaker fraud detection workshop (train an XGBoost model, serve it, monitor it, alert on it) but replaces every paid piece with a free one, so you can learn the whole flow without spending money.

## Table of contents

1. [Goals and non-goals](#1-goals-and-non-goals)
2. [Architecture](#2-architecture)
3. [Cost model and guardrails](#3-cost-model-and-guardrails)
4. [Prerequisites](#4-prerequisites)
5. [Project structure](#5-project-structure)
6. [Implementation steps](#6-implementation-steps)
7. [API reference](#7-api-reference)
8. [Troubleshooting](#8-troubleshooting)
9. [Teardown](#9-teardown)
10. [Stretch goals](#10-stretch-goals)
11. [Definition of done](#11-definition-of-done)

---

## 1. Goals and non-goals

**Goals**

- Train a fraud classifier locally on a real, heavily imbalanced dataset.
- Serve it behind an HTTPS endpoint with authentication and input validation.
- Emit metrics, raise an alarm on suspicious spikes, and send an email alert.
- Define everything as code so one command deploys it and one command removes it.
- Spend $0.

**Non-goals**

- Production-grade fraud prevention. This is a learning project.
- Using SageMaker, API Gateway, Route 53, Secrets Manager, EC2, or any always-on resource.

### What changed compared to the workshop

| Workshop component | This project | Why |
|---|---|---|
| SageMaker Studio, Data Wrangler, Feature Store | Local Python (pandas, scikit-learn) | SageMaker notebooks and processing bill by the hour |
| SageMaker training job and real-time endpoint | Local XGBoost training, model loaded inside Lambda | Endpoints bill continuously while they exist |
| SageMaker Pipelines | A simple script plus SAM template | Pipelines launch paid jobs |
| API Gateway | Lambda Function URL | Function URLs have no extra charge |
| Secrets Manager | SSM Parameter Store (SecureString, standard tier) | Secrets Manager charges per secret per month |
| Route 53 custom domain | Default Function URL | A hosted zone costs money every month |
| CloudWatch, SNS, CloudFormation | Kept | Free within limits |

---

## 2. Architecture

```
                 +----------------------+
 client / curl ->|  Lambda Function URL |  (HTTPS, x-api-key header)
                 +----------+-----------+
                            |
                 +----------v-----------+      +--------------------------+
                 |  Lambda: fraud-demo- |----->| SSM Parameter Store      |
                 |  scoring (Python)    |      | /fraud-demo/api-key      |
                 |  model.json bundled  |      +--------------------------+
                 +----+-------------+---+
                      |             |
        EMF metric log|             | optional
                      |             v
           +----------v---+   +-----+---------------+
           | CloudWatch   |   | DynamoDB            |
           | Logs/Metrics |   | predictions table   |
           +------+-------+   +---------------------+
                  |
           +------v-------+      +-----------+      +---------+
           | CloudWatch   |----->| SNS topic |----->| Email   |
           | Alarm        |      +-----------+      +---------+
           +--------------+
```

Request flow:

1. A client sends a POST with a transaction's features and an `x-api-key` header.
2. Lambda checks the key (fetched once from SSM and cached), validates the payload, and scores it with the XGBoost model.
3. Lambda returns the fraud probability and a flag, and prints one structured log line that CloudWatch turns into metrics.
4. If flagged transactions exceed a threshold within 5 minutes, the alarm fires and SNS emails you.

---

## 3. Cost model and guardrails

### Free-tier position

Your AWS account is more than a year old, so any 12-month introductory offers from signup have expired, and your account is not on the newer Free plan that has built-in protection against surprise charges. Nothing will stop a bill automatically, and a budget only sends alerts. That is why this design uses only **always-free** services and why Step 0 matters.

| Service | Used for | Always-free allowance (verify on the AWS Free Tier page) |
|---|---|---|
| Lambda | Scoring function | 1 million requests and 400,000 GB-seconds per month |
| Lambda Function URL | HTTPS endpoint | No additional charge |
| CloudWatch | Custom metrics, alarm, logs | 10 custom metrics, 10 alarms, 5 GB of log data |
| SNS | Email alerts | 1 million publishes, 1,000 email deliveries per month |
| DynamoDB (optional) | Prediction log | 25 GB storage, 25 provisioned RCU and WCU |
| SSM Parameter Store | API key | Standard parameters have no charge |
| CloudFormation | Deploys the stack | No charge for AWS resource types used here |

### Known small costs (be aware, they are tiny)

- **SAM artifact bucket.** The first `sam deploy` creates an S3 bucket holding your zipped code and layer (tens of MB). S3 storage is billed per GB-month, so this is a fraction of a cent. Step 10 explains how to remove it for a true zero.
- **Log storage.** Controlled by 7-day retention and by never logging request bodies.

### Main risk

The Function URL is public. Anyone who finds it could generate invocations. Three controls limit this: the API key check, low reserved concurrency, and your budget alerts.

### Never create

NAT gateways, EC2 instances, EBS volumes, Elastic IPs, RDS databases, load balancers, SageMaker endpoints or notebook instances, Secrets Manager secrets, Route 53 hosted zones, or provisioned concurrency.

---

## 4. Prerequisites

- AWS account with console access
- A Kaggle account (free) to download the dataset
- Python 3.12 (the Lambda runtime used here is Python 3.12, so match it locally)
- AWS CLI v2, configured with `aws configure`
- AWS SAM CLI
- Git, and a Unix-like shell (macOS, Linux, WSL, or Git Bash on Windows)
- About 6 to 7 hours in total, easy to split across sessions

Choose one region for the whole project and keep using it:

```bash
export AWS_REGION=eu-west-1        # pick one and stay in it
export AWS_DEFAULT_REGION=$AWS_REGION
```

---

## 5. Project structure

```
fraud-detection-serverless/
  README.md
  requirements-dev.txt
  pytest.ini
  .gitignore
  data/                      # creditcard.csv goes here (gitignored)
  training/
    train.py
  src/
    handler.py
    model.json               # generated by train.py
    config.json              # generated by train.py
  layer/
    requirements.txt
  scripts/
    build_layer.sh
    smoke_test.py
    burst_test.py
  tests/
    test_handler.py
    samples.json             # generated by train.py
  build/                     # generated layer files (gitignored)
  template.yaml
```

`.gitignore`:

```
data/
build/
.venv/
__pycache__/
.aws-sam/
samconfig.toml
*.pyc
```

---

## 6. Implementation steps

### Step 0: Account safety and cleanup (30 to 45 min)

Do this before building anything, because your account has a year of history.

**0.1 Secure access**

- Make sure the root user has MFA and no access keys.
- Do daily work with an IAM Identity Center user or an IAM user with MFA, never root. Keep access keys out of git.

**0.2 Audit for forgotten resources**

In the console, open Billing and Cost Explorer and look at the last 3 months by service. Anything unexpected is a lead. (Prefer the console here, since each Cost Explorer API call from the CLI is itself billed.)

Then scan every region for common cost culprits. Ignore errors from regions that are not enabled:

```bash
for r in $(aws ec2 describe-regions --query 'Regions[].RegionName' --output text); do
  echo "== $r"
  aws ec2 describe-instances --region "$r" \
    --query 'Reservations[].Instances[?State.Name!=`terminated`].[InstanceId,State.Name]' --output text 2>/dev/null
  aws ec2 describe-volumes --region "$r" --query 'Volumes[].[VolumeId,Size,State]' --output text 2>/dev/null
  aws ec2 describe-addresses --region "$r" --query 'Addresses[].[PublicIp,AssociationId]' --output text 2>/dev/null
  aws ec2 describe-nat-gateways --region "$r" --filter Name=state,Values=available \
    --query 'NatGateways[].NatGatewayId' --output text 2>/dev/null
  aws rds describe-db-instances --region "$r" --query 'DBInstances[].DBInstanceIdentifier' --output text 2>/dev/null
  aws sagemaker list-endpoints --region "$r" --query 'Endpoints[].EndpointName' --output text 2>/dev/null
  aws sagemaker list-notebook-instances --region "$r" \
    --query 'NotebookInstances[].NotebookInstanceName' --output text 2>/dev/null
done
```

Delete anything you do not need. Also check for old Elastic Load Balancers and unattached volumes in the console.

**0.3 Budget and anomaly alerts**

- Billing console, Budgets: create a **monthly cost budget of $1**. Add alerts at 50% and 100% of actual spend, and one on forecasted spend. Send to your email.
- Billing console, Cost Anomaly Detection: create a monitor for all AWS services with email alerts (free).

**0.4 Conventions**

- Tag everything `project=fraud-demo` (the template does this).
- Deploy only through SAM, so a single delete removes everything.

**Checkpoint:** no unexpected resources are running, the budget exists, and you can name the region you will use.

---

### Step 1: Local environment and data (30 min)

```bash
mkdir fraud-detection-serverless && cd fraud-detection-serverless
python3.12 -m venv .venv
source .venv/bin/activate
mkdir -p data training src layer scripts tests
```

`requirements-dev.txt`:

```
numpy
pandas
scikit-learn
xgboost
pytest
boto3
```

```bash
pip install -r requirements-dev.txt
```

**Dataset:** the Kaggle "Credit Card Fraud Detection" dataset from ULB (Machine Learning Group). It has about 285,000 transactions over two days, with about 0.17% labeled fraud. Download `creditcard.csv` into `data/`.

Columns: `Time`, `V1` to `V28` (anonymized PCA components), `Amount`, and `Class` (1 is fraud).

Explore it briefly in a notebook or Python shell:

- Class balance (expect roughly 492 fraud rows out of 284,807).
- Distribution of `Amount` (heavily skewed).
- Missing values (there should be none).

**Design decisions to note in your own writeup**

- You will drop `Time`. It is seconds since the first transaction in this dataset and means nothing for a live transaction. The model uses `V1` to `V28` and `Amount`, which is 29 features.
- Accuracy is useless here (predicting "never fraud" scores 99.8%), so you will judge the model by precision-recall AUC.

**Checkpoint:** the CSV loads and you can state the fraud rate.

---

### Step 2: Train and evaluate (1 to 1.5 hr)

`training/train.py`:

```python
"""Train an XGBoost fraud model and export artifacts for Lambda."""
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.model_selection import train_test_split

SEED = 42
TARGET_RECALL = 0.80          # business choice: catch at least 80% of fraud
DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH).drop(columns=["Time"])
FEATURES = [c for c in df.columns if c != "Class"]

X, y = df[FEATURES], df["Class"]

# 60 / 20 / 20 stratified split: train, validation (early stopping + threshold), test
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=600,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=neg / pos,     # handle the class imbalance
    eval_metric="aucpr",
    early_stopping_rounds=30,
    tree_method="hist",
    random_state=SEED,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)

# Pick the threshold on the VALIDATION set: highest precision with recall >= target
val_scores = model.predict_proba(X_val)[:, 1]
prec, rec, thr = precision_recall_curve(y_val, val_scores)
ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
best = ok[np.argmax(prec[:-1][ok])]
threshold = float(thr[best])

# Final, honest evaluation on the untouched TEST set
test_scores = model.predict_proba(X_test)[:, 1]
test_pred = (test_scores >= threshold).astype(int)
print(f"\nPR-AUC (test): {average_precision_score(y_test, test_scores):.4f}")
print(f"Threshold: {threshold:.4f}")
print(confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred, digits=4))

# Export artifacts
os.makedirs("src", exist_ok=True)
model.get_booster().save_model("src/model.json")
with open("src/config.json", "w") as f:
    json.dump({"features": FEATURES, "threshold": threshold}, f, indent=2)


def payload(i, row):
    return {"transaction_id": f"sample-{i}",
            "features": {k: float(row[k]) for k in FEATURES}}


# Sample payloads for unit tests and smoke tests (test split only)
test_df = X_test.copy()
test_df["score"] = test_scores
test_df["Class"] = y_test.values
fraud = test_df[(test_df.Class == 1) & (test_df.score >= threshold)] \
    .sort_values("score", ascending=False).head(5)
normal = test_df[(test_df.Class == 0) & (test_df.score < threshold)].sample(5, random_state=SEED)
samples = {
    "fraud": [payload(f"fraud-{i}", r) for i, (_, r) in enumerate(fraud.iterrows())],
    "normal": [payload(f"normal-{i}", r) for i, (_, r) in enumerate(normal.iterrows())],
}
with open("tests/samples.json", "w") as f:
    json.dump(samples, f)
print("Saved src/model.json, src/config.json, tests/samples.json")
```

Run it:

```bash
python training/train.py
ls -lh src/model.json
```

What to expect: PR-AUC well above 0.5 (values around 0.8 are common on this dataset, though results vary with the split). The model file should be a few MB at most.

**Things to experiment with (optional)**

- Compare against a logistic regression baseline.
- Change `TARGET_RECALL` to 0.70 and 0.90 and see how precision moves.
- Try a time-based split instead of a random one.

**Checkpoint:** `model.json`, `config.json`, and `tests/samples.json` exist, and you can explain why you picked your threshold.

---

### Step 3: Lambda handler and local tests (1 to 1.5 hr)

`src/handler.py`:

```python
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
```

`pytest.ini`:

```
[pytest]
pythonpath = src
```

`tests/test_handler.py`:

```python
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
```

```bash
pytest -q
```

**Checkpoint:** all tests pass locally with no AWS connection.

---

### Step 4: Build the Lambda layer (45 min)

Lambda does not include numpy or xgboost. You package them as a layer. Use the CPU-only `xgboost-cpu` package to keep the size well under Lambda's 250 MB unzipped limit.

`layer/requirements.txt`:

```
numpy
scipy
xgboost-cpu
```

(Pin versions once you have a working build, for example by running `pip freeze` in a clean environment and copying the three package versions.)

`scripts/build_layer.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

rm -rf build/layer
mkdir -p build/layer/python

# Download Linux x86_64 wheels for Python 3.12 regardless of your own OS
pip install \
  --platform manylinux2014_x86_64 \
  --platform manylinux_2_28_x86_64 \
  --implementation cp \
  --python-version 3.12 \
  --only-binary=:all: \
  --upgrade \
  --target build/layer/python \
  -r layer/requirements.txt

# Trim size
find build/layer -type d -name "__pycache__" -prune -exec rm -rf {} +
find build/layer -type d -name "tests" -prune -exec rm -rf {} +

echo "Unzipped size:"
du -sh build/layer
```

```bash
chmod +x scripts/build_layer.sh
./scripts/build_layer.sh
```

The unzipped size must be comfortably below 250 MB (together with your function code). If it is not, confirm you installed `xgboost-cpu` rather than `xgboost`.

**Checkpoint:** `build/layer/python` contains numpy, scipy, and xgboost, and the size is under the limit.

---

### Step 5: Infrastructure as code with SAM (1 to 1.5 hr)

**5.1 Create the API key (one time)**

```bash
aws ssm put-parameter \
  --name /fraud-demo/api-key \
  --type SecureString \
  --value "$(openssl rand -hex 24)" \
  --region "$AWS_REGION"
```

Use the default AWS managed key and the standard tier. Do not use the advanced tier, which is billed.

**5.2 `template.yaml`**

```yaml
AWSTemplateFormatVersion: '2010-09-09'
Transform: AWS::Serverless-2016-10-31
Description: Serverless fraud scoring demo (free tier friendly)

Parameters:
  AlertEmail:
    Type: String
    Description: Email address that receives fraud spike alerts
  FlagThreshold:
    Type: Number
    Default: 5
    Description: Flagged transactions in 5 minutes that trigger the alarm

Globals:
  Function:
    Runtime: python3.12
    Architectures: [x86_64]
    Timeout: 10
    MemorySize: 512
    Tags:
      project: fraud-demo

Resources:
  ScoringLayer:
    Type: AWS::Serverless::LayerVersion
    Properties:
      LayerName: fraud-demo-deps
      ContentUri: build/layer
      CompatibleRuntimes: [python3.12]
      CompatibleArchitectures: [x86_64]
      RetentionPolicy: Delete

  ScoringLogGroup:
    Type: AWS::Logs::LogGroup
    Properties:
      LogGroupName: /aws/lambda/fraud-demo-scoring
      RetentionInDays: 7

  ScoringFunction:
    Type: AWS::Serverless::Function
    Properties:
      FunctionName: fraud-demo-scoring
      CodeUri: src/
      Handler: handler.lambda_handler
      Layers: [!Ref ScoringLayer]
      ReservedConcurrentExecutions: 2
      LoggingConfig:
        LogGroup: !Ref ScoringLogGroup
      Environment:
        Variables:
          API_KEY_PARAM: /fraud-demo/api-key
      Policies:
        - SSMParameterReadPolicy:
            ParameterName: fraud-demo/api-key
      FunctionUrlConfig:
        AuthType: NONE        # protected by the x-api-key check in the handler

  AlertTopic:
    Type: AWS::SNS::Topic
    Properties:
      TopicName: fraud-demo-alerts
      Tags:
        - Key: project
          Value: fraud-demo

  AlertSubscription:
    Type: AWS::SNS::Subscription
    Properties:
      TopicArn: !Ref AlertTopic
      Protocol: email
      Endpoint: !Ref AlertEmail

  FlaggedSpikeAlarm:
    Type: AWS::CloudWatch::Alarm
    Properties:
      AlarmName: fraud-demo-flagged-spike
      AlarmDescription: Too many transactions flagged as fraud in 5 minutes
      Namespace: FraudDemo
      MetricName: FlaggedCount
      Statistic: Sum
      Period: 300
      EvaluationPeriods: 1
      Threshold: !Ref FlagThreshold
      ComparisonOperator: GreaterThanOrEqualToThreshold
      TreatMissingData: notBreaching
      AlarmActions: [!Ref AlertTopic]

Outputs:
  FunctionUrl:
    Description: Scoring endpoint
    Value: !GetAtt ScoringFunctionUrl.FunctionUrl
```

Notes:

- `ReservedConcurrentExecutions: 2` caps parallel executions and so limits abuse. If the deploy rejects it because of an account concurrency quota, remove that line and rely on the API key and budget alerts.
- The alarm is one of your 10 free alarms and the two EMF metrics are 2 of your 10 free custom metrics. Do not add dimensions, which multiply metric counts.
- The SAM `FunctionUrlConfig` property creates the resource `ScoringFunctionUrl` that the output references.

**5.3 Validate and deploy**

```bash
sam validate --lint
sam deploy --guided \
  --stack-name fraud-demo \
  --region "$AWS_REGION" \
  --parameter-overrides AlertEmail=you@example.com
```

Accept the defaults, but answer **no** to saving credentials in plain text, and review the changeset. After deploying:

1. Open your inbox and click **Confirm subscription** in the AWS notification email. Until you do, no alerts are delivered.
2. Copy the `FunctionUrl` output.

**Checkpoint:** the stack is `CREATE_COMPLETE`, the email subscription is confirmed, and you have the URL.

---

### Step 6: Smoke test the live endpoint (30 min)

```bash
export FRAUD_URL="https://xxxxxxxx.lambda-url.eu-west-1.on.aws/"   # your output value
export API_KEY=$(aws ssm get-parameter --name /fraud-demo/api-key \
  --with-decryption --query Parameter.Value --output text --region "$AWS_REGION")
```

`scripts/smoke_test.py`:

```python
import json
import os
import urllib.error
import urllib.request

URL = os.environ["FRAUD_URL"]
KEY = os.environ["API_KEY"]
samples = json.load(open("tests/samples.json"))


def post(payload, key=KEY):
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-api-key": key}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


print("fraud sample :", post(samples["fraud"][0]))
print("normal sample:", post(samples["normal"][0]))
print("bad key      :", post(samples["normal"][0], key="wrong"))
print("bad payload  :", post({"features": {}}))
```

```bash
python scripts/smoke_test.py
```

Expected: the fraud sample returns `is_fraud: true`, the normal sample returns `false`, a bad key returns 401, and a bad payload returns 400. The first call can take a few seconds (cold start).

Then open CloudWatch Logs for `/aws/lambda/fraud-demo-scoring` and confirm the structured log lines appear without any raw features in them.

**Checkpoint:** all four behaviors match.

---

### Step 7: Trigger the alarm and receive the email (30 min)

`scripts/burst_test.py`:

```python
import json
import os
import time
import urllib.request

URL = os.environ["FRAUD_URL"]
KEY = os.environ["API_KEY"]
samples = json.load(open("tests/samples.json"))["fraud"]

for i in range(12):                      # keep it small, stay far inside the free tier
    payload = samples[i % len(samples)]
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-api-key": KEY}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as r:
        print(i, r.status)
    time.sleep(1)
```

```bash
python scripts/burst_test.py
```

Then in the CloudWatch console:

1. Metrics, namespace `FraudDemo`: confirm `FlaggedCount` and `PredictionCount` are present.
2. Alarms: `fraud-demo-flagged-spike` should move from OK to In alarm within a few minutes (the alarm period is 5 minutes, and metric ingestion adds a little delay).
3. Check your inbox for the SNS alert email.

**Checkpoint:** you received an alert email. Screenshot the alarm graph for your portfolio.

---

### Step 8 (optional): Prediction log in DynamoDB (30 to 45 min)

Adds an audit trail. Keep capacity **provisioned at 5 RCU and 5 WCU**, which sits inside the always-free allowance. Do not use on-demand mode.

Add to `template.yaml`:

```yaml
  PredictionsTable:
    Type: AWS::DynamoDB::Table
    Properties:
      TableName: fraud-demo-predictions
      BillingMode: PROVISIONED
      ProvisionedThroughput:
        ReadCapacityUnits: 5
        WriteCapacityUnits: 5
      AttributeDefinitions:
        - AttributeName: transaction_id
          AttributeType: S
        - AttributeName: scored_at
          AttributeType: N
      KeySchema:
        - AttributeName: transaction_id
          KeyType: HASH
        - AttributeName: scored_at
          KeyType: RANGE
      TimeToLiveSpecification:
        AttributeName: expires_at
        Enabled: true
```

Under the function, add the environment variable `TABLE_NAME: !Ref PredictionsTable` and the policy `- DynamoDBWritePolicy: { TableName: !Ref PredictionsTable }`.

In the handler, after scoring, write `transaction_id`, `scored_at` (epoch seconds), `fraud_score`, `is_fraud`, and `expires_at` (now plus 7 days, so old rows delete themselves). Store the score and decision only, not the raw features.

Redeploy with `sam deploy` and confirm rows appear.

---

### Step 9: Cost verification (15 min, then again after 24 hours)

- Billing console, Bills: confirm $0.00 for this month's services so far (some services update with a delay of up to a day).
- Cost Explorer next day: filter by tag `project=fraud-demo` after activating the cost allocation tag, or simply look at the service breakdown.
- Lambda console, Monitoring: confirm invocations are in the dozens, not thousands.

---

### Step 10: Teardown (15 min)

When you are done experimenting:

```bash
sam delete --stack-name fraud-demo --region "$AWS_REGION"
aws ssm delete-parameter --name /fraud-demo/api-key --region "$AWS_REGION"
```

Then confirm nothing is left:

```bash
aws lambda list-functions --region "$AWS_REGION" --query "Functions[?starts_with(FunctionName,'fraud-demo')].FunctionName"
aws logs describe-log-groups --log-group-name-prefix /aws/lambda/fraud-demo --region "$AWS_REGION"
aws sns list-topics --region "$AWS_REGION" --query "Topics[?contains(TopicArn,'fraud-demo')]"
aws cloudwatch describe-alarms --alarm-name-prefix fraud-demo --region "$AWS_REGION" --query MetricAlarms[].AlarmName
```

To reach a true zero, remove SAM's shared artifact bucket too. If you have no other SAM projects in the region, empty the `aws-sam-cli-managed-default` bucket in S3 and then delete the `aws-sam-cli-managed-default` CloudFormation stack. Keep the Budget and Anomaly Detection monitor if you plan to use this account for other projects.

---

## 7. API reference

**Endpoint:** the `FunctionUrl` stack output  
**Method:** POST  
**Headers:** `Content-Type: application/json`, `x-api-key: <your key>`

Request body:

```json
{
  "transaction_id": "txn-123",
  "features": {
    "V1": -1.36, "V2": -0.07, "...": "V3 to V28 as numbers",
    "Amount": 149.62
  }
}
```

All 29 features listed in `src/config.json` are required and must be finite numbers.

Success response (200):

```json
{
  "transaction_id": "txn-123",
  "fraud_score": 0.0312,
  "is_fraud": false,
  "threshold": 0.8731
}
```

| Status | Meaning |
|---|---|
| 200 | Scored |
| 400 | Invalid JSON, missing feature, or non-numeric value |
| 401 | Missing or wrong API key |
| 429 | Reserved concurrency limit reached |
| 500 | Unexpected error, check the CloudWatch log group |

---

## 8. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `ImportError` for numpy or xgboost in Lambda | The layer was built for the wrong platform or Python version. Rebuild with `scripts/build_layer.sh` and confirm Python 3.12 and x86_64 match the template. |
| Deploy fails with unzipped size too large | Installed `xgboost` instead of `xgboost-cpu`, or leftover files in `build/layer`. Rebuild from scratch. |
| Deploy rejects reserved concurrency | Account concurrency quota. Remove `ReservedConcurrentExecutions` and depend on the key and budget alerts. |
| 403 Forbidden from the Function URL | Check the function's resource-based policy. Public Function URLs may need both the `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` permissions. Add whichever is missing with an `AWS::Lambda::Permission` resource. |
| 500 on every request | Open the log group. A common cause is the Lambda role being unable to read the SSM parameter, so check the parameter name matches in the template and the policy. |
| No alert email | The SNS subscription was never confirmed, or the email landed in spam. Check SNS, Subscriptions, and confirm status is Confirmed. |
| Alarm never fires | Metrics can lag a few minutes, and the alarm needs the sum over 5 minutes to reach the threshold. Send the burst again, or lower `FlagThreshold`. |
| Feature name mismatch error | The payload keys must exactly match `config.json`. Regenerate samples after retraining. |
| Tests fail on import | Run `pytest` from the project root so `pytest.ini` can add `src` to the path, and run `train.py` first so `model.json` exists. |

---

## 9. Teardown

See Step 10. The short version: `sam delete`, delete the SSM parameter, confirm with the CLI checks, and optionally remove the SAM artifact bucket stack.

---

## 10. Stretch goals

Do these only if they stay at $0, and re-check pricing on the AWS pages before adding anything new.

- **Model versioning:** ship `model_v2.json` alongside `model.json` and add a version field to responses.
- **Drift monitoring:** emit the average score per hour as a metric, and alarm if it moves a lot.
- **Better evaluation:** add a calibration plot, cost-based threshold selection (fraud loss versus review cost), and a time-based train/test split.
- **Explainability:** return the top 3 feature contributions per prediction using XGBoost's `pred_contribs=True`.
- **CI:** a GitHub Actions workflow that runs `pytest` and `sam validate --lint` on every push (no AWS credentials needed for those two checks).
- **Write-up:** turn this into a portfolio post covering the imbalance handling, threshold choice, and the cost-driven design decisions.

---

## 11. Definition of done

- [ ] Account audited, budget and anomaly alerts created (Step 0)
- [ ] Model trained, PR-AUC and threshold documented (Step 2)
- [ ] Unit tests pass locally (Step 3)
- [ ] Stack deployed with one command (Step 5)
- [ ] Live endpoint returns correct results for fraud, normal, bad key, bad payload (Step 6)
- [ ] Alarm fired and alert email received (Step 7)
- [ ] Billing shows $0.00 after 24 hours (Step 9)
- [ ] Stack deleted and leftovers checked (Step 10)
