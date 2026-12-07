# Serverless Fraud Detection on AWS

![Architecture](fraud-detection-architecture.png)

A real-time credit card fraud scoring API built entirely on serverless AWS services. An XGBoost model is trained locally on a heavily imbalanced dataset, packaged into an AWS Lambda function, exposed through a Lambda Function URL, and monitored with CloudWatch. A CloudWatch alarm sends an email through SNS when flagged transactions spike.

The project adapts the AWS SageMaker fraud detection workshop to a low-cost architecture: no SageMaker endpoints, no API Gateway, no always-on resources.

## Features

- XGBoost classifier trained on the ULB credit card fraud dataset (0.17% fraud)
- Decision threshold chosen on a validation set to meet a target recall
- HTTPS scoring endpoint with API key authentication and strict input validation
- Structured logging that creates CloudWatch metrics without extra API calls
- Alarm and email alerting on fraud spikes
- Infrastructure as code with AWS SAM: one command to deploy, one to remove
- Unit tests that run locally with no AWS connection

## Architecture

| Component | Role |
|---|---|
| Lambda Function URL | HTTPS endpoint for scoring requests |
| AWS Lambda | Validates input, scores with XGBoost, emits metrics |
| SSM Parameter Store | Holds the API key (SecureString) |
| Amazon CloudWatch | Logs, custom metrics, and the spike alarm |
| Amazon SNS | Delivers alert emails |
| AWS CloudFormation (via SAM) | Provisions and removes the stack |

Request flow:

1. A client sends a POST with a transaction's features and an `x-api-key` header.
2. Lambda authenticates the request, validates the payload, and scores it.
3. Lambda returns the fraud probability and a flag, and writes one structured log line that CloudWatch converts into metrics.
4. If five or more transactions are flagged within five minutes, the alarm fires and SNS sends an email.

## Model results

Trained on 60% of the data, tuned on 20% (early stopping and threshold selection), and evaluated once on a held-out 20% test set of 56,962 transactions, 99 of which are fraud.

| Metric | Value |
|---|---|
| PR-AUC | 0.74 |
| Decision threshold | 0.69 |
| Recall (fraud) | 0.84 (83 of 99 caught) |
| Precision (fraud) | 0.42 (113 false alarms) |

Accuracy is not used for evaluation, since a model that never predicts fraud scores 99.8%. The threshold targets 80% recall on the validation set. These figures come from a single stratified split with only 99 positive cases in the test set, so treat them as approximate.

Design decisions:

- Class imbalance is handled with `scale_pos_weight`.
- The `Time` column is dropped because it is an offset within the original dataset and carries no meaning for live transactions. The model uses `V1` to `V28` and `Amount`.
- The exported booster is the early-stopped model, and the training script asserts that it reproduces the scores used to select the threshold.

## Repository structure

```
.
|-- training/train.py        # Train, evaluate, export model and config
|-- src/
|   |-- handler.py          # Lambda handler
|   |-- model.json          # Exported XGBoost model
|   `-- config.json         # Feature order and decision threshold
|-- layer/requirements.txt  # Pinned Lambda layer dependencies
|-- scripts/
|   |-- build_layer.py      # Builds the Linux layer on any OS
|   |-- smoke_test.py       # Checks the deployed endpoint
|   `-- burst_test.py       # Sends a burst of flagged transactions
|-- tests/                  # Unit tests and sample payloads
|-- template.yaml           # AWS SAM template
`-- requirements-dev.txt    # Local development dependencies
```

## Getting started

### Prerequisites

- Python 3.12
- AWS CLI v2, configured with credentials for an IAM user (not the root user)
- AWS SAM CLI
- The [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the ULB Machine Learning Group, saved as `data/creditcard.csv` (not included in this repository)

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### 2. Train and test locally

```bash
python training/train.py
pytest -q
```

Training writes `src/model.json`, `src/config.json`, and `tests/samples.json`. The tests need no AWS access.

### 3. Build the Lambda layer

```bash
python scripts/build_layer.py
```

This downloads Linux x86_64 wheels for Python 3.12 pinned in `layer/requirements.txt`, whatever your local operating system, and writes them to `build/layer`. The result is about 155 MB unzipped, within Lambda's 250 MB limit.

### 4. Create the API key

Choose a random key and store it as a SecureString (standard tier, no charge):

```bash
python -c "import secrets; print(secrets.token_hex(24))"
aws ssm put-parameter --name /fraud-demo/api-key --type SecureString --value "<your-key>" --region eu-west-1
```

### 5. Deploy

```bash
sam deploy --guided --stack-name fraud-demo --region eu-west-1
```

Provide the email address for alerts when prompted, and accept the defaults. Answer yes when SAM warns that the Function URL has no AWS-level authentication, because the handler enforces the API key itself. After deployment, open the SNS confirmation email and confirm the subscription, otherwise no alerts are delivered. The stack output `FunctionUrl` is the scoring endpoint.

### 6. Test the deployment

```bash
export FRAUD_URL="<FunctionUrl output>"
export API_KEY="<your key>"
# PowerShell: $env:FRAUD_URL = "..."; $env:API_KEY = "..."

python scripts/smoke_test.py
python scripts/burst_test.py
```

The smoke test checks that a fraud sample is flagged, a normal sample is not, a wrong key returns 401, and an invalid payload returns 400. The burst test sends 12 flagged transactions, which moves the alarm to the `ALARM` state within a few minutes and triggers an email.

## API reference

`POST <FunctionUrl>` with headers `Content-Type: application/json` and `x-api-key: <key>`.

Request:

```json
{
  "transaction_id": "txn-123",
  "features": { "V1": -1.36, "V2": -0.07, "...": "V3 to V28", "Amount": 149.62 }
}
```

All 29 features listed in `src/config.json` are required and must be finite numbers.

Response (200):

```json
{
  "transaction_id": "txn-123",
  "fraud_score": 0.0312,
  "is_fraud": false,
  "threshold": 0.6922
}
```

| Status | Meaning |
|---|---|
| 200 | Transaction scored |
| 400 | Invalid JSON, missing feature, or non-numeric value |
| 401 | Missing or incorrect API key |

## Monitoring

Each request writes one CloudWatch Embedded Metric Format log line that publishes two metrics in the `FraudDemo` namespace: `PredictionCount` and `FlaggedCount`. The alarm `fraud-demo-flagged-spike` fires when `FlaggedCount` sums to 5 or more within 5 minutes. Log lines contain the transaction ID and score only, never the request features. Logs are retained for 7 days.

## Cost

At demo traffic, every service used stays within AWS's always-free allowances (limits as of December 2026; verify on the AWS Free Tier page):

| Service | Allowance |
|---|---|
| Lambda and Function URLs | 1 million requests and 400,000 GB-seconds per month; Function URLs have no additional charge |
| CloudWatch | 10 custom metrics, 10 alarms, 5 GB of logs |
| SNS | 1 million publishes, 1,000 email deliveries |
| SSM Parameter Store | Standard parameters have no charge |

SAM stores deployment artifacts in an S3 bucket, which costs a fraction of a cent per month. Setting an AWS Budget alert is recommended for any account that is not covered by automatic spending protection.

## Security considerations

- The API key is stored encrypted in SSM and compared in constant time.
- The Function URL is public. It is protected only by the shared key, which suits a demo. A production deployment should put the model behind API Gateway or an authenticated gateway with throttling and a web application firewall.
- Request features are never logged.
- The Lambda role can read only the single SSM parameter it needs.
- Accounts with a low Lambda concurrency quota cannot reserve concurrency for a function. This template therefore does not set `ReservedConcurrentExecutions`.

## Limitations

- The dataset's features are anonymized PCA components, so the API payload is not human readable.
- Evaluation uses a single random split, and the test set contains only 99 fraud cases.
- There is no drift monitoring, retraining pipeline, or model versioning.

## Cleanup

```bash
sam delete --stack-name fraud-demo --region eu-west-1
aws ssm delete-parameter --name /fraud-demo/api-key --region eu-west-1
```

To also remove SAM's artifact bucket, empty the `aws-sam-cli-managed-default` bucket in the S3 console, then delete the `aws-sam-cli-managed-default` CloudFormation stack.

## Acknowledgements

Dataset: Credit Card Fraud Detection, ULB Machine Learning Group, available on Kaggle. Architecture inspired by the AWS SageMaker fraud detection workshop.
