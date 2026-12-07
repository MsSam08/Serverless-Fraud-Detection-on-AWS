import json
import os
import time
import urllib.request

URL = os.environ["FRAUD_URL"]
KEY = os.environ["API_KEY"]
samples = json.load(open("tests/samples.json"))["fraud"]

for i in range(12):
    payload = samples[i % len(samples)]
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "x-api-key": KEY}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        print(i, r.status)
    time.sleep(1)
