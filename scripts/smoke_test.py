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
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


print("fraud sample :", post(samples["fraud"][0]))
print("normal sample:", post(samples["normal"][0]))
print("bad key      :", post(samples["normal"][0], key="wrong"))
print("bad payload  :", post({"features": {}}))
