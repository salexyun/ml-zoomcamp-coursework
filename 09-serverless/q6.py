"""Build and run the Lambda container, invoke it, and print the probability (Docker must be running)."""
import json
import subprocess
import time
from urllib import request

IMAGE = "mlzoomcamp-2026-serverless"
URL = "http://localhost:9000/2015-03-31/functions/function/invocations"
EVENT = {"image_url": "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}

subprocess.run(["docker", "build", "-t", IMAGE, "."], check=True)
container = subprocess.run(
    ["docker", "run", "-d", "--rm", "-p", "9000:8080", IMAGE], check=True, capture_output=True, text=True
).stdout.strip()
try:
    time.sleep(2)
    req = request.Request(URL, json.dumps(EVENT).encode(), {"Content-Type": "application/json"})
    with request.urlopen(req, timeout=60) as response:
        result = json.load(response)
    body = json.loads(result["body"])
    print("Response:", result)
    print(f"Q6. Container probability: {body['straight_probability']:.3f}")
finally:
    subprocess.run(["docker", "stop", container], check=True, capture_output=True)
