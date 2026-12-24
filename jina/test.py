"""Smoke test a running server using only the Python standard library."""
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError

url = "http://127.0.0.1:8098"
with urlopen(url + "/health", timeout=10) as response:
    assert json.load(response)["status"] == "loaded"

sample = Path(__file__).with_name("example.json").read_bytes()
for _ in range(2):
    with urlopen(url + "/v1/systemone", sample, timeout=180) as response:
        result = json.load(response)
    answer = result["answers"]["route"]
    p = answer["probabilities"]
    assert set(p) == {"billing", "technical"}
    assert abs(sum(p.values()) - 1) < 1e-6
    assert answer["choice"] == max(p, key=p.get) == "billing"
    assert answer["confidence"] == p["billing"]
    assert result["usage"]["output_tokens"] == 0
    print(json.dumps(result))

try:
    urlopen(url + "/v1/systemone", b'{"questions":{}}', timeout=10)
except HTTPError as exc:
    assert exc.code == 400
else:
    raise AssertionError("Empty questions should fail")
