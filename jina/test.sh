#!/usr/bin/env bash
# End-to-end test of a running llama-server, including a repeated prompt.
set -euo pipefail
cd "$(dirname "$0")"
base="http://127.0.0.1:${JINA_PORT:-8098}"
curl -fsS "$base/health" | jq -e '.status == "loaded"' >/dev/null
first=""
for index in 0 0 1 2 3 0; do
    body=$(jq -c ".[$index]" cases.json)
    reply=$(curl -fsS -H 'Content-Type: application/json' --data-binary "$body" "$base/v1/systemone")
    jq -e --argjson body "$body" '
        ($body.questions | keys[0]) as $id |
        .answers[$id] as $answer |
        $answer.probabilities as $p |
        ($p | length) as $n |
        .usage.output_tokens == 0 and
        .usage.input_tokens > 0 and
        ($p | keys) == ($body.questions[$id].criteria | keys) and
        (($p | add) - 1 | fabs) < 0.000001 and
        ($p | map(.) | max) == $p[$answer.choice] and
        (((($n * $p[$answer.choice] - 1) / ($n - 1)) - $answer.confidence) | fabs) < 0.000001' <<<"$reply" >/dev/null
    if [[ $index == 0 ]]; then
        if [[ -z "$first" ]]; then first="$reply"; else [[ "$first" == "$reply" ]]; fi
        jq -e '.answers.route.choice == "billing" and .usage.input_tokens == 389' <<<"$reply" >/dev/null
    fi
    echo "$reply"
done
for bad in '{' "$(jq -c '.[0] | .state = (" test" * 4300)' cases.json)" '{"questions":{}}' \
    '{"state":"x","questions":{"q":{"type":"choice","instructions":"x","criteria":{"a":"x"}}}}' \
    '{"state":"x","questions":{"q":{"type":"score","instructions":"x","criteria":["a","b"]}}}'; do
    code=$(curl -sS -H 'Content-Type: application/json' --data-binary "$bad" -o /dev/null -w '%{http_code}' "$base/v1/systemone")
    [[ "$code" == 400 ]] || { echo "Expected HTTP 400, received $code" >&2; exit 1; }
done
