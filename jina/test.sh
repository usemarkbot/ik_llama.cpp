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
post() {
    curl -fsS -H 'Content-Type: application/json' --data-binary @- "$base/v1/$1"
}
# The two routes share SystemOne's replies. Only Jina's usage includes total_tokens.
group=$(jq -c 'del(.model)' multi.json | post systemone)
jq -e '
    (keys == ["answers","model","usage"]) and
    (.usage | keys == ["input_tokens","output_tokens"]) and
    .usage.output_tokens == 0 and (.answers | keys == ["charged","impact","route"]) and
    .answers.route.choice == "billing" and
    (.answers.charged | keys == ["noul","type"]) and .answers.charged.type == "noul" and
    (.answers.charged.noul > 0.5 and .answers.charged.noul <= 1) and
    (.answers.impact |
        .type == "score" and .legend == {"0":"No impact","1":"Inconvenience","2":"Financial loss"} and
        (.probabilities | keys == ["0","1","2"]) and
        (.probabilities as $p |
         ((($p | add)-1) | fabs) < 1e-6 and
         ((.score - $p["1"] - 2*$p["2"]) | fabs) < 1e-6 and
         ($p | to_entries | max_by(.value) | .key | tonumber) as $mode |
         ($p | to_entries | map(.value * (((.key|tonumber)-$mode)|fabs)) | add) as $distance |
         ((.confidence - ([0, 1 - $distance/(2/3)]|max)) | fabs) < 1e-6))
' <<<"$group" >/dev/null
tokens=0
for id in route charged impact; do
    single=$(jq -c --arg q "$id" '.questions |= with_entries(select(.key == $q))' multi.json | post decisions)
    jq -e --arg q "$id" --argjson group "$group" '
        (.answers | keys) == [$q] and .answers[$q] == $group.answers[$q] and
        .usage.output_tokens == 0 and .usage.input_tokens == .usage.total_tokens
    ' <<<"$single" >/dev/null
    tokens=$((tokens + $(jq '.usage.input_tokens' <<<"$single")))
done
reverse=$(jq -c '.questions |= (to_entries | reverse | from_entries)' multi.json | post decisions)
jq -e --argjson group "$group" --argjson tokens "$tokens" '
    .usage.total_tokens == $tokens and (del(.usage.total_tokens) == $group)
' <<<"$reverse" >/dev/null
echo "Independent questions match in both orders on both routes ($tokens tokens)."

expect_error() {
    local code
    code=$(curl -sS -H 'Content-Type: application/json' --data-binary @- -o /dev/null -w '%{http_code}' "$base/v1/$1")
    [[ "$code" == "$2" ]] || { echo "Expected HTTP $2, received $code" >&2; exit 1; }
}
expect_error systemone 400 <<<'{'
expect_error decisions 400 <example.json
jq '.model = "unknown"' multi.json | expect_error decisions 400
for filter in '.state = (" test" * 4300)' '.state = ("x" * 131073)' '.state = 42' \
    '.questions = {}' '.questions.route.criteria = {"a":null}' \
    '.questions.route.criteria = [range(256)|{key:tostring,value:null}]|.questions.route.criteria |= from_entries' \
    '.questions.impact.criteria = ["a"]' '.questions.impact.criteria = ["a",null]' \
    '.questions.impact.criteria = [range(11)|tostring]' '.questions.charged.criteria = {"maybe":"yes"}' \
    '.questions.route.type = "ranking"' '.questions.route.multiple = true' '.stream = true' \
    '.questions = ([range(129)|{key:tostring,value:{type:"noul"}}]|from_entries)'; do
    jq -c "$filter" multi.json | expect_error systemone 400
done
for field in images files audio; do
    jq -c --arg field "$field" '.[$field] = ["data:image/png;base64,AA=="]' multi.json | expect_error systemone 501
done
echo 'Validation checks passed.'
