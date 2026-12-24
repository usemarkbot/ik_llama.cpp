[Русский](SPEC.ru.md) · [Build and launch](../README.md) · [JSON Schema](systemone.schema.json) · [Request](multi.json) · [Tests](test.sh)

# Jina Decision v1 in ik_llama.cpp · v2.1

## SystemOne contract

The primary endpoint is `POST /v1/systemone`. It reuses [llama.cpp’s SystemOne request and response schema](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api). The existing `handle_systemone` handler parses requests, queues tasks and collects results. Jina shares the question structures and answer formatter in [server-decision.cpp](../examples/server/server-decision.cpp). Model-specific code validates inputs, formats the prompt, selects markers and loads temperatures.

| Endpoint | Request | Successful response |
|---|---|---|
| `GET /health` | No body | `status: loaded` and the local model name |
| `POST /v1/systemone` | `state` and `questions`. An optional `model` does not select a model. | `model`, `answers`, `usage.input_tokens` and `usage.output_tokens` |
| `POST /v1/decisions` | Same body with a required `model` of `jina-decision-v1` or the configured `--alias`. | Same answers plus `usage.total_tokens` |

Both POST routes use the same handler. The second accepts [Jina’s decision request format](https://api.jina.ai/openapi.json). Both return the local model alias. Hosted authentication, billing and cloud error formats are outside the scope of this build.

### Request

Send UTF-8 JSON with `Content-Type: application/json`. The example asks all three types of question.

```bash
curl -fsS http://127.0.0.1:8098/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @jina/multi.json
```

- `state` is a required string, object or array shared by all questions.
- `questions` is an object containing 1–128 distinct names. Names link answers to questions. They stay outside the prompt.
- Each question requires a `type`. Optional `instructions` accept a string, object, array or `null`. Omitted instructions render as `null`.
- Preserve the order of options in `criteria`. Order assigns keys to markers. The server renders objects and arrays as compact JSON and escapes decision marker spellings in user input.

| Type | `criteria` | Fields under `answers[name]` in addition to `type` |
|---|---|---|
| `choice` | Object with 2–255 options. A description can be a string, object, array or `null`. A null description uses its key. | `choice` is the winning key. `probabilities` maps each key to its probability. `confidence` accounts for the number of options. |
| `noul` | Optional object with keys `"true"` and `"false"`. Each side accepts a description. A missing or null side retains its plain yes or no meaning. | `noul` is the probability of yes in [0, 1]. The client chooses a threshold. |
| `score` | Ordered array of 2–10 descriptions, lowest first. Each can be a string, object or array. | `score` is the expected level index. `legend` and `probabilities` use zero-based string keys. `confidence` accounts for distance from the most likely level. |

Each question runs independently. The server returns one response after all questions finish, using the original names in `answers`. The sum in `usage.input_tokens` includes the template and state for each question. `usage.output_tokens` is always zero. The Jina route adds `usage.total_tokens` equal to `usage.input_tokens`.

### Scoring

The [checkpoint configuration](decision_config.json) provides three temperatures. The server applies the relevant temperature once to the selected marker logits.

| Type | Zero-based output rows | Token IDs | Temperature |
|---|---|---|---|
| `choice` | 0–254 | 262144–262398 | 0.86 |
| `score` | 255–264 | 262399–262408 | 0.603 |
| `noul` | 265 and 266 | 262409 for yes, 262410 for no | 0.174 |

Given `n` selected logits `z` and temperature `T`, the server computes `p = softmax((z − max(z)) / T)`. Ties use the first maximum in input order.

- `choice` uses `confidence = max(0, (n × max(p) − 1) / (n − 1))`. With three options, a winning probability of 0.75 gives confidence 0.625.
- `noul` returns `p[0]`.
- `score` returns `Σ i × p[i]`. For mode index `m`, define `D = Σ p[i] × |i − m|` and `U = Σ |i − (n − 1)/2| / n`. The confidence is `max(0, 1 − D/U)`. All sums run from 0 to `n − 1`.

Clients apply their own confidence thresholds. The server returns the full distribution for choice and score. For Razvilka score tasks use the most probable index. Rounding the mean can give a different label. To evaluate a single-winner ranking task, pass the candidates to `choice` in the original order.

## Engine changes

1. The [converter](convert.cpp) reads the [Jina AI NVFP4 checkpoint](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c). It combines 128 experts in each of 30 layers into two tensors, `gate_up` and `down`. NVFP4_KS preserves the four-bit codes and both levels of weight scaling. The router selects eight experts per token. CPU activation arithmetic can differ from W4A4.
2. The converter appends 267 marker embeddings to 262144 base tokens. The GGUF includes the tokenizer, [template](systemone.jinja), `gemma4.decision.type=jina`, the three `gemma4.decision.temperature.*` keys and `output.weight`. The 267 × 2816 decision head uses FP32. Expert weights stay packed.
3. The [loader](../src/llama-load-tensors.cpp) checks dimensions. The [Gemma 4 graph](../src/graphs/build_gemma4.cpp) projects the final normalized hidden state. Final logit softcapping is disabled. Base tokens receive `−∞`. Each marker logit occupies its original token ID. No text is generated.
4. The [server context](../examples/server/server-context.cpp) uses KV memory within a question. It disables prompt reuse and clears the slot after scoring. This keeps batch boundaries stable on repeated requests. Use the same CPU, build, thread count, batch sizes and option order when comparing probabilities.

## Compatibility and limits

- v2.0 GGUF files contain all 267 rows and only the `choice` temperature. Run `export JINA_DECISION_CONFIG="$PWD/jina/decision_config.json"` before launch to enable the other types. Without their temperatures those questions return HTTP 400. A v2.1 conversion stores all three values in the GGUF. An unreadable configuration or conflicting temperature stops initialization.
- The [launcher](run.sh) uses CPU inference, `-fa off`, `-np 1`, `-c 4096`, `-b 256` and `-ub 256`. The body limit is 131072 bytes. Each complete prompt must fit in fewer than 4096 tokens. Oversized prompts fail without truncation. Questions run sequentially.
- Invalid input, exceeded limits and unknown question types return HTTP 400. Valid image, file or audio inputs return HTTP 501. Jina does not support streaming, multiple winners, bounding boxes or image understanding. Other endpoints return HTTP 404 in Jina mode. An address excluded by `JINA_ALLOWED_IPS` receives HTTP 403.
- The [test script](test.sh) covers both routes, repeatability, reversed question order, token counts, formulas, invalid input and model limits. The [JSON Schema](systemone.schema.json) checks SystemOne structure. Probability sums, matching keys and tokenized length require separate checks.

The template and configuration derive from [Jina AI](https://huggingface.co/jinaai/jina-decision-v1). These assets and model weights are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The engine uses the [MIT license](../LICENSE).
