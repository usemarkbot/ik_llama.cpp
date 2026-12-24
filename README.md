[Русская версия](README.ru.md) · [Upstream README](README.upstream.md)

# Jina Decision v1 on CPU · Native GGUF

[C++](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v2.1.0/jina) · [Jina AI](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c) · [SystemOne specification](jina/SPEC.md) · [JSON Schema](jina/systemone.schema.json)

This build reuses [llama.cpp’s SystemOne request and response schema](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api). A single request can ask for a choice, a yes probability and a rating. Conversion and serving run in C++ without Python.

Use **[our Jina fork](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v2.1.0)** with **`jina.gguf`** (16.53 GiB). The file includes the tokenizer, prompt template, marker embeddings, decision head and three temperatures. Older builds cannot load this compact output head. If upgrading from v1, start in a fresh directory. You can leave the old files in place.

## Why ik_llama.cpp?

We run inference on CPUs. We chose [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/5f857f39f1c5cedcbc6c9d7c1939386cd20e6796) for its focus on CPU performance, especially matrix multiplication with quantized weights. Our test host has two Xeon E5-2690 v4 processors, 28 physical cores, 56 hardware threads and 256 GB RAM. These processors support AVX2. The engine already had the Gemma 4 graph and NVFP4_KS kernels. We added native support for Jina’s decision head and request format.

## Build and start

Tested on Linux x86-64 with AVX2, GCC 13 and CMake 3.28. Install Git, curl, CMake, GCC/G++ with OpenMP, make and sha256sum. Allow about 32 GiB of RAM and 42 GiB of disk space for conversion. Build on the target machine because the build uses native CPU instructions. Adjust the thread count to your CPU.

```bash
git clone --depth 1 --branch jina-v2.1.0 https://github.com/usemarkbot/ik_llama.cpp.git
cd ik_llama.cpp
bash jina/build.sh
bash jina/download.sh source
bash jina/convert.sh
JINA_THREADS=24 bash jina/run.sh
```

The prebuilt GGUF is not publicly available. The commands above download the original NVFP4 checkpoint and convert it locally. If you have the verified GGUF, put it in the repository root and skip both the download and conversion commands. The scripts verify SHA-256. If a file fails verification, move it aside and repeat the download. The server listens on loopback. Keep the terminal open. Stop with Ctrl+C. The last line above runs the following command.

For a v2.0.x GGUF, run `export JINA_DECISION_CONFIG="$PWD/jina/decision_config.json"` before starting the server. It supplies the missing `noul` and `score` temperatures. The weights can stay in place. Skip this step with a v2.1 GGUF.

```bash
build/bin/llama-server -m jina.gguf -ngl 0 -fa off -t 24 -np 1 \
  -c 4096 -b 256 -ub 256 --host 127.0.0.1 --port 8098 \
  --alias jina-decision-v1-nvfp4-ik
```

## Try a decision

Open a second terminal in the cloned repository. This example routes a duplicate charge to the billing team.

```bash
curl -fsS http://127.0.0.1:8098/health
curl -fsS http://127.0.0.1:8098/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @jina/example.json
```

The example file contains the following request.

```json
{
  "state": "I was charged twice for my last order.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which team should handle this ticket?",
      "criteria": {
        "billing": "Charges, payments and refunds",
        "technical": "Software errors and connectivity"
      }
    }
  }
}
```

Expect `answers.route.choice` to be `billing`. The probabilities in `answers.route.probabilities` sum to one. Since v2.0.1, `confidence` follows the Jina API formula `(n * p_max - 1) / (n - 1)`, where `n` is the number of options and `p_max` is the largest probability. For three options, a winning probability of 0.75 yields confidence 0.625. Check thresholds when upgrading from v2.0.0, which returned the winning probability. The server generates zero output tokens. Install jq and run `bash jina/test.sh` for the request-order and validation tests.

Try all three question types in one request.

```bash
curl -fsS http://127.0.0.1:8098/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @jina/multi.json
```

Both routes share one handler. Include `model` for `/v1/decisions`. See the [specification](jina/SPEC.md).

## Scope and reproducibility

- Send 1–128 independent questions about the same state. Use `choice` for 2–255 options, `noul` for the probability of yes or `score` for 2–10 ordered levels. Text and JSON only. Request body limit of 128 KiB.
- The example uses a 4,096-token context. Keep the complete prompt, including the template, below this limit. Oversized requests fail instead of silently dropping input.
- Every Jina decision starts with a fresh prompt. The server clears the slot after scoring. It uses KV memory within one question. Cross-request prefix reuse can change batch boundaries and shift scores, particularly for close decisions.
- The Jina model exposes only `GET /health`, `POST /v1/systemone` and `POST /v1/decisions`. Keep the server on localhost. To restrict source addresses, set `JINA_ALLOWED_IPS` to a comma-separated list of exact IP addresses without spaces. Use the same binary, hardware, batch sizes and thread settings when comparing probabilities. Other builds and CPUs can produce different floating-point results.

## How the conversion works

Jina AI quantized the routed experts in [the source checkpoint](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c) to NVFP4. Each of the 30 text layers has 128 experts. The router selects eight per token. The C++ converter groups each layer’s weights into two 3D tensors, `gate_up` and `down`. It preserves the four-bit codes, per-block scales and outer scales. Activation arithmetic can differ from the original W4A4 implementation.

The converter appends 267 marker embeddings and stores the trained 267 × 2,816 projection as `output.weight` in FP32. The Gemma 4 graph projects the final normalized hidden state onto those 267 rows. The server selects the markers for this question, divides their logits by the temperature for its type and applies softmax.

## Verify a local file

```bash
sha256sum -c jina/SHA256SUMS
```

The v2.1 checksum uses the new header and the verified v2.0 tensor data. Use `sha256sum -c jina/SHA256SUMS.v2.0` for an earlier file.

## Russian evaluation

On the same 270 [Razvilka questions](jina/razvilka/README.md), FRIDA V2 28B scored 258, local Jina NVFP4 scored 249 and published Jina BF16 scored 248. The two Jina versions agreed on 269 labels.

## Comparison with the Jina API · v2.0 tests

The Jina launcher disables Flash Attention by default as of v2.0.2. This changes CPU attention calculations and can affect close decisions. The following earlier comparison used Flash Attention enabled.

We sent the same 12 synthetic cases twice, reversing the option order the second time. The native CPU server and Jina’s hosted `jina-decision-v1` selected the same label in all 24 requests. Both matched the expected label in 18 of 20 scored requests. The two remaining cases had no unique correct answer and were excluded from accuracy. Both systems missed the equality condition in the sum test and changed their choice on one ambiguous case when options were reversed.

The mean total variation distance between the two probability distributions was 0.0141 (half the sum of absolute differences per request, averaged over 24 requests). The largest individual probability difference was 11.04 percentage points. The hosted API does not identify its exact checkpoint and arithmetic in the response. This small test does not establish equivalence to BF16 or to the original GPU implementation. Use the `body` field of each entry in [challenges.json](jina/challenges.json) as the POST body. Preserve key order.

On a second pass the API selected the same 24 labels. The winning probability changed by up to 5.18 percentage points between API calls. The CPU run returned identical probabilities in reverse request order. Using normalized confidence and a threshold of 0.65, the CPU and the API fell on opposite sides in 1 of 24 requests on both passes. In that case both mistook equality for a value below the limit. The CPU confidence was 0.604 and the first API confidence was 0.769.

## Credits and license

[Jina AI](https://huggingface.co/jinaai/jina-decision-v1) trained the model. We repacked the text weights, integrated the decision head and adapted Jina’s prompt formatting from `modeling.py`. The weights, tokenizer and adapted template are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit Jina AI and use the model for noncommercial purposes. The [engine license](https://github.com/usemarkbot/ik_llama.cpp/blob/jina-v2.1.0/LICENSE) is MIT. This is an independent community release.
