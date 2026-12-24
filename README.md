[Русская версия](README.ru.md) · [Upstream README](README.upstream.md)

# Jina Decision v1 on CPU · Native GGUF

[GGUF](https://huggingface.co/usemarkbot/jina-decision-v1-NVFP4-GGUF/tree/main) · [C++](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v2.0.1/jina) · [Jina AI](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c)

**One model file, one C++ server.** This community build runs Jina Decision v1 directly in `llama-server` through `POST /v1/systemone`. It chooses from the options you supply and returns a probability for each one. The converter, build and server work without Python.

Use **[our Jina fork](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v2.0.1)** with **[jina.gguf](https://huggingface.co/usemarkbot/jina-decision-v1-NVFP4-GGUF/resolve/main/jina.gguf)** (16.53 GiB). The file includes the tokenizer, prompt template, marker embeddings, decision head and temperature. Older builds cannot load this compact output head. If upgrading from v1, start in a fresh directory. You can leave the old files in place.

## Why ik_llama.cpp?

We run inference on CPUs. We chose [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/5f857f39f1c5cedcbc6c9d7c1939386cd20e6796) for its focus on CPU performance, especially matrix multiplication with quantized weights. Our test host has two Xeon E5-2690 v4 processors, 28 physical cores, 56 hardware threads and 256 GB RAM. These processors support AVX2. The engine already had the Gemma 4 graph and NVFP4_KS kernels. We added native support for Jina’s decision head and request format.

## Build and start

Tested on Linux x86-64 with AVX2, GCC 13 and CMake 3.28. Install Git, curl, CMake, GCC/G++ with OpenMP, make and sha256sum. Allow about 32 GiB of RAM and 22 GiB of disk space. Build on the target machine because the build uses native CPU instructions. Adjust the thread count to your CPU.

```bash
git clone --depth 1 --branch jina-v2.0.1 https://github.com/usemarkbot/ik_llama.cpp.git
cd ik_llama.cpp
bash jina/build.sh
bash jina/download.sh
JINA_THREADS=24 bash jina/run.sh
```

The download script checks SHA-256. If a file fails verification, move it aside and repeat the download. The server listens on loopback. Keep the terminal open. Stop with Ctrl+C. The last line above runs the following command.

```bash
build/bin/llama-server -m jina.gguf -ngl 0 -fa on -t 24 -np 1 \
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

## Scope and reproducibility

- One text-only `choice` question per request, 2–255 options. State and descriptions may contain JSON. Score, yes/no, image input and multiple questions are unsupported in this release.
- The example uses a 4,096-token context. Keep the complete prompt, including the template, below this limit. Oversized requests fail instead of silently dropping input.
- Every Jina decision starts with a fresh prompt. The server clears the slot after scoring. It uses KV memory within a request. Cross-request prefix reuse can change batch boundaries and shift scores, particularly for close decisions.
- The Jina model exposes only `GET /health` and `POST /v1/systemone`. Keep the server on localhost. To restrict source addresses, set `JINA_ALLOWED_IPS` to a comma-separated list of exact IP addresses without spaces. Use the same binary, hardware, batch sizes and thread settings when comparing probabilities. Other builds and CPUs can produce different floating-point results.

## How the conversion works

Jina AI quantized the routed experts in [the source checkpoint](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c) to NVFP4. Each of the 30 text layers has 128 experts. The router selects eight per token. The C++ converter groups each layer’s weights into two 3D tensors, `gate_up` and `down`. It preserves the four-bit codes, per-block scales and outer scales. Activation arithmetic can differ from the original W4A4 implementation.

The converter appends 267 marker embeddings and stores the trained 267 × 2,816 projection as `output.weight` in FP32. The Gemma 4 graph projects the final normalized hidden state onto those 267 rows. The server selects the requested choice markers, divides their logits by 0.86 and applies softmax.

## Optional conversion from SafeTensors

Skip this section if you downloaded the GGUF. For a fresh conversion, clone the fork and run the build step above. Leave about 42 GiB free for the source and converted files. The conversion script refuses to overwrite an existing `jina.gguf`.

```bash
bash jina/download.sh source
bash jina/convert.sh
sha256sum -c jina/SHA256SUMS
```

The scripts pin the source revision, check the four shards and configuration files, build `jina-convert` and verify the resulting GGUF.

SHA-256 · `3ec32980145dc575a1caaab3e829d34f84636571336cde4133bf27cef2bea321`

## Comparison with the Jina API

We sent the same 12 synthetic cases twice, reversing the option order the second time. The native CPU server and Jina’s hosted `jina-decision-v1` selected the same label in all 24 requests. Both matched the expected label in 18 of 20 scored requests. The two remaining cases had no unique correct answer and were excluded from accuracy. Both systems missed the equality condition in the sum test and changed their choice on one ambiguous case when options were reversed.

The mean total variation distance between the two probability distributions was 0.0141 (half the sum of absolute differences per request, averaged over 24 requests). The largest individual probability difference was 11.04 percentage points. The hosted API does not identify its exact checkpoint and arithmetic in the response. This small test does not establish equivalence to BF16 or to the original GPU implementation. Use the `body` field of each entry in [challenges.json](jina/challenges.json) as the POST body. Preserve key order.

On a second pass the API selected the same 24 labels. The winning probability changed by up to 5.18 percentage points between API calls. The CPU run returned identical probabilities in reverse request order. Using normalized confidence and a threshold of 0.65, the CPU and the API fell on opposite sides in 1 of 24 requests on both passes. In that case both mistook equality for a value below the limit. The CPU confidence was 0.604 and the first API confidence was 0.769.

## Credits and license

[Jina AI](https://huggingface.co/jinaai/jina-decision-v1) trained the model. We repacked the text weights, integrated the decision head and adapted Jina’s prompt formatting from `modeling.py`. The weights, tokenizer and adapted template are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit Jina AI and use the model for noncommercial purposes. The [engine license](https://github.com/usemarkbot/ik_llama.cpp/blob/jina-v2.0.1/LICENSE) is MIT. This is an independent community release.
