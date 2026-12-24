[Русская версия](README.ru.md) · [Upstream README](README.upstream.md)

# Jina Decision v1 on CPU · NVFP4_KS GGUF

[Hugging Face](https://huggingface.co/usemarkbot/jina-decision-v1-NVFP4-GGUF) · [GitHub](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v1.0.0/jina) · [Jina AI](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c)

Choose a label from a list and get a probability for each option. For example, route a duplicate charge to billing. The model scores the supplied labels in one forward pass and generates zero output tokens.

This community conversion of [Jina AI’s NVFP4 checkpoint](https://huggingface.co/jinaai/jina-decision-v1-nvfp4/tree/61504911ac405c3767a2c797e71de1363280682c) needs **both** `jina.gguf` (16.52 GiB) and `marker_head.npy` (2.87 MiB). The GGUF holds the Gemma 4 MoE text model. The separate FP32 matrix turns its final hidden state into decision scores. Use the included server for this step.

## Why ik_llama.cpp?

Our entire inference workload runs on CPUs. We chose [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) for its focus on CPU throughput, particularly optimized matrix multiplication for quantized weights. On our dual Xeon server, request latency matters more than fitting the model into RAM.

## Porting Jina to the engine

[ik_llama.cpp at 5f857f3](https://github.com/ikawrakow/ik_llama.cpp/tree/5f857f39f1c5cedcbc6c9d7c1939386cd20e6796) already had the Gemma 4 graph, [AVX2 kernels for NVFP4_KS](https://github.com/usemarkbot/ik_llama.cpp/blob/jina-v1.0.0/ggml/src/iqk/iqk_gemm_legacy_quants.cpp#L3822) and an API for reading hidden states. That let us keep the original four-bit expert weights and add a small adapter in `jina/`. We did not benchmark other engines head to head.

## Build and run

Use Linux x86-64, Python 3.12 with venv, Git, curl, CMake, GCC/G++ with OpenMP, make and sha256sum. Allow 32 GiB of RAM and 22 GiB of free disk as a starting point. Build on the target CPU because the build uses native instructions. Set `JOBS=2` for a smaller build. Choose a thread count that fits your CPU.

```bash
git clone --depth 1 --branch jina-v1.0.0 https://github.com/usemarkbot/ik_llama.cpp.git
cd ik_llama.cpp
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r jina/requirements.txt
bash jina/build.sh
bash jina/download.sh
JINA_THREADS=24 bash jina/run.sh
```

The download script checks SHA-256 for the model, head, tokenizer and decision config. If a check fails, remove the named file and rerun the download. The server listens only on loopback. Keep the first terminal open. Stop with Ctrl+C.

## Try a decision

Open a second terminal in the parent directory of the clone.

```bash
cd ik_llama.cpp
source .venv/bin/activate
curl -fsS http://127.0.0.1:8098/health
curl -fsS http://127.0.0.1:8098/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @jina/example.json
python jina/test.py
```

The example sends this request.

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

Expect `answers.route.choice` to be `billing`. The chosen label’s probability is `confidence`. All label probabilities appear in `answers.route.probabilities`. The test repeats the request to exercise the prefix cache and checks that an empty question set returns HTTP 400.

**Scope.** One `choice` question per request, 2–255 options, 4,096 tokens including the template, 128 KiB maximum JSON body. Requests run one at a time. This adapter does not implement score, yes/no or multi-question modes. Do not expose the unauthenticated server to the Internet.

## What changed

- For each of 30 layers, the converter groups 128 experts into two 3D tensors, `gate_up` and `down`. It rearranges packed nibbles and preserves block scales and the outer scale. The conversion preserves the quantized expert weights. This does not imply the same activation precision as the original W4A4 runtime.
- The converter appends 267 marker embeddings to the original vocabulary. It exports the 267 × 2,816 decision head separately. The tokenizer and temperature settings come from Jina AI.
- `jina.cpp` reads the last normalized 2,816-element vector before the language model head. It reuses 256 matching system tokens and removes the request suffix. `serve.py` selects the applicable rows, divides scores by the choice temperature and applies softmax.

## Reproduce the conversion

Optional. In a fresh clone, run the setup through the build step above. Skip the model download and server startup. Allow at least 42 GiB of free disk for the source and converted files. The converter replaces any existing output files.

```bash
bash jina/download.sh source
OPENBLAS_NUM_THREADS=1 python jina/convert.py
sha256sum -c jina/SHA256SUMS
```

The source script pins the upstream revision and checks all four SafeTensors shards. If the final hashes match, start the server with the same run command.

## CPU measurements

The physical host has two Xeon E5-2690 v4 processors (28 physical cores, 56 hardware threads) and 256 GB RAM. The VM has 28 vCPUs. We ran Jina with **24 CPU threads and no GPU**. Across 23 service requests, median latency was 3.29 s for inputs of up to 600 tokens (17 requests) and 8.62 s for 601–1,200 tokens (6 requests). In a separate 14-request replay, caching the shared prefix reduced total time from 92.26 to 73.16 s (20.7%). See [raw timings for the 14-request replay](https://github.com/usemarkbot/ik_llama.cpp/tree/jina-v1.0.0/jina/bench). These small samples measure latency. We have not established numerical parity with the original implementation.

## Attribution and license

Jina AI trained [Jina Decision v1](https://huggingface.co/jinaai/jina-decision-v1). We converted the NVFP4 text weights, separated the head and adapted prompt serialization from `modeling.py`. The model, tokenizer, configuration and adapted prompt are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use them for noncommercial purposes and credit Jina AI. The [engine license](https://github.com/usemarkbot/ik_llama.cpp/blob/jina-v1.0.0/LICENSE) is MIT. This is an independent community release.
