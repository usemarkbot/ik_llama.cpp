[Русский](README.ru.md) · [Local predictions](predictions.jsonl) · [Specification](../SPEC.md)

# Russian Razvilka · Jina Decision v1 and FRIDA V2

On 270 matched single-choice questions FRIDA V2 28B A2.5B answered nine more correctly than local Jina. That is a 3.33 percentage point lead on this sample.

| Model | Correct | Accuracy |
|---|---:|---:|
| FRIDA V2 28B A2.5B | 258/270 | 95.56% |
| Jina Decision v1 NVFP4_KS on CPU | 249/270 | 92.22% |
| Jina Decision v1 BF16 | 248/270 | 91.85% |

FRIDA and local Jina were both correct on 244 items. Only FRIDA was correct on 14. Only local Jina was correct on five. Both missed seven, with different wrong labels on one.

Local Jina agreed with the published BF16 prediction on 269 of 270 items. On `emotion_choice-cedr-0118`, BF16 selected «злость». Local Jina picked the reference answer «нет эмоции». A single disagreement does not establish an advantage for NVFP4. The published labels do not measure differences in probability.

## Results by task

Positive differences in the last column favor FRIDA over local Jina.

| Task | Local Jina NVFP4 | FRIDA V2 | Jina BF16 | Difference, pp |
|---|---:|---:|---:|---:|
| domain18 | 25/27 (92.59 %) | 26/27 (96.30 %) | 25/27 (92.59 %) | 3.70 |
| emotion_choice | 26/27 (96.30 %) | 25/27 (92.59 %) | 25/27 (92.59 %) | -3.70 |
| entity_sentiment | 22/27 (81.48 %) | 25/27 (92.59 %) | 22/27 (81.48 %) | 11.11 |
| grnti28 | 25/27 (92.59 %) | 26/27 (96.30 %) | 25/27 (92.59 %) | 3.70 |
| intents60 | 27/27 (100.00 %) | 27/27 (100.00 %) | 27/27 (100.00 %) | 0.00 |
| oecd29 | 27/27 (100.00 %) | 26/27 (96.30 %) | 27/27 (100.00 %) | -3.70 |
| sentiment3 | 27/27 (100.00 %) | 25/27 (92.59 %) | 27/27 (100.00 %) | -7.41 |
| sentiment_film3 | 21/27 (77.78 %) | 25/27 (92.59 %) | 21/27 (77.78 %) | 14.81 |
| task_type35 | 25/27 (92.59 %) | 26/27 (96.30 %) | 25/27 (92.59 %) | 3.70 |
| topics6 | 24/27 (88.89 %) | 27/27 (100.00 %) | 24/27 (88.89 %) | 11.11 |

## Method

The short [Razvilka](https://huggingface.co/datasets/artemsnegirev/razvilka) split contains 735 items. From its 500 `choice` items we selected 27 per task, shuffling within each task with a shared random seed of 24122026. [predictions.jsonl](predictions.jsonl) records the exact IDs and request order. Each request retained the original option order. All 270 predictions count toward accuracy, with one scored pass per item.

The local run used the native v2.0 build and [v2.0 GGUF](../SHA256SUMS.v2.0). Settings on two Xeon E5-2690 v4 processors were 24 CPU threads, `-fa off -np 1 -c 4096 -b 256 -ub 256` and no prefix reuse. Three control requests repeated on v2.1 produced identical labels and probabilities. We separately checked all 475,536 input token IDs across 735 prompts against the reference preprocessing. That check measures input parity only.

The median per-request rate was about 93 input tokens/s. This divides the input token count by elapsed time for each response. Over all 169,969 tokens, including periods of concurrent load, aggregate throughput was about 70 input tokens/s. There are no generated tokens.

We matched IDs against the published [FRIDA predictions](https://github.com/ai-forever/FRIDA/blob/2ffa799f858f64edbc09508bf287a40e830864b8/benchmarks/razvilka/results/frida_28b/default.jsonl) and [Jina BF16 predictions](https://github.com/ai-forever/FRIDA/blob/2ffa799f858f64edbc09508bf287a40e830864b8/benchmarks/razvilka/results/jina_decision_v1/default.jsonl) using the [shared scorer](https://github.com/ai-forever/FRIDA/blob/2ffa799f858f64edbc09508bf287a40e830864b8/benchmarks/razvilka/razvilka_eval.py). To verify, select these same 270 IDs in the dataset and in each predictions file. Compare the selected key against the reference. The local JSONL contains only local predictions and measurements.

## Full published runs

| Split | FRIDA V2 28B | Jina v1 BF16 |
|---|---:|---:|
| Short text | 695/735 (94.56%) | 671/735 (91.29%) |
| Long text | 3252/4603 (70.65%) | 3146/4603 (68.35%) |
| Images | 3264/4030 (80.99%) | Unsupported |

Source — [FRIDA results index](https://github.com/ai-forever/FRIDA/blob/2ffa799f858f64edbc09508bf287a40e830864b8/benchmarks/razvilka/results/index.json). Local NVFP4 accuracy was measured on the sample above.

## Separate hosted API comparison

Local and hosted Jina picked the same label on all of the first 100 questions. Both scored 93/100. We averaged three hosted probability distributions per question. Local winning probabilities were higher on 96 items. The mean absolute gap was 2.23 percentage points. At a `confidence` threshold of 0.65 the acceptance decision differed on five items. This threshold was used only for analysis. The hosted backend precision is unknown.
