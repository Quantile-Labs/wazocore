<p align="center"><a href="https://quantilelabs.com/wazocore/"><img src="assets/wazocore-header.gif" alt="WazoCore: Nigeria's N-ATLaS, made faster and lighter for Yoruba, Hausa and Igbo. The same Yoruba sentence takes 60 tokens in N-ATLaS and 36 in WazoCore." width="100%"></a></p>

![The same passage streamed by the base model and by WazoCore in Yoruba, Hausa and Igbo](assets/demo.gif)

<sub>The same FLORES-200 passage in Yoruba, Hausa and Igbo. Replay of real tokenisations, streamed at the decode speed measured in llama.cpp on an Apple M4 CPU (8 tokens per second), shown at 2× speed. Text colour alternates at each token boundary.</sub>

WazoCore is an 8B language model for Yoruba, Hausa and Igbo, adapted from N-ATLaS, Nigeria's open language model. It extends the base vocabulary with 15,000 tokens for the three languages, reducing token counts by roughly a third and accelerating generation 1.6 to 1.7 times on commodity hardware. It ships as full-precision Transformers weights and a GGUF compatible with llama.cpp, LM Studio and any OpenAI-compatible stack.

**Latest release: v13.** Mathematical reasoning matches the base model, and translation quality is maintained or improved in all three languages. [Release notes](https://github.com/Quantile-Labs/wazocore/releases/tag/v13) · [Model](https://huggingface.co/quantile-labs/WazoCore-8B)

**Developed by** [Quantile Labs](https://quantilelabs.com/): Africa's open AI models, made smarter, faster and lighter.

- **Faster generation**: the same response takes 58 to 62% of the time, because each token carries more of a word. Per-token decoding throughput is unchanged; the gain comes entirely from shorter sequences.
- **Lower serving cost**: a response requires a third fewer tokens. A 5,000-word health leaflet in Yoruba falls from about 14,350 tokens to 9,550.
- **Longer effective context**: the 8,092-token window holds 8.8 pages of Yoruba instead of 5.6.
- **Drop-in compatibility**: same file format, chat template and API. All 128,256 original tokens keep their ids and exact embeddings.

## Results

| WazoCore v13 vs base model | Yoruba | Hausa | Igbo |
|---|---|---|---|
| Tokens per word | 2.87 → 1.91 | 2.12 → 1.34 | 2.53 → 1.56 |
| Generation speed-up (words/s), laptop CPU | 1.63× | 1.61× | 1.72× |
| ΔchrF++, English → X, Q4_K_M | +3.4 (+2.2, +4.6) | −0.6 (−1.4, +0.3) | +0.1 (−1.3, +1.3) |
| ΔchrF++, English → X, held-out | +2.2 (+1.6, +2.8) | −0.4 (−0.9, 0.0) | +0.1 (−0.5, +0.7) |
| ΔchrF++, X → English, held-out | +0.2 (−0.4, +0.7) | −0.1 (−0.5, +0.4) | +0.9 (+0.5, +1.4) |
| AfriMGSM accuracy (WazoCore / base) | 37.2 / 33.6 | 40.4 / 38.8 | 25.6 / 28.0 |
| AfriXNLI accuracy (WazoCore / base) | 52.3 / 57.7 | 54.2 / 57.5 | 53.0 / 58.8 |

Speed is a paired, interleaved benchmark in llama.cpp (Q4_K_M, Apple M4 CPU, 20 prompts per language), measured with the v6 release, which shares v13's tokenizer and token efficiency. Translation is chrF++ against human references with 95% paired-bootstrap intervals, on 250 NTREX-128 sentences for the quantised file and on 1,497 held-out sentences per language at full precision. Reasoning is IrokoBench, zero-shot, at full precision. No test sentence is trained on.

## Method

The method is described in the WazoCore paper (Quantile Labs).

## Get started

Download the GGUF from [Hugging Face](https://huggingface.co/quantile-labs/WazoCore-8B) and serve it with llama.cpp (or load it in LM Studio and start its server):

```sh
hf download quantile-labs/WazoCore-8B WazoCore-8B.Q4_K_M.gguf --local-dir .
llama-server -m WazoCore-8B.Q4_K_M.gguf -c 4096 --port 8080
```

Call it with any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="local")
reply = client.chat.completions.create(
    model="wazocore",
    messages=[{"role": "user", "content": "Translate into Hausa: The clinic opens at eight in the morning."}],
)
print(reply.choices[0].message.content)
# Asibitin yana bude daga karfe takwas na safe.
```

It runs offline on a laptop with 8 GB of memory or more.

## Model card

Intended use, results, limitations and licence terms: [release/MODEL_CARD.md](release/MODEL_CARD.md).

## Roadmap

- **Reasoning**: further gains in natural-language inference.
- **More languages**: Nigerian Pidgin and Fulfulde next, then other African languages that pay the same token tax.
- **Distribution**: Ollama and the LM Studio catalogue, and a technical report.

## Citation

```bibtex
@misc{quantilelabs2026wazocore,
  title        = {WazoCore: In-Place Vocabulary Expansion for Yoruba, Hausa and Igbo},
  author       = {Adeniyi, Kayode},
  year         = {2026},
  organization = {Quantile Labs},
  howpublished = {\url{https://github.com/Quantile-Labs/wazocore}}
}
```

## Licence and attribution

The code in this repository is released under the [Apache License 2.0](LICENSE).

The model weights are a derivative of N-ATLaS and are released under the N-ATLaS Open-Source Research and Innovation License as "WazoCore Powered by Awarri."; see the [model card](release/MODEL_CARD.md). N-ATLaS is an initiative of the Federal Ministry of Communications, Innovation and Digital Economy, and powered by Awarri Technologies.

Thanks to FLORES-200 and NTREX-128; Google's SMOL translations; Wikipedia in Yoruba, Hausa and Igbo; and llama.cpp.
