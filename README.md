# 🔎 Grounded RAG: Knowing When Not to Answer

> A documentation Q&A assistant that cites every claim and declines when the documents do not support an answer.

[![ci](https://github.com/MAJIIDMN/RAG-say-no/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/RAG-say-no/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

The pipeline, metrics, CLI and API come from [ragkit](https://github.com/MAJIIDMN/ragkit), a separate
reusable toolkit pinned to a tag in `pyproject.toml`. This repository holds the experiment: the
FastAPI docs preprocessing, the base config, the E001–E007 variants, the eval set and the results.

**Demo:** TBD. `docs/images/demo.gif` gets recorded once variant E006 runs on the FastAPI docs.

## Problem

A typical RAG system still answers when the retrieved passages do not contain the answer. The answer
sounds confident and is made up. On technical documentation that is worse than "I don't know",
because people copy the code. This project measures two things at once: how often the system answers
a question the documents cannot answer, and how often it refuses a question they can.

A real example from the baseline without abstention on ragkit's toy corpus. The corpus never mentions
RabbitMQ, yet the baseline answers:

```text
$ ragkit ask "Can Quokka use RabbitMQ as a broker?" -c configs/toy.yaml   # in the ragkit repo
A worker can listen on several queues by listing them, for example `quokka worker emails reports`.
  [1] Workers https://quokka.example/docs/workers/
```

## Results

FastAPI eval set: TBD (target 150–300 questions, 25–30% unanswerable; protocol in
[docs/architecture.md](https://github.com/MAJIIDMN/ragkit/blob/main/docs/architecture.md#eval-protocol)). Every cell below will come from
`make ablation` and `make report`; none has been measured yet.

| Variant | Context recall@5 | Faithfulness | Correctness | Abstention F1 | Over-refusal | p95 latency |
|---|---|---|---|---|---|---|
| Dense only (E002) | TBD | TBD | TBD | – | – | TBD |
| + BM25 (RRF) (E003) | TBD | TBD | TBD | – | – | TBD |
| + Reranker (E004) | TBD | TBD | TBD | – | – | TBD |
| + Abstention (E005) | TBD | TBD | TBD | TBD | TBD | TBD |
| + Claim verification (E006) | TBD | TBD | TBD | TBD | TBD | TBD |

Coverage vs accuracy curve (`docs/images/coverage_accuracy.png`): TBD, made with
`ragkit plot <run-dir>` from the E005 run.

**Smoke test on sample data, not a final result.** ragkit's toy corpus has 3 fictional pages; its `test`
split has 6 questions, 2 of them unanswerable:

| Config | Coverage | Correctness | Accuracy (answered) | Over-refusal | Unanswerable answered | CRAG score |
|---|---|---|---|---|---|---|
| `toy`, score gate off (`make eval`) | 1.000 | 0.750 | 0.750 | 0.000 | 1.000 | 0.000 |
| `toy-tuned`, threshold 0.625 picked on `calib` (`make tune`) | 0.333 | 0.500 | 1.000 | 0.500 | 0.000 | 0.667 |

These rows (run in the ragkit repo with `make eval` and `make tune`) only show that the pipeline,
the metrics and calib-only tuning work.
The trade-off already shows: the gate stops both made-up answers and also refuses half of the
answerable questions.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve<br/>BM25 / dense / hybrid RRF]
    R --> RR[Rerank<br/>none / lexical / cross-encoder]
    RR --> G1{Top score ≥ τ?}
    G1 -- no --> A[Abstain + reason]
    G1 -- yes --> GEN[Generate<br/>structured claims + quotes]
    GEN --> G2{Status answered?}
    G2 -- no --> A
    G2 -- yes --> V[Verify<br/>verbatim quote / LLM]
    V --> G3{Any claim<br/>supported?}
    G3 -- no --> A
    G3 -- yes --> ANS[Answer + cited URLs]
```

- **Retrieve:** BM25 (`bm25s`), dense (bge-small-en-v1.5), or both fused with Reciprocal Rank Fusion
  (k = 60).
- **Rerank:** cross-encoder ms-marco-MiniLM-L6-v2 with a sigmoid score in [0, 1], so the score can
  serve as a threshold.
- **Abstention gates:** a rerank score threshold picked on `calib`, an optional LLM
  context-sufficiency check, and the generator's `insufficient_context` status.
- **Generate:** the LLM returns structured JSON with claims, passage IDs and quotes. An extractive
  baseline without an LLM covers CI.
- **Verify:** claims whose quote is not verbatim in the cited passage are dropped.

Each stage is picked in config (`{impl: name, ...params}`), not by editing the pipeline. The design
decisions and their alternatives are in [docs/architecture.md](https://github.com/MAJIIDMN/ragkit/blob/main/docs/architecture.md).

## Contents

[Quickstart](#quickstart) · [Configuration](#configuration) · [Data](#data) ·
[Evaluation](#evaluation) · [Repo layout](#repo-layout) · [Development](#development) ·
[Technical decisions](#technical-decisions) · [Limitations](#limitations) · [Roadmap](#roadmap)

## Quickstart

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/) 0.13 or newer. `make setup` installs
ragkit from its git tag.

```bash
git clone git@github.com:MAJIIDMN/RAG-say-no.git && cd RAG-say-no
make setup        # ragkit with the llm, evals and api extras; copies .env.example to .env
make lint test    # ruff + pytest: the configs load, the preprocessing script works
make data         # sparse clone of FastAPI at the pinned commit, then preprocess
make eval         # E001: BM25 + extractive answer, no model download or API key
```

For real models and the full ablation:

```bash
make setup-ml     # + sentence-transformers and CPU torch
# set LLM_MODEL and LLM_API_KEY in .env, then:
make ablation SPLIT=test
make report
make serve CONFIG=configs/experiments/E006_verify.yaml   # POST /ask, GET /health on :8000
```

## Data

| Corpus | Source | License | Size |
|---|---|---|---|
| FastAPI (`data/processed/fastapi/`) | `docs/en/docs` at github.com/fastapi/fastapi, commit `315f093f` | MIT | 124 pages, 1,004 chunks (`markdown_heading`, 400 tokens) |

`make data` runs `scripts/prepare_fastapi_docs.py`: a sparse clone, the `{* ... *}` code samples
inlined, HTML and anchors removed, `title` and `url` front matter written. The changelog,
`reference/` and community pages are skipped (34 files). Neither raw nor processed data is
committed. Details in [data/README.md](data/README.md).

Eval sets are JSONL with `dev` (prompts and chunking), `calib` (threshold only) and `test` (reporting
only) splits. Questions from the same page always share a split. Relevance comes from `evidence`,
verbatim spans of the documents, so an eval set stays valid when chunking changes. Check one with:

```bash
uv run --no-sync ragkit evalset check -c configs/base.yaml -e evals/datasets/fastapi.jsonl
```

## Evaluation

| Metric | Definition |
|---|---|
| Recall@k, MRR | Share of gold `evidence` spans in the top-k candidates; rank of the first hit |
| Context recall | Share of gold `evidence` spans that reach the generator |
| Faithfulness | Share of claims supported by the passages they cite, per the LLM judge |
| Citation precision | Share of quotes found verbatim in the cited passage |
| Correctness | Answerable questions that got a correct answer, per the judge; a refusal counts as a miss |
| Accuracy (answered) | Correct answers per the judge, among answerable questions that got an answer |
| Coverage | Share of all questions that got an answer |
| Abstention P/R/F1 | The positive class is "should refuse" |
| Over-refusal | Answerable questions that were refused |
| Unanswerable answered | Unanswerable questions that still got an answer (hallucination risk) |
| CRAG score | Correct answer or correct refusal +1, refusing an answerable question 0, wrong or made-up answer −1 |
| AURC | Area under the risk–coverage curve, ordered by confidence |

Each run writes `runs/<time>_<config>_<split>/` with `config.yaml`, `predictions.jsonl`,
`metrics.json` (including git commit, corpus digest and source, prompt version and model) and,
when the score gate is off, `curve.json`. `ragkit tune` reads only the `calib` split, replays the score gate at every threshold
and writes `configs/tuned/<config>.yaml`. `make report` builds the ablation table from the newest
run per config. The `lexical` judge is an offline proxy only; LLM judge numbers get reported only
after an audit against 50 hand labels.

## Repo layout

```text
configs/             base.yaml (FastAPI defaults), experiments/E001–E007
data/                raw/ and processed/ (not committed); see data/README.md
evals/datasets/      JSONL eval sets
scripts/             FastAPI docs preprocessing
tests/               config and preprocessing tests
```

## Development

```bash
make hooks        # install pre-commit (ruff, YAML/TOML checks, private key detection)
make lint test
```

Stage implementations, prompts and metrics belong in [ragkit](https://github.com/MAJIIDMN/ragkit)
when they help every project ([extending guide](https://github.com/MAJIIDMN/ragkit/blob/main/docs/extending.md));
a FastAPI-only stage goes in a package here, loaded with `plugins:`.

## Technical decisions

[docs/architecture.md](https://github.com/MAJIIDMN/ragkit/blob/main/docs/architecture.md) explains the pipeline, the seams and each default with
the alternative it beat: an own package over LangChain/LlamaIndex, brute-force numpy over a vector
DB, heading-aware chunking, small CPU models, RRF with k = 60, layered abstention, verbatim quote
checks, a thin structured-output client over LiteLLM/instructor, and own metrics over Ragas/DeepEval.

## Limitations

- The FastAPI eval set does not exist yet, so there are no results. ragkit's toy eval set has 18
  questions and shows only that the code works.
- The extractive baseline picks the sentence with the most query words. On the toy set it answers
  the timeout question with the retry sentence because the scores tie, and it answers unanswerable
  questions.
- The `lexical` reranker score is a weak confidence signal: on the toy set the threshold from
  `calib` refuses half of the answerable `test` questions. The score gate is meant for cross-encoder
  scores, which are not measured yet.
- The `lexical` judge is a proxy; the LLM judge has not been audited against hand labels.
- Nothing warns when the judge falls back to the generator model, so the LLM judges its own
  answers unless `JUDGE_MODEL` is set.
- Only `ragkit ingest` checks the corpus digest. `ask`, `eval` and `serve` use the cached index
  as is; each run records the digest the index was built from.
- A refusal says what is missing, but does not suggest a related page.
- Brute-force numpy index with a single vector store adapter.
- English documentation and single-turn Q&A only.

## Roadmap

- [x] Generic pipeline with stages swapped through config
- [x] Offline baseline, toy eval set, metrics, calib-only tuning, ablation table
- [x] FastAPI docs preprocessing at a pinned commit
- [x] CLI, FastAPI service, Docker, CI (now in ragkit)
- [ ] FastAPI eval set of 150–300 questions (dev/calib/test)
- [ ] E001–E004: baseline, dense + LLM, hybrid, reranker
- [ ] E005: abstention with the threshold from `calib`; E007: fixed chunking
- [ ] E006: claim verification; audit the LLM judge on 50 hand labels
- [ ] Eval report, demo GIF, case study

## Related projects

- `evals-llmops/eval-harness-ci-gate`: plugs into this repo as a CI gate on eval metrics.
- `rag/visual-document-rag`, `rag/graphrag-hybrid-search`, `rag/indonesian-multilingual-rag`:
  planned to build on `ragkit`.

## License

Code is MIT licensed ([LICENSE](LICENSE)). The FastAPI documentation is MIT licensed and is not
included in the repo. Default models: BAAI/bge-small-en-v1.5 (MIT) and
cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0), downloaded on first use.

## Acknowledgements

- Cormack, Clarke and Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual
  Rank Learning Methods*.
- Yang et al. (2024), *CRAG: Comprehensive RAG Benchmark*, for the 1/0/−1 scoring scheme.
- Geifman and El-Yaniv (2017), *Selective Classification for Deep Neural Networks*, for the
  risk–coverage curve.

## Contact

GitHub: [MAJIIDMN](https://github.com/MAJIIDMN)
Email: [Majiid](mailto:muhammadnurmajiid22@gmail.com)
