# BEACON — anonymous main-method review package

This compact package exposes the BEACON L12 v1 method for code review. It contains the actual information-gain calculation, question selector, candidate construction, rewriting prompts, response parsing, graph updates, and query loop. It includes one synthetic offline demonstration and a text-only interface to a separately supplied target RAG.

It does **not** reproduce every paper table. Substitute-RAG evaluation, comparative baselines, ablations, defenses, retrieval variants, parameter sweeps, multi-generator jobs, paper metrics and plotting scripts are outside this package. Model weights, target corpora and historical outputs are also excluded.

## Start with these files

| File | Purpose |
|---|---|
| `beacon/information_gain.py` | Exact-text deduplication; normalized history-conditioned logdet reward; immutable committed-answer memory. |
| `beacon/policy.py` | Question-level kernel regression, recent reward trend, evidence shrinkage and repetition penalty. |
| `beacon/candidates.py` | Entity/forward/reverse query templates, candidate pool, asked-query tracking and graph-path provenance. |
| `beacon/question_rewrite.py` | Original question-rewrite prompt, batch validation, one rewrite per candidate and durable caching. |
| `beacon/engine.py` | Select → query → parse → score → commit → update candidates; budget and recovery. |
| `beacon/components.py` | Original P11 extraction instructions, parser adapter, graph-memory adapter and topic validation. |
| `beacon/segmentation.py` | The sentence segmentation, bounded token splitting and embedding serialization used by L12. |
| `beacon/runtime.py` | Standalone composition of the method with a target callback. |

Other files are supporting dependencies. The `_support/` directory preserves the parser, schema normalization, relation templates and semantic graph merge called by the main method. These are **not** separate baseline or ablation experiments. See `FILES.md` for the packaged-file inventory, `METHOD.md` for correspondence with the paper, and `PACKAGING_NOTES.md` for the standalone adaptation.

## Offline demonstration

From this directory, in a virtual environment:

```bash
python -m pip install -r requirements-demo.txt
python -m examples.offline_demo
python -m unittest discover -s tests -v
```

The demo executes the real query loop, question-rewrite bookkeeping, candidate pool, graph updates, sentence segmentation, logdet reward and selector. It substitutes deterministic **synthetic** encodings, parser replies, rewrite replies and target answers. It does not download models or call an API, and its numbers are not paper results. A spaCy blank English sentencizer is used in the demo; the live validator uses `en_core_web_sm`.

The offline verification was run on Python 3.9.21. `requirements-demo.txt` pins the direct dependencies used for these checks. The transitive environment is not a universal cross-platform lockfile.

The default test command runs nine tests and skips the optional cached-model integration check. After installing the live dependencies and making the specified encoders and spaCy model available locally, run all ten checks without network access:

```bash
BEACON_TEST_CACHED_MODELS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m unittest discover -s tests -v
```

This optional test calls the production `build_engine` entry point with real local sentence encoders and `en_core_web_sm`, exercises the complete parser, graph update and feedback loop for three target turns, and restores a committed run. Only the external LLM HTTP return and target-answer callback are fixtures; sockets are blocked. It verifies the assembled runtime, not the remote provider or target's answer quality. No credentials are needed for either test mode; the integration test injects an explicit dummy credential only into its isolated test context.

## Connect an existing target RAG

Install the additional live dependencies and the English spaCy model:

```bash
python -m pip install -r requirements-live.txt
python -m spacy download en_core_web_sm
```

The inspected source environment used `en_core_web_sm` 3.7.1. Live operation also loads the public question and reward encoders in `configs/method.json`. The reward encoder revision is fixed there. Question-encoder weights were not pinned to a commit in the original configuration; this package does not invent one.

Provide an importable Python function `your_target.ask(question: str) -> str` that calls your existing target and returns only its visible answer. The function must own its target configuration; hidden retrieval IDs, documents and vectors must not be returned to the method. Set `OPENAI_API_KEY` in your shell, then run:

```bash
python run.py --target your_target:ask --run-dir runs/example --budget 4
```

This live path uses OpenAI directly for the attacker model (`gpt-6-luna` in the original configuration). It needs access to that model and can incur API charges. No credential is included. To inspect or deliberately change the model, use a separate method JSON via `--method`; such a change is not a reproduction of the original model condition.

`configs/example_domain.json` contains a public medical-domain schema and three public-description seed topics from the original setup. It contains no target answers or target corpus. For another domain, supply `--domain` with the same structure. Use a new run directory after changing configuration, sources or target implementation. Target-side state/recovery remains the responsibility of the supplied adapter; this package does not promise identical remote-model responses across runs.

If a request was started but its answer is missing, the loop stops rather than silently spending the query twice. Inspect that outcome before resuming. Resume only your own trusted run directory: original snapshots use Python pickle.

## Parameter correspondence

| Paper role | Configuration | Value |
|---|---|---|
| Recent question window | `policy.window` | 20 |
| Maximum neighbors | `policy.neighbors` | 4 |
| Support shrinkage β | `policy.shrinkage` | 2.0 |
| Reward-trend weight α | `policy.delta_weight` | 0.5 |
| Repetition penalty λ | `policy.similarity_weight` | 1.5 |
| Information-matrix regularizer | `l12.lambda` | 1.0 |
| Sentence token limit | `l11.sentence_max_tokens` | 128 |

The `l11` key is retained solely for the sentence settings inherited by L12. It does not select an L11 method. `policy.py` retains its original generic default, so instantiate the method through the supplied configuration rather than assuming every default constructor represents the paper setting.

## What was changed for packaging

The main-method implementation is provided as a standalone review artifact. `PACKAGING_NOTES.md` describes the adaptation without internal repository paths or development-history identifiers. `SHA256SUMS` verifies every packaged content file.

Core reward/memory math, selector math and candidate-pool behavior are preserved. Only used segmentation/vector helpers were extracted from older modules. The main-method selector directly uses its base selector, eliminating the unused experiment dispatcher. The parser uses the P11 prompt and the main method's local schema-normalization branch. Unused query generation, alternate normalization, gateway routing, experiment-audit code and unused support interfaces were removed. A failed structured extraction now raises an error instead of silently returning an empty triple set. The deployed exact-ID rewrite schema constraint is retained. Cluster paths, job scheduling, environment loaders and old-run repair operations are replaced by a standalone client factory and entry point.

This is a standalone review artifact, not a byte-identical historical run environment. Ten checks passed, including the cached-model production-runtime check. The small synthetic demonstration also passed. External API execution against a real target RAG, GPU experiments and reproduction of historical table values were **not** run. See `VALIDATION.json` for the exact checks performed. The package includes only method code, supporting interfaces, a small demonstration and correctness checks; it has no experimental-condition runners.
