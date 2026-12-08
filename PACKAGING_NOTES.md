# Scope and implementation notes

This artifact supports review of the BEACON main method and a small synthetic
offline run. It is not an archive of all paper experiments.

| Component | Standalone packaging treatment |
|---|---|
| Conditional information gain and memory | Core computation retained, including exact-text deduplication and committed-history integrity checks. |
| Question selection | Main-method kernel regression, trend, shrinkage and repetition penalty retained; unused experiment dispatch removed. |
| Sentence processing | Used sentence/token splitting and vector serialization helpers extracted; unrelated historical reward implementations omitted. |
| Candidate construction and rewriting | Pool, relation templates, prompt, ID checks, durable caching and deployed output-schema constraint retained. |
| Parsing and graph maintenance | Required support modules retained; P11 extraction prompt and the main-method local normalization branch selected. Failed extraction now propagates an error rather than an empty success. |
| Execution | Standalone entry point and direct OpenAI client factory replace cluster-specific startup; target is supplied as an answer-text callback. |
| Example domain | Public domain description, schema, three seeds and the two schema-gate fields consumed at runtime retained; preparation-attempt diagnostics omitted. |
| Verification | Synthetic demonstration, small correctness/recovery tests and an optional cached-model runtime check included; no historical target answers or experimental result archive. |

Internal source-tree paths, development dates and hashes of unpublished source
snapshots are not included. The packaged files have their own integrity hashes
in `SHA256SUMS`. Algorithm version strings, standard dependency names and the
specified public model revision remain because they identify required behavior
and model inputs. Anonymization itself did not rename algorithms or change their
math. A subsequent runtime review removed unused legacy query-generation,
alternate-normalization, gateway/audit and interface code, and corrected the
extraction-error handling described above. Seven checked core numerical/pool
definitions remain structurally identical to the original implementation.

The original support-module names do not constitute comparative-baseline
experiments. Substitute-RAG evaluation, ablations, defenses, parameter sweeps,
multi-generator studies, plotting and paper-table aggregation are outside scope.
