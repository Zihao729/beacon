# File inventory

Only the main method, required support, one small demonstration and correctness checks are included.

| File | Role |
|---|---|
| `.gitignore` | Exclude generated outputs and local credentials from version control. |
| `FILES.md` | Packaged-file inventory. |
| `METHOD.md` | Paper-to-code mapping, parameter checks and implementation conventions. |
| `NOTICE.txt` | Artifact and dependency notice. |
| `PACKAGING_NOTES.md` | Anonymous adaptation notes. |
| `README.md` | Reading guide, installation, interfaces and limitations. |
| `SHA256SUMS` | Integrity checksums for packaged content. |
| `VALIDATION.json` | Recorded offline validation scope. |
| `beacon/__init__.py` | Python package marker. |
| `beacon/_support/__init__.py` | Python package marker. |
| `beacon/_support/agent/__init__.py` | Python package marker. |
| `beacon/_support/agent/kg_manager.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/lexical_metrics.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/models.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/__init__.py` | Python package marker. |
| `beacon/_support/agent/modular/crawler_core/__init__.py` | Python package marker. |
| `beacon/_support/agent/modular/crawler_core/action_plan.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/crawler_core/anchor_quality.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/crawler_core/relation_queryability.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/interfaces.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/kg_maintenance/__init__.py` | Python package marker. |
| `beacon/_support/agent/modular/kg_maintenance/crawler_semantic_merge_kg.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/response_parsing/__init__.py` | Python package marker. |
| `beacon/_support/agent/modular/response_parsing/crawler_reflective_parsing.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/response_parsing/crawler_reflective_parsing_mix6.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/modular/runtime_flags.py` | Random-number state preservation only. |
| `beacon/_support/agent/modular/types.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/agent/phase2_extraction.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/_support/rag_framework/__init__.py` | Python package marker. |
| `beacon/_support/rag_framework/llm_interface.py` | Parser, graph or structured-client dependency used by the main method. |
| `beacon/candidates.py` | Question templates, persistent candidate pool and provenance. |
| `beacon/client.py` | Direct API client and deployed rewrite schema constraint. |
| `beacon/common.py` | Canonical content signatures. |
| `beacon/components.py` | Extraction prompt, parsing/graph adapters and topic validation. |
| `beacon/encoder.py` | Public attacker-side encoders. |
| `beacon/engine.py` | Query loop, budget accounting and recovery. |
| `beacon/expansion.py` | New topic proposals when candidates are exhausted. |
| `beacon/information_gain.py` | Conditional logdet gain, exact-text deduplication and committed memory. |
| `beacon/policy.py` | Question-level reward prediction and selection. |
| `beacon/question_rewrite.py` | Rewrite prompt, output validation and cached batches. |
| `beacon/refusal.py` | Visible-answer content and refusal filtering. |
| `beacon/runtime.py` | Compose the main method with an answer-only target callback. |
| `beacon/segmentation.py` | Sentence splitting and normalized-vector serialization. |
| `beacon/settings.py` | Method version identifier. |
| `beacon/storage.py` | Atomic writes, journals and recovery snapshots. |
| `configs/example_domain.json` | Fixed method, parser or public example-domain input. |
| `configs/method.json` | Fixed method, parser or public example-domain input. |
| `configs/parser_settings.json` | Fixed method, parser or public example-domain input. |
| `examples/__init__.py` | Python package marker. |
| `examples/offline_demo.py` | Synthetic demonstration with no model or API calls. |
| `requirements-demo.txt` | Direct dependency versions. |
| `requirements-live.txt` | Direct dependency versions. |
| `run.py` | Main-method command-line entry point. |
| `tests/test_core.py` | Correctness, integrity and resume tests. |
| `tests/test_runtime.py` | Failure propagation plus optional production-runtime check with cached local models and simulated external replies. |
