# Main-method correspondence

This package implements the method loop and its feedback mechanisms. It does
not implement the experimental workflow for rebuilding or scoring a substitute
RAG, running ablations, comparing baselines or reproducing paper tables.

| Paper mechanism | Implementation | Checked behavior |
|---|---|---|
| Visible answers only | `runtime.py`, `engine.py` | The target callback returns answer text; hidden retrieval metadata is not passed to selection or reward. |
| Directed triples and entity normalization | `components.py`, `_support/agent/phase2_extraction.py`, graph support | P11 extraction instructions, local schema normalization and semantic graph merging. |
| Entity, forward and reverse drafts | `candidates.py`, relation templates | Drafts are made from observed endpoints and directed relations, with persistent provenance. |
| Rewrite before selection | `question_rewrite.py`, `client.py`, `engine.py` | Each pending candidate is rewritten, validated and cached before ranking. |
| Non-answer removal and sentence units | `refusal.py`, `segmentation.py` | Filter recognized non-answer clauses, split long sentences at token boundaries, retain source spans. |
| Current/history exact-text deduplication | `InformationMemory.partition` | Whitespace normalization preserves case, numbers and negation. Current duplicates contribute once; previously seen text is excluded from the numerator. |
| Historical matrix | `InformationMemory._update` | With configured regularizer 1, J = I + H^T H. Only new unique committed units update the matrix. |
| Normalized conditional gain | `InformationMemory.score` | C = 0.5 logdet(I + Y J^-1 Y^T), G = 0.5 logdet(I + X X^T), reward C/G; empty information gives zero. |
| Immutable causal rewards | `InformationMemory.sync`, `engine.py` | Score against prior commits, then persist the current result; history updates are validated and old rewards are not recomputed. |
| Question-level kernel estimate | `Selector.rank` | Positive-cosine squared weights; up to four neighbors in the latest 20 questions; similarity ties favor recency. |
| Reward trend | `Selector.rank` | Minimum of the two latest neighbors' weights times their reward difference; trend coefficient 0.5. |
| Support shrinkage | `Selector.rank` | W/(W+2); standardization uses all historical rewards and population standard deviation. |
| Repetition penalty | `Selector.rank` | Maximum similarity over all prior questions, mapped to [0,1]; weight 1.5. |
| Cold start | `Selector.rank` | No feedback advantage without neighbors, two observations or nonzero reward variation. |
| Budget and recovery | `engine.py`, `storage.py` | Every executed target query consumes a turn; cached commits are restored without re-querying them. Unknown request outcomes stop for inspection. |

Implementation details relevant to review:

- Historical matrix updates occur lazily when committed records are synchronized,
  before the next score/ranking, and at normal run completion. They use the same
  causal history as an immediate post-commit update.
- When kernel support is zero, diagnostic local-mean/prediction fields retain the
  historical mean in the original implementation. The paper uses zero for this
  intermediate convention. Both yield a zero feedback advantage and the same
  selection score; the diagnostic field is not an extra selection term.
- The supplied three seed topics are fixed public-description inputs. Preparing a
  new domain requires its public schema and seeds; the original dataset-specific
  preparation jobs are not bundled.
- Parsing failures now propagate as failures instead of silently becoming an empty
  set of triples. This is a runtime error-handling correction; successful-response
  parsing, reward and selection math are unchanged.
- The compact package fixes local schema normalization to the main-method behavior.
  An unused alternate query generator, optional LLM-normalization experiment,
  gateway routing and experiment-audit switches have been removed.

The numerical tests independently check the dense logdet formula and selection
terms. The optional cached-model test exercises the production composition with
real local encoders and spaCy, but substitutes the external LLM HTTP response and
target callback. It does not verify model availability, remote answer quality or
historical paper metrics.
