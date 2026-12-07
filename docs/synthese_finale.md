# Final summary

This document sums up, in one read, what the project can do, what it cannot
do, and what would be done differently before a real production release. The
full detail of each result, bug and decision is in `docs/decisions.md` (the
why) and `docs/limitations.md` (the quantified results and limitations).

## What the project can do

**Data quality** — Reliability score per column on 3.14M rows, automatically
detecting inconsistent amounts (negative, or above EUR 1bn), out-of-range
dates and poorly normalised categories (case/accents), without ever deleting
data (flags rather than deletion, to keep traceability).

**Anomaly detection** — Isolation Forest and Local Outlier Factor compared in
depth on the contracts (deduplicated for co-contracting). The two methods
agree on only ~4.5% of cases — a stable, reproducible result (standard
deviation 0.85% over 5 draws), consistent with different notions of anomaly
(global vs contextual) rather than a sign of malfunction. This finding alone
does not prove a genuinely useful complementarity — a business validation
would still be needed to confirm it. Isolation Forest scales to the 3M rows;
LOF does not (memory limit beyond 2-3M rows).

**Hybrid search** — Strict filters (region, amount) + BM25 + semantic
embeddings, fused with Reciprocal Rank Fusion. On queries rephrased with no
lexical overlap with the expected words, the full pipeline turns a total
failure of BM25 alone (zero score) into a usable result on 2 of the 4 tested
themes (cybersecurity, school catering) — measured, not assumed, evidence of
the value added by the embeddings.

**Rigorous evaluation** — Precision@K, Recall@K and NDCG@K implemented
according to their standard definition (after fixing two bugs found in an
external review), with a keyword-based ground truth itself validated by a
human annotation sample (100% agreement on 3 of the 4 themes).

**Working dashboard** — Three-tab Streamlit interface, validated end to end
after each major fix, with CSV export of the results; an online demo runs on
a 20,000-contract sample.

**Documented reasoning** — Each technical decision (why this method rather
than another) and each bug found (including through an external code review)
is documented with its fix, not merely listed.

**Supervised regression** — Prediction of the number of bids received by a
contract (Random Forest, real R² = 0.676, MAE = 5.45 bids on a random
split), compared with a naive baseline and a Ridge regression, with a data
selection bias (missing rate depending on the procedure type) found and
documented rather than ignored. **December 2026**: on a temporal split and on
new buyers, the gain over the median falls to 3–5% of MAE, and to nothing on
later contracts of new buyers — the module stays exploratory (see docs/limitations.md).

## What the project cannot do (accepted limitations)

- **It does not detect fraud** — only statistical anomalies to be checked by a
  human. No confirmed fraud ground truth exists to train a supervised model,
  and this methodological choice is accepted rather than artificially worked
  around.
- **Supervised prediction stays limited to one use case** — the regression on
  `offresRecues` fills the supervised learning skills gap, but remains subject
  to a strong selection bias (the labelled subset is not representative of
  all procedures). **Update**: cross-validation (5-fold) and a hyperparameter
  search have since been carried out. Random Forest in cross-validation: real
  R² = 0.633 ± 0.194 (consistent with the initial 0.676 on a single split,
  confirming it was not luck). The hyperparameter search, however, did **not**
  improve the result — the "optimised" model stays worse than the default
  configuration on the held-out test set (0.517 against 0.596), even after
  fixing the score used for the optimisation (see docs/limitations.md, "Going
  further on prediction").
- **Slow search without cache, largely fixed with it** — ~28 seconds of
  response time on a typical use case without optimisation, because the
  embeddings were recomputed at each query. **Update**: an on-disk embedding
  cache was added after this initial summary — measured, it gives a **47x**
  gain on a repeated search (23.7 s → 0.5 s). Remaining limitation: the very
  first call on a never-seen subset of contracts stays as slow as before; the
  gain only benefits repeated searches on common filters (see
  docs/limitations.md, "Post-block 5 iteration").
- **Persistent failure on some search themes** — even with the embeddings, the
  query "maintenance des parcs municipaux" (a rephrasing of "espaces verts",
  green spaces) stays at 0% precision. The chosen embedding model
  (lightweight, to run on CPU) does not capture this precise semantic
  proximity.
- **Imperfect evaluation ground truth** — built from keywords, partly biased
  for the cybersecurity theme (keywords chosen after observing search
  results), validated only on 32 annotated examples (since extended to 80),
  not on a large-scale test set.
- **RRF can degrade a correct result** — observed concretely on the "travaux de
  voirie" (road works) theme: equal-weight fusion between BM25 and the
  embeddings lowered the precision compared with BM25 alone, when BM25
  happened to score well and the embeddings less so.

## What would be done differently in production

1. ✅ **Done (partly) — Precompute the embeddings.** An on-disk cache was added
   (measured gain: 47x, 23.7 s → 0.5 s on a repeated search). Not done yet: a
   real FAISS/Qdrant index covering the whole corpus (1.73M contracts), which
   would need a batch computation of about 14 hours on this machine without a
   GPU — outside the completed scope, but a clear path forward.
2. ✅ **Done — Centralise normalisation.** A common module
   (`src/common/text_normalization.py`) was created after finding a fourth
   case of the same problem (`procedure`, never normalised), first used only
   for new code (prediction block). **Update**: the primitive actually
   duplicated (NFKD accent removal) has since been extracted
   (`retirer_accents()`) and is now reused by `cleaning.py` and
   `bm25_search.py` too, with no behaviour change (same non-regression tests,
   still green) — see docs/decisions.md.
3. **Test a larger embedding model** for the cases where the current
   lightweight model fails (e.g. "espaces verts"), weighing the trade-off with
   the extra compute time.
4. **Extend human annotation** beyond the current examples and 4 themes, with a
   real annotator independent of the project, for a more robust validation of
   the evaluation methodology.
5. **Reconsider the RRF fusion strategy** in light of the "travaux de voirie"
   case — consider non-uniform weighting or a composite score, testing
   empirically whether it fixes the observed regression without introducing
   new problems.
6. ✅ **Done — Log transform of amounts before LOF.** Tested (signed log,
   handles negative amounts): the Isolation Forest/LOF agreement rate tripled
   (4.5% → 13.0%). Recommended for any future use.
7. ✅ **Done (partly) — Dashboard non-regression tests.**
   `tests/test_dashboard_functional.py` (Playwright), beyond the import smoke
   test. 3 of the 5 tests are reliable (title, tabs, quality table). 2 tests
   (widget interaction after an automated click) are marked `xfail` after 9
   independent fix attempts — a documented limitation of Streamlit headless
   automation, not a dashboard bug (it works normally in real use, validated
   many times with manual screenshots).

## In one sentence

The project demonstrates a complete, working chain (quality → anomalies →
search → interface), with results measured honestly rather than idealised,
several real bugs found and fixed along the way (some through an external
review), and a clear understanding of its own limitations — which matters, for
this project, as much as the code itself.
