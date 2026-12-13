# Technical decisions (ADR)

This document records the project's technical choices and **why** they were
made — including the alternatives considered and rejected. Goal: be able to
justify each decision later (defence, code review, or simply for oneself two
months on), rather than having to guess after the fact why the code is
written this way.

Updated as the project progressed, in chronological order. The data and the
search queries are in French, like the source; French terms quoted below are
data values or queries.

---

## Block 1 — Data quality

### Filter on `donneesActuelles == True`

**Decision**: for any "current state" analysis, keep only the rows where
`donneesActuelles == True`.

**Why**: a public contract can be amended after signature (amendment,
extension). The dataset keeps a trace of each version. Without a filter, a
contract amended 3 times is counted 3 times — which distorts counts, means
and medians.

**Rejected alternative**: keep the full history to study how contracts evolve
over time (amendment analysis). Interesting but outside the current project
scope — could be a future extension.

### Flag suspicious data rather than delete it

**Decision**: negative/extreme amounts and aberrant dates are flagged through
boolean columns (`montant_extreme`, `dateNotification_hors_plage`, etc.),
never removed from the dataset.

**Why**: silently deleting loses information without distinguishing a real
data-entry error from a legitimate but misunderstood value. Concrete example:
some amounts > EUR 1bn are probably errors (unit confusion), but others could
be genuinely very large state contracts. Once deleted, there is no way to
check afterwards. Flagging keeps the row and lets the next block (anomalies)
decide what to do with it depending on the context.

**Rejected alternative**: direct cleaning (automatic deletion or correction).
Simpler to code, but irreversible and risky without case-by-case business
validation.

### Normalise categories while keeping the original

**Decision**: `nature` is normalised (`"MARCHE"` → `"Marché"`) in the `nature`
column, but the raw value is kept in `nature_original`.

**Why**: normalisation is needed to group/count correctly (otherwise
`groupby("nature")` artificially separates "Marché" and "MARCHE"). Keeping the
original makes it possible to go back to the raw data if a value needs
auditing later.

---

## Block 2 — Anomaly detection

### Group by CPV division (2 digits) rather than full CPV code (8 digits)

**Decision**: "comparable contracts" (amount/duration median) are computed by
CPV division (e.g. '45' = construction work, ~174 groups), not by full CPV
code.

**Why**: checked empirically before coding — the full code gives ~8,900
categories, many of which have only 1 or 2 contracts. A median over 2 values
has no statistical meaning. The CPV division gives groups of hundreds or
thousands of contracts, hence reliable medians.

**Accepted trade-off**: finer (full code) = more relevant for the business but
statistically unreliable. Broader (division) = reliable but less precise. We
chose the level where the two balance out, and added a `cpv_groupe_fiable`
flag to signal when a group remains too small.

### Standardise the features before the models

**Decision**: amount and duration are standardised (mean 0, standard
deviation 1) with `StandardScaler` before training Isolation Forest / LOF.

**Why**: the amount ranges from a few hundred to several billion euros, the
duration from 1 to ~120 months. Without standardisation, the algorithms
(based on distances) would be dominated by the amount simply because its
numerical values are larger — not because it matters more to the business.

### Compare Isolation Forest and LOF rather than pick a single model

**Decision**: both methods are implemented and compared, not just one of them.

**Why**: they define anomalies differently. Isolation Forest isolates extreme
values in absolute terms (e.g. a EUR 12bn contract). LOF detects
contextual/local anomalies (a point atypical compared with its immediate
neighbourhood, even if it is not the most extreme value of the dataset).
Result observed on the real data: only 5.3% agreement between the two —
concrete evidence that they do not do the same thing.

### Check scalability and stability before considering the block done

**Decision**: before closing block 2, we tested (1) whether each method holds
up on the full dataset, and (2) whether the agreement rate between the two
methods is stable across several samples or depends on the luck of the draw.

**Why**: a result measured only once (on a single sample) proves nothing in
itself — it could be luck. A model that works on 20,000 test rows can very
well crash in production on the real data. These two checks are exactly what
the roadmap planned for block 5 (stability, reproducibility) — better to do
them now, while coding the block concerned, than to postpone everything to the
end when there would be no time left to fix a problem.

**What we found**: Isolation Forest scales without problems (41 s on 3.09M
rows). LOF crashes for lack of memory beyond a threshold between 2M and 3.09M
rows (on a machine with ~4 GB of RAM). The agreement rate between the two
methods (~5.4%) is stable over 5 independent draws (standard deviation of only
1.4 points).

**Rejected alternative**: skip these checks and consider the block done as
soon as the code ran on the test sample. That would have left a scaling bug
undetected until block 5, too late to fix it calmly.

---

## Block 3 — Hybrid search

### Combine SQL filters, BM25 and embeddings rather than a single technique

**Decision**: the search engine combines three different techniques rather
than choosing just one.

**Why**: a query such as *"marchés informatiques de montant élevé en
Île-de-France, similaires aux prestations de cybersécurité"* (high-value IT
contracts in Île-de-France, similar to cybersecurity services) mixes three
needs of a different nature:
- exact filters (region, amount) → a similarity technique (embeddings) makes
  no sense here, a strict comparison is wanted;
- a keyword search (BM25) → effective but misses synonyms ("cybersécurité" vs
  "sécurité des systèmes d'information", no word in common);
- a notion of topic similarity (embeddings) → captures synonyms and
  rephrasings, but makes no sense for a strict numerical filter such as an
  amount.

**Rejected alternative**: use only embeddings everywhere (simpler to code) —
rejected because the strict filters (amount, region) must stay exact, not
approximated by a similarity.

### Reciprocal Rank Fusion (RRF) rather than a weighted average of scores

**Decision**: the BM25 ranking and the embedding ranking are fused with RRF
(Reciprocal Rank Fusion), not with a weighted average of the raw scores.

**Why**: BM25 and the cosine similarity of the embeddings do not share the
same scale (BM25 depends on the corpus and on word rarity, cosine similarity
is bounded between 0 and 1). A weighted average would require normalising the
scores (sensitive to extreme values) and choosing arbitrary weights (why 50/50
and not 70/30?). RRF only compares the **ranks** from each method, not the raw
scores — which avoids the incompatible-scales problem, and it is a standard
method (used for instance by Elasticsearch) rather than an invented weighting.

**Where the strict filters apply**: before the fusion, not inside it. The
filters (region, amount, dates) first reduce the dataset; BM25 and the
embeddings then run only on this already filtered subset, and are then fused
with RRF. An exact filter has no place in a fuzzy fusion.

### Deduplication by contract also applied in the search block

**Decision**: `apply_strict_filters` deduplicates by `uid` (keeps a single row
per contract) after applying the region/amount filters, before building the
search indexes.

**Why**: found while testing on real data — a co-contracted contract (several
suppliers, same `uid`, up to about ten identical rows for the same call for
tenders) appeared duplicated identically in the search results. It is the same
phenomenon identified in block 1 (`group_by_marche`), but applied here to a
new context (search rather than quality audit).

**General lesson**: a data cleaning/structuring rule established in one block
must be carried over to every later block that handles the same raw data — it
does not propagate automatically from one module to another. To check
systematically for block 4 (dashboard): the displayed data will also have to
be deduplicated at contract level.

### BM25 improvement iteration: accent normalisation + compound words

**Context**: tested in real conditions, the "cybersécurité" query returned no
relevant result in the top 10, although clearly relevant contracts existed
(e.g. "SÉCURITÉ DES SYSTÈMES D'INFORMATION", EUR 150M, Île-de-France). Rather
than accepting this limitation or switching straight to an arbitrarily
weighted fusion (see above, rejected), an in-depth diagnosis came before
choosing a fix.

**Two-step diagnosis**:
1. First suspected: "cybersécurité" is a compound word with no token overlap
   with "sécurité" — compound prefix decomposition added (`cyber`, `télé`,
   etc.). Measured but modest improvement (rank 121 → 88).
2. Deeper cause found next: part of the corpus is written in capitals without
   accents (`"SECURITE"` instead of `"Sécurité"`). BM25 does exact character
   matching — without normalisation, these two forms never share a token,
   whatever the meaning.

**Decision**: normalise accents in the BM25 tokenizer (same NFKD technique as
`cleaning.py` in block 1), in addition to the compound prefix decomposition.

**Measured result**: the rank of the best relevant result went from 121/931
to 3/931 — accent normalisation turned out to be the most impactful fix, more
than compound word decomposition alone.

**Why dig deeper rather than accept the limitation or move straight to a
weighted fusion**: weighted fusion would have hidden the symptom (by giving
more weight to the embeddings) without fixing the real cause (BM25 blind to a
mere accent difference). Fixing the cause benefits every future query
containing accented words, not just this precise "cybersécurité" case.

**Alternative considered at the time, since implemented**: centralise text
normalisation (accents, case) in a single function shared between
`cleaning.py` (block 1) and `bm25_search.py` (block 3), to avoid duplicated
logic. Initially postponed so as not to complicate the project structure at
that stage; done later (see below, section "Bonus bug found: `procedure` was
never normalised", update) once a third module (`prediction`) actually needed
the same normalisation, exactly the trigger anticipated here.

---

## Block 4 — Dashboard

### A single tabbed page rather than several Streamlit pages

**Decision**: `src/dashboard/app.py` uses `st.tabs()` (quality, anomalies,
search) on a single page, rather than Streamlit's native multi-page system.

**Why**: consistent with the roadmap (block 4 = simple assembly of the previous
blocks, no new technical research). A single page avoids loading the data
several times across page files, and is plenty for 3 sections.

### Systematic caching of data loading

**Decision**: the loading functions (`charger_donnees_qualite`,
`charger_donnees_recherche`) are decorated with `@st.cache_data`.

**Why**: Streamlit reruns the whole script at every interaction (each click,
each field change). Without a cache, a simple click would reload the 3M-row
Parquet file from disk every time — unusable in practice. `@st.cache_data`
only reloads when the input parameters change.

### Accepted testing limitation for this block

**Decision**: the dashboard is tested with an import smoke test
(`test_dashboard.py`), not with a test of the actual interface rendering.

**Why**: testing the actual visual rendering of a Streamlit app needs a
browser and a real execution context, beyond pytest's reasonable scope for
this project. The smoke test already catches most blocking errors (broken
import, syntax error, missing dependency) before even launching the app. Full
testing of the interface (rendering, clicks, search tab with the real
embedding model) remains a manual check.

---

## Block 5 — Robustness consolidation

### Keyword-based ground truth rather than human annotation

**Decision**: Precision@K and NDCG@K are computed against a ground truth built
from keywords (a contract is "relevant" if it contains one of the keywords
associated with the test query), not against a human annotation.

**Why**: a human relevance annotation (reading hundreds of contracts and
judging them one by one) would be the ideal reference, but beyond a reasonable
time budget for this project. The keyword-based ground truth is a workable
approximation, checkable (the chosen keywords can be reread and judged
reasonable or not), and above all reproducible — it measures objectively an
improvement or a regression of the pipeline over time, which is the main use
sought here.

**Accepted and documented limitation**: this method mechanically favours
BM25 (based on the presence of words) over the embeddings (which capture
synonyms not listed in the keywords). The Precision@K/NDCG scores obtained
therefore do not measure the absolute quality of the hybrid pipeline, only
its performance on a subset of cases where relevance can be defined by
keywords. Alternative not adopted for lack of time: build a small set of
queries with real synonyms not covered by the ground-truth keywords (which
would favour the embeddings instead) to balance the bias.

### Bug found in an external review: anomalies computed without deduplication by contract

**Context**: an external review of the project reported that
`build_feature_matrix` (used by `detect_isolation_forest`, `detect_lof`,
`compare_methods` and `check_agreement_stability`) did not apply the
deduplication by contract, although this principle had already been
identified and fixed in block 3 for the search engine.

**Why it matters**: without deduplication, a co-contracted contract (up to
about ten suppliers, hence as many identical rows) is over-represented in
model training. This can distort the group medians (CPV division), the LOF
neighbourhoods, and make the same contract appear several times in the
alerts — which we had indeed observed without diagnosing it on a dashboard
screenshot (repeated `uid` in the "Top 10 anomalies" table).

**Why we had missed it**: the lesson "deduplicate by contract before any
processing" had been learnt and documented in block 1 (`group_by_marche`) and
reapplied in block 3 (search), but never carried over to block 2 (anomalies)
— exactly the kind of error the methodological note of block 3 had
anticipated ("to check systematically for block 4"), without our extending it
explicitly to block 2 afterwards.

**Fix decision**: centralise the deduplication in `build_feature_matrix`
(function `deduplicate_marches`, in `features.py`) rather than in each calling
function. Since every detection function goes through `build_feature_matrix`,
the fix applies everywhere automatically, without having to modify
`detection.py`, `robustness.py` or the dashboard separately.

**Result measured after the fix**: the mean agreement rate between Isolation
Forest and LOF goes from 5.4% to 4.5% (standard deviation 1.4% → 0.85%) over
the same 5 draws. A real but modest change — explained by the fact that a
uniform random draw over the whole dataset is statistically unlikely to
include several rows of the same co-contracted contract. The most visible
impact of the fix is therefore not this global agreement rate, but the removal
of duplicated `uid` in the anomaly lists shown (checked: 10/10 unique `uid` in
the top 10 after the fix, against visible repetitions before).

**Methodological lesson (third occurrence of the same problem)**: this is the
third time a cleaning rule established in one block has not been
systematically carried over to the following blocks. A clear signal that a
centralised deduplication function, applied once when loading the data rather
than reapplied separately in each consuming module, would reduce this risk
structurally rather than relying on vigilance at each new block.

### NDCG@K and Precision@K fix after an external review

**NDCG bug**: the initial version computed the IDCG (normalisation
denominator) from the number of relevant documents *found* in the top k
(`n_pertinents = sum(pertinences)`), not from the total number of relevant
documents *existing in the corpus*. Consequence: a ranking that misses a large
share of the relevant documents could still get NDCG=1.0, as long as the few
documents found were well ranked — a case observed concretely (Precision@10 =
0.7 with NDCG@10 = 1.0, inconsistent).

**Fix**: `ndcg_at_k` now takes `n_pertinents_corpus` as a mandatory parameter
(no default value, to prevent a call that would silently fall back on the old
biased computation). The ideal ranking used for the IDCG is now
`min(n_pertinents_corpus, k)` relevant documents at the top, not the number
found.

**Measured effect**: on `travaux_voirie_difficile` (corpus containing 4066
relevant contracts, but only one found in the top 5), NDCG@5 goes from 0.431
(old computation) to 0.146 (fixed) — a significant difference, which
correctly reflects poor search coverage rather than hiding it.

**Precision@K bug**: the initial version divided by the actual number of
results returned (`len(top_k)`) rather than by k systematically. An engine
returning a single result, even a perfectly relevant one, got
Precision@10 = 1.0 instead of 0.1 — hiding the fact that it returns almost
nothing.

**Fix**: `precision_at_k` now always divides by k (standard definition in
information retrieval), unfilled positions counting as not relevant.

**Why these two bugs pointed the same way**: both old implementations shared
the same underlying flaw — they only assessed "among what was
returned/found, is it well ranked", without ever penalising what should have
been found but was not. A reminder of the precision/recall distinction we knew
in theory, but had transposed badly into the code the first time.

### Measure response time per component rather than end to end only

**Decision**: `src/search/benchmark.py` measures separately the BM25 index
construction, the BM25 search, the embedding index construction, the
embedding search, and the full pipeline — not just a total time.

**Why**: a total time does not say where to optimise. If building the
embedding index dominates by far (expected hypothesis, confirmed by the
slowness issues already met), the real production solution is to
precompute/cache the corpus embeddings once and for all — not to try to speed
up the search itself, which is not the bottleneck.

### Human annotation decoupled from the search engine call

**Decision**: `src/search/annotation.py` takes already computed search
results as input (dict of dataframes), not a function that calls
`engine.search()` itself. A separate script (`run_annotation.py`) makes the
actual call and generates the CSV file.

**Why**: same decoupling principle as for `evaluation.py` (block 5) — the
logic generating the CSV and comparing keywords/human is thus testable without
depending on the embedding model; only the final calling script needs
internet access.

**Goal of this annotation**: the keyword-based ground truth used for
Precision@K/NDCG since the start of block 5 had never been compared with a
real human judgement — this module makes it possible to check whether it is
reliable or whether it generates significant false positives/negatives (e.g.
the SSI case = Sécurité Incendie (fire safety) vs Système d'Information
(information system), already found in block 3, is exactly the kind of error
a keyword-only ground truth cannot avoid).

### Transparency on the annotation method actually used

**Decision**: document explicitly that the annotation of the 32 rows was not
carried out by a third party independent of the project, but by a row-by-row
reading, with judgements proposed then validated.

**Why say it clearly rather than present it as a "real" independent human
annotation**: the methodological value of an annotation depends on who judges
and how. Claiming an independence that does not exist would be more
misleading than accepting the limitation. That said, the method remains more
rigorous than a mere confirmation without reading: each row was judged
individually with an explicit justification (see the project conversation),
not approved as a block.

**Result obtained despite this limitation**: 3 themes out of 4 at 100%
agreement with the keyword-based ground truth, a single discrepancy found (a
logical false positive on "cantine" referring to a building rather than a
service, same family as the SSI case in block 3). This brings a first level of
validation, even partial, rather than leaving this question completely open as
at the start of block 5.

---

## Post-block 5 iteration: on-disk embedding cache

**Context**: the block 5 benchmark quantified the real bottleneck of the
project (~28 seconds per search, dominated by recomputing the embeddings at
each query). This iteration tackles this point directly, identified as
recommendation no. 1 of the final summary.

**Decision**: an on-disk cache (`.npz` file, `uid` → vector), rather than a
full FAISS/Qdrant index.

**Why this choice, and not FAISS/Qdrant straight away**: a real similarity
index (FAISS/Qdrant) requires infrastructure and an initial computation over
the whole corpus. Precomputing the embeddings of the 1.73M unique contracts
would take, extrapolating the existing benchmark linearly (27.5 s for 931
candidates), about **14 hours** on a machine without a GPU — unrealistic in
this context. The on-disk cache is an honest intermediate solution: it does
not solve the case of a very first launch on a never-seen subset (still as
slow the first time), but removes the recomputation for any contract already
met during a previous search — relevant as soon as the same subset of
contracts is queried several times (a realistic case for a dashboard used
continuously on the same recurring filters, e.g. always "Île-de-France").

**Chosen design**: the cache is cumulative (grows with each new search, never
loses previous entries) and partial (only the missing `uid` are actually
encoded at each call). The decision logic ("which `uid` are already cached")
is separated from the encoding computation itself, to stay testable without a
model or network.

**Accepted limitation, again**: this is still not a production solution at
the scale of the full corpus. A real deployment would need either a single
batch computation over the whole database (several hours, once, on a
dedicated machine or with a GPU), or a FAISS/Qdrant index built progressively
as a background task. The on-disk cache remains a real and measurable
improvement for the current use of the project (dashboard with a limited
number of reused filters), not a general solution.

---

## Prediction block: supervised regression on `offresRecues`

### Choice of target: offresRecues rather than a fabricated fraud target

**Decision**: fill the gap in supervised learning skills identified in the
final summary by predicting `offresRecues` (number of bids received by a
contract), not an artificial fraud target.

**Why**: `offresRecues` is a variable actually observed in the data, not a
label invented for the occasion. It has a real business meaning (a measure of
a contract's competitiveness) and avoids the pitfall we had set ourselves
since block 2: never artificially fabricate a fraud ground truth that does not
exist.

### Selection bias found: the missing rate depends on the procedure

**Finding**: `offresRecues` has ~60% missing values overall, but this rate
varies enormously with the procedure type — from 31% ("Marché passé sans
publicité", contract awarded without publication) to almost 100%
("Procédure concurrentielle avec négociation", competitive procedure with
negotiation). This is not chance.

**Implication accepted, not worked around**: the model trained on the ~40% of
contracts where `offresRecues` is known can, by construction, only learn on
the procedure types where this data is generally filled. It will generalise
poorly (or not at all) on the procedures where it is almost always missing.
Documented as a limitation of the model, not fixed artificially (imputing an
invented value for these cases would be worse than acknowledging the blind
spot).

### Bonus bug found: `procedure` was never normalised

**Finding**: while digging into the selection bias above, we found that
`procedure` contains 16 distinct values that reduce to 11 real categories
once normalised — apostrophe variants (straight `'`, typographic `'`, missing:
"Appel d'offres" / "Appel d'offres" / "Appel d offres") and accent variants
("Procedure" / "Procédure"), never handled until then. Unlike `nature`
(normalised in block 1), `procedure` had never gone through a cleaning
function.

**Decision**: create `src/common/text_normalization.py`, a shared
normalisation module — finally implementing recommendation no. 2 of the final
summary (centralise logic duplicated 3 times: block 1, block 3, and now this
bug on `procedure`). At first, used only for this new block; refactoring the
existing modules (`cleaning.py`, `bm25_search.py`) had been postponed, judged
too risky to touch already tested and validated code so late in the project,
with no immediate functional benefit.

**Update (next iteration)**: the primitive actually duplicated (NFKD accent
removal, not the full `normaliser_texte_categorie` function, which also
unifies apostrophes, specific to categories) was extracted into
`retirer_accents()`. `cleaning.py::_normalize_text` and
`bm25_search.py::_normaliser_accents` now delegate to this common function,
with no behaviour change (same NFKD algorithm, same non-regression tests,
still green) — what remained risky (changing the algorithm itself) was not
touched, only the code duplication was removed. Centralisation is now complete
for the risk-free part; see also `docs/roadmap.md`.

### Excluding invalid data rather than flagging it, here only

**Decision**: for this block specifically, rows with `offresRecues < 0` or
`montant <= 0` are **excluded** from training, not just flagged (unlike the
general philosophy of the project established in block 1).

**Why this accepted exception**: an invalid value in the target or in a
training feature cannot contribute usefully to learning anyway (it would
crash the log1p transform, or silently distort the model). The distinction:
flagging makes sense when we want to *analyse* the data as it is (block 1,
block 2); excluding makes sense when a value is structurally unusable for the
precise task (training a model that needs positive values for a log
transform).

### Model comparison: why report the metrics in log space AND in real space

**Decision**: each model is evaluated with R²/RMSE in log space (the training
space) and after converting back (`expm1`) to real space (number of bids).

**Why both, not just one**: found in practice that the two can contradict
each other. Ridge gets R²=0.179 in log but only R²=0.032 in real space; Random
Forest does the opposite (0.381 in log, 0.676 in real space — much better).
Diagnosis: log space compresses the influence of extreme values (a contract
with 2500 bids and one with 10 bids are close once log-transformed), which can
hide that a model fails to capture the "tail" of the distribution (the cases
with very many bids). Random Forest, more flexible, captures these extreme
cases better, hence its much better score in real space. Reporting both avoids
relying on a single metric that would tell an incomplete story.

### Results obtained (reference, full dataset)

656,023 usable contracts (after filtering on a valid target + positive
amount + deduplication by contract). Comparison on the test set (20%):

| Model | R² (log) | R² (real) | MAE (real) |
|---|---|---|---|
| Baseline (median) | -0.054 | -0.031 | 7.71 bids |
| Ridge | 0.179 | 0.032 | 7.59 bids |
| Random Forest | 0.381 | **0.676** | **5.45 bids** |

Random Forest clearly beats the baseline and Ridge, especially in real
space. Most important features (Random Forest): the amount (log-transformed)
dominates by far, followed by the duration, the CPV division (notably
division 45 - construction work), and the procedure type.

---

## Deferred block 2 test: log transform of amounts before LOF

**Context**: a suggestion received during the very first external review of
the project ("test a logarithmic transform of the amounts before LOF"), noted
as future work but never tested until now — closed now, after the prediction
block, so as not to leave a promise unkept.

**Decision**: `build_feature_matrix` accepts a `transformation_log` parameter
(disabled by default, so as not to change the behaviour already documented in
the previous results). It uses a **signed log** (`sign(x) * log1p(|x|)`), not
a standard `log1p`: the dataset contains ~2% negative amounts (down to
EUR -7.1M, see the block 1 quality audit), and a standard `log1p` is undefined
for these values. The signed log compresses the scale on both sides of zero
while keeping the original sign — consistent with the choice of never
excluding these negative amounts from anomaly detection (unlike the
prediction block, where they are excluded because they are unusable for
training).

**Measured result** (5 draws of 20,000 contracts, same seeds as the reference
measurement):

| | Without transform (reference) | With log transform |
|---|---|---|
| Mean agreement rate | 4.5% | **13.0%** |
| Standard deviation | 0.85% | 2.51% |

**Interpretation**: the agreement rate between Isolation Forest and LOF
**triples** with the transform, while staying proportionally stable (similar
relative standard deviation in both cases, ~19%). This confirms the external
review's hypothesis: without the transform, LOF was probably dominated by the
extreme amount values in its distance computation, making it diverge strongly
from Isolation Forest. With the transform, LOF detects anomalies much better
aligned with Isolation Forest — a sign of more sensible behaviour, not just a
different figure.

**Final decision**: keep `transformation_log=False` by default (so as not to
silently invalidate the results already documented and discussed elsewhere in
this project), but **explicitly recommend** `transformation_log=True` for any
future use or new analysis — the gain is clear and the reasoning behind it is
sound.

---

## Going further on prediction: cross-validation and hyperparameters

### Bug found in cross-validation: dureeMois contains aberrant values

**Context**: while adding K-fold cross-validation to consolidate the results
of the prediction block, one fold produced a catastrophic R² (around -10⁷¹)
for Ridge.

**Diagnosis**: a row with `dureeMois = 21886` (more than 1,800 years, clearly
wrong data) made the prediction blow up numerically — a reasonable Ridge
coefficient multiplied by an aberrant value gives an extreme log prediction,
which becomes almost infinite once converted back through `expm1`. Check on
the whole dataset: 1042 negative/zero values and 1864 values above 240 months
(up to 31,410 months, ~2,618 years) — 0.09% of the rows, a tiny proportion
but enough to break a linear model that is not robust to this kind of
aberration.

**Fix**: `filtrer_cible_valide` now also excludes rows with `dureeMois`
outside the (0, 240] month range (20 years, an arbitrary but reasonable
threshold for a public contract). Third variable (after `montant` and
`offresRecues`) where the dataset turned out to contain numerically aberrant
values — a recurring pattern of this dataset rather than an isolated case.

**Methodological lesson**: this bug could not be detected with a simple
train/test split (the aberrant row had probably not fallen into the test set
during the initial split) — it is precisely cross-validation, by testing
several splits, that revealed it. A concrete argument for cross-validation
beyond the theoretical principle: it catches problems that a single split can
miss by chance.

### Cross-validation: the initial results are not a fluke

**Result** (5-fold, subsample of 50,000 contracts to stay quick to run;
initial result measured on the full 656,023 contracts):

| Model | Real R² (single split, reference) | Real R² (5-fold CV) |
|---|---|---|
| Ridge | 0.032 | 0.039 ± 0.012 |
| Random Forest | 0.676 | 0.633 ± 0.194 |

Both results stay consistent with the initial measurement — cross-validation
confirms it was not an artefact of the initial split. The standard deviation
of Random Forest (0.194, i.e. ~30% of its mean) is notable: its performance
varies appreciably across folds, an honest limitation to keep in mind rather
than ignore.

### Hyperparameter search: optimising in log space can degrade the real result

**What was done**: `RandomizedSearchCV` on Random Forest (15 combinations,
internal 3-fold cross-validation), first optimising R² in log space (the
training space).

**First result, on an identical train/test split for a fair comparison**:

| Model | Real R² | Real MAE |
|---|---|---|
| Default Random Forest (100 trees, depth 15) | 0.596 | 5.83 bids |
| "Optimised" Random Forest (log scorer) | 0.515 | 6.23 bids |

**The "optimised" model is actually worse** in real space, despite a better
cross-validation score during the search (0.345 in log). Same lesson as the
one found with Ridge (initial prediction block): optimising a metric in log
space does not guarantee a gain in real space.

**Fix attempted**: a custom scorer (`_r2_espace_reel`, `SCORER_ESPACE_REEL`)
was added, computing R² directly in real space (after `expm1`) so that
`RandomizedSearchCV` optimises the right metric.

**Result after the fix, honestly**: the model selected with this new scorer
(`n_estimators=200, min_samples_leaf=2, max_features=0.5, max_depth=12`) gets
real R²=**0.517** on the test set — **still worse** than the default Random
Forest (0.596), despite a score of 0.566 during the search itself (in internal
3-fold cross-validation on the train set). Fixing the scoring metric was
therefore not enough to beat the default configuration on this precise test
set.

**Honest interpretation**: two possible explanations, not settled: (1) the
search budget (15 random combinations on a subsample of 50,000) is probably
too limited to explore the hyperparameter space effectively; (2) the default
parameters chosen initially (100 trees, depth 15) were already a reasonably
good configuration for this precise problem, not so easy to improve with a
limited search budget. This result shows that hyperparameter search is not a
magic solution — it may bring no gain, and that is a legitimate result to
report as is rather than hide.

**Not done, to go further**: increase the search budget (more iterations,
full dataset rather than a 50,000 subsample), or test a more targeted grid
around the default values rather than such a wide search space.

---

## RRF weighting: a more nuanced result than the starting hypothesis

**Starting hypothesis**: on "travaux de voirie" (road works, a hard query),
BM25 alone had a decent score through lexical coincidence; equal-weight
fusion would have diluted it with a worse embedding score. The hypothesis
suggested favouring BM25 to fix it.

**Empirical result** (`compare_weighted_rrf.py`, 581 relevant contracts in
the corpus):

| Configuration | P@5 | NDCG@5 | P@10 | NDCG@10 |
|---|---|---|---|---|
| Equal weight (reference) | 0.2 | 0.214 | 0.2 | 0.217 |
| BM25 ×3 | 0.2 | 0.214 | **0.5** | **0.42** |
| Embeddings ×3 | **0.4** | **0.345** | 0.3 | 0.288 |

**The hypothesis was only partly confirmed**: favouring BM25 does improve the
result, but mostly on the top 10 (P@10: 0.2 → 0.5). Favouring the
**embeddings** instead improves the top 5 (P@5: 0.2 → 0.4) — the opposite of
what was initially expected. Both weightings beat equal weight, but at
different ranking depths.

**Honest conclusion**: there is no universally better weight in this case —
the best choice depends on whether precision at the top of the list is
favoured (favour embeddings) or better coverage over a longer list (favour
BM25). No clear-cut solution to adopt as the new default; the `poids_fusion`
parameter stays optional (`None` by default, equal weight) rather than
freezing a choice that would only be optimal for one precise case tested on a
single theme.

**Not done, to go further**: test the weighting on the 3 other themes (not
just "travaux de voirie") to see whether a given weight generalises, or
whether the effect is specific to this precise case.

---

## Dashboard functional tests (Playwright)

**Decision**: add `tests/test_dashboard_functional.py`, which actually starts
the Streamlit server and a headless browser (Playwright), beyond the existing
import test (`test_dashboard.py`).

**Why it was a real limitation before**: the import test catches syntax
errors or broken imports, but not visual/functional regressions. Only a
manual check filled this gap until then.

**Design safeguards**:
- `pytest.mark.skipif` if `data/raw/decp.parquet` is missing (always the case
  in CI, file deliberately not versioned) — a clean and fast skip rather than
  a systematic failure in CI.
- `pytest.importorskip` + `try/except` if Playwright/Chromium is not
  installed — same clean-skip logic.

**Full investigation on 2 of the 5 tests (widgets of the anomalies/search
tabs), 9 independent attempts, each with distinct technical reasoning**:

1. **Windows portability**: `["streamlit", "run", ...]` failed on Windows →
   fixed with `sys.executable -m streamlit`.
2. **Click selectors**: `get_by_text` replaced with `get_by_role("tab", ...)`
   (Streamlit's React Aria structure), with a fallback.
3. **Progressive timeouts**: from 10 s to 120 s depending on the step — the
   module-level `sentence-transformers`/`torch` imports can be slow.
4. **Check elements rather than text**: `[data-testid=...]` rather than text,
   in case the text is not in the searchable DOM (canvas-virtualised tables,
   confirmed for the quality tab).
5. **Wait for the skeleton to disappear** (`stSkeleton`, found by inspecting
   the raw HTML) rather than for the final widget to appear.
6. **Raw OS-level mouse click** (`page.mouse.click` at coordinates) rather
   than `locator.click()`, to simulate a real hardware interaction.
7. **Full server+page isolation per test** (dynamic TCP port,
   `function`-scoped fixtures) — removed any possibility of state
   contamination between tests.
8. **Wait for the full script run to finish** before clicking another tab —
   finding that Streamlit runs its whole Python script in order in a single
   pass (title → quality audit → next tabs), and that a click that comes too
   early switches to a panel whose content has simply not been generated yet.
   This lead turned the "completely empty panel" symptom (no caption at all)
   into "caption visible but widget as a skeleton" — real partial progress,
   but not a complete resolution.
9. **Streamlit version change** (1.60.0 → 1.32.0, tested explicitly to rule
   out the hypothesis of a too-recent redesign of the interface — React Aria
   identifiers seen in the HTML, suggesting a recent frontend architecture
   change): **no effect**, symptom identical bit for bit on both versions.
   Rules out the "version bug" hypothesis for good.

**Final result**: 3 of the 5 tests pass reliably (title, presence of the 3
tabs, quality table). The 2 tests on the widgets of the anomalies/search tabs
fail in a perfectly reproducible and documented way, marked
`@pytest.mark.xfail` rather than deleted or left failing silently.

**Theory adopted to explain the symptom** (not verified empirically further,
for lack of time): Streamlit's interactive widgets probably rely on
visibility detection APIs (in the spirit of `IntersectionObserver`) to decide
when to actually hydrate — a mechanism already confirmed for the quality
table (rendered on a virtualised canvas). In headless mode, these APIs behave
differently from a browser with a real display. The tab active from the
initial load (quality) hydrates before this difference comes into play; the
tabs activated afterwards by an automated click do not escape it. Testable
lead identified but not explored: launch the browser in `headless=False` mode
to confirm this theory precisely.

**Why stop at 9 attempts rather than continue**: each relied on different and
legitimate technical reasoning, and several moved the diagnosis forward (lead
no. 8 changed the nature of the symptom, no. 9 ruled out a plausible cause for
good). The marginal return of new attempts was becoming very low, however,
and this point was explicitly the lowest priority of the 5 recommendations of
the final summary. The dashboard works correctly in real use (confirmed many
times with manual screenshots throughout the project) — the documented
limitation concerns test automation, not the product itself.

## Fixes after the independent audit of 1 December 2026

### An explicit rule to keep one row per contract

**Finding**: rows of the same `uid` do not always agree. On the current
snapshot, 631 contracts have several amounts, 1,433 several subjects and 1,011
several publication dates. `drop_duplicates(keep="first")` therefore made the
kept row — and the amount seen by the anomaly models — depend on the row
order of the file.

**Decision**: one shared function, `src/common/contracts.py`, keeps the most
recently published row, then the highest amount, then the smallest supplier
id; remaining ties are broken by the other columns. A test shuffles the rows
and checks the result does not change.

**Why this order**: the most recent publication is the latest statement of
the contract's data; the highest amount is the conservative choice for an
anomaly tool (a doubtful high amount stays visible); the supplier id only
serves to make the choice deterministic. **Rejected alternative**: aggregating
(e.g. median amount per contract) — it would create amounts that appear in no
source row.

### No search candidate without a lexical signal

**Finding**: BM25 returned every document, including those with a zero
score, and their rank then counted in the RRF fusion.

**Decision**: only documents sharing at least one term with the query are
BM25 candidates; equal scores are ordered by `uid` at every step; a query
with filters only is ordered by amount.

**Weak-match flag (added afterwards)**: a lexical filter alone cannot spot an
off-topic query — 21 of 24 unrelated queries still share a word with some
contract. The best MiniLM similarity separates them better: threshold 0.73,
chosen on half of 24 procurement and 24 unrelated queries, then 11/12 and
10/12 correct on the other half (`python -m src.search.calibrate_abstention`,
`reports/abstention_calibration.json`). Below it, an unfiltered query is
flagged and the dashboard warns that the results are probably off-topic.
**Rejected**: refusing to answer — one in-scope query in twelve falls below
the threshold, and with region or amount filters a legitimate query can drop
to 0.62 just because the subset is smaller (cybersecurity in Île-de-France
reaches 0.731), so the flag is not computed in that uncalibrated case.

### Embedding cache keyed by text, model and revision

**Finding**: the cache was keyed by `uid` only, so a subject corrected under
the same `uid` kept its old vector, vectors were not tied to a model, and
concurrent sessions could overwrite each other's additions.

**Decision**: cache format 2 — keys are SHA-256 fingerprints of the text, the
file records the model, its pinned revision and the format (an incompatible
cache is ignored), writes are atomic and merged with the file's current
content, and the versioned demo cache is opened read-only. **Accepted
limitation**: two writes at the exact same moment still resolve as "last
writer wins" on the merged content; there is no file lock.

### The demo path tested in a browser in CI

**Finding**: the five Playwright tests need the full dataset, so CI never
exercised the dashboard, and the demo manifest was audited but never
installed.

**Decision**: `tests/test_dashboard_demo.py` runs the demo path (first screen,
detection, search, CSV export, weak-match warning) in a CI job that installs
`src/dashboard/requirements.txt` and prints `pip freeze`. The manifest now pins
every package, transitive ones included (72), generated with `uv pip compile`
from `src/dashboard/requirements.in` for Linux x86_64; the same set resolves on
Python 3.11, 3.12 and 3.13, since the Python version of the Streamlit Cloud
app is set in its settings, not in the repository.

### LOF: stability measured rather than assumed

**Finding**: LOF triggers the scikit-learn warning on duplicate profiles, and
its alerts had only been compared with Isolation Forest.

**Decision**: `stabilite_lof` (src/anomaly/robustness.py) measures the share
of identical profiles and the overlap of the alerts across numbers of
neighbours. The alerts turned out to depend strongly on that setting (Jaccard
0.32 to 0.45 against the default), so the dashboard now says so next to the
results instead of presenting a stable list. **Rejected for now**: changing
the default number of neighbours — no labelled data says which setting is
right, so the honest fix is to show the instability.

### Prediction: validated on later contracts and on new buyers

**Finding**: the published results (real R² = 0.676) came from a random
split, with the one-hot encoding built on the whole dataset before the split.

**Decision**: `src/prediction/validation.py` puts the encoding and the model
in one scikit-learn pipeline, fitted on the training part only, and compares
four splits: random, temporal (trained before a cut-off date, tested after),
by buyer (no buyer in both parts), and later contracts of unseen buyers. The temporal split becomes the
reference protocol. **Result**: the Random Forest still beats the median, but
by 3–5% of MAE out of sample instead of 25% on a random split, and not at all
on later contracts of unseen buyers; details in
[limitations.md](limitations.md#out-of-sample-validation-of-the-prediction-december-2026).
The historical function `construire_matrice_features` is kept so the earlier
results stay reproducible.

### One loading function chooses the row of each contract

**Finding**: each module applied the deduplication rule to its own columns. The
search and the anomalies did not load the publication date, so they could keep
another row than the demo builder: on the demo sample, 5 contracts had another
subject and 2 another duration. Filters were sometimes applied first. And
`load_current_only` skipped its filter when `donneesActuelles` was not
requested: on the full file, the search and the anomalies also read the
historical versions (1,225,894 rows out of 3,408,114). The online demo only
holds current versions and was not affected by that last point.

**Decision**: `load_contracts` reads the core columns, keeps the current
versions, chooses the row, and only then projects; every module uses it. The
flag is always read. Rows are selected by position, since a repeated pandas
index let duplicates through. **Accepted cost**: more columns to load.

### The embedding cache is written under a lock

**Finding**: the file was swapped atomically, but two sessions saving at the
same time could both start from the same content and lose one addition.

**Decision**: a lock file shared between processes covers the whole
read-merge-write sequence, with a test where the two writers really overlap.

## Single-bid risk rather than a better regression (December 2026)

**Finding**: the regression on `offresRecues` is only 3-5% better than the
median on later contracts.

**Decision**: a second target, "a single bid", ranked rather than predicted,
with the protocol of a real use: features known before the bids arrive, the
buyer's history taken from earlier years only, a model chosen on 2024 and
tested once on 2025, two simple rules as references, and intervals that
resample buyers. **Rejected**: the supplier's history, which is only known
after the award, and a random split. **Bug avoided**: the first year had no
earlier year to draw a buyer rate from; its fallback used every year, future
ones included. A test caught it; 2020 now only feeds the history.

## A reason for each alert, measured on the model (December 2026)

**Finding**: the anomaly tab listed amounts and durations, with no word on
why a contract was flagged.

**Decision**: reset each feature to the median, one at a time, and name the
one that lowers the anomaly score most, in a sentence against the contract's
CPV division, with notes on doubtful inputs. **Rejected**: a separate rule
(for example "more than 10× the division median"), which could name a reason
the model does not react to.

## Profiles built on the full dataset (December 2026)

**Finding**: the demo sample holds about four contracts per buyer, too few for a
profile.

**Decision**: profiles of the 500 buyers and 500 suppliers with the most
contracts, built once on the full dataset and versioned as aggregates; masked
identifiers are left out. **Rejected**: profiles computed live on the demo
sample, which would describe a handful of contracts.

## A drift report before using a new download (December 2026)

**Finding**: the source is rebuilt every day, and nothing said whether a new
file was safe to use.

**Decision**: compare the new file with the previous one, with fixed warning
and alert thresholds and an exit code of 1 on alert. The report is also run on
files broken on purpose, to check what it catches. That test found two faults,
fixed since: CPV codes cut to two digits went unseen, and a mere change of
case in the procedures raised an alert. **Rejected**: distribution distances
alone, since two files that share 99.8% of their contracts always look alike.

## The search model stays MiniLM (December 2026)

**Finding**: the earlier comparison of embedding models rested on 4 themes and a
keyword ground truth.

**Decision**: a new benchmark, with 40 queries written before any result, a
development half and a test half, blind judgements of the pooled results, and
a rule fixed in advance (+0.03 NDCG@10 on development, at most 500 MB more and
2 s per query). BM25 + e5-small won on development (+0.065) but gained only
+0.023 on test, interval [-0.032; 0.087]: the default stays BM25 + MiniLM.
**Rejected**: switching to the rerankers, which did best on test but were not
the system chosen on development; choosing them now would use the test to
choose.

## A person checks the AI judgements (December 2026)

**Finding**: every judgement of the search benchmark comes from one AI assistant.

**Decision**: a person judges 200 of the same pairs (5 per query, seed 42),
without seeing the AI label. The rule is committed before the annotation: a
Cohen's kappa of at least 0.6 lets the AI judgements stand; below, the
benchmark is reported as unreliable. **Rejected**: letting the person review
the AI labels, which would measure deference rather than agreement.

## The map starts in 2024 (December 2026)

**Finding**: in 2024 the data changed format: new sources, new procedure labels,
and a bid count filled for about 80% of contracts instead of 16 to 21% before.
The share without competition doubles that year and the single-bid share rests
on 210 contracts in 2019.

**Decision**: the map offers 2024 onwards only; the yearly lines keep every year
from 2019 with the change marked, and a single-bid share is drawn only where
the bid count is filled for at least half of the contracts and 200 times.
**Rejected**: a map over every year at once, which would mix two formats.
**Outline**: Natural Earth (public domain); the Etalab outlines could not be
downloaded from this network, and another common file had no licence.

## Cross-cutting practices

### One commit = one logical change

**Decision**: split commits by nature (code / tests / documentation), rather
than grouping everything into a single catch-all commit.

**Why**: makes it possible to find quickly, through `git log`, when and why a
precise change was made — useful for oneself during the project, and for
anyone rereading the history later.
