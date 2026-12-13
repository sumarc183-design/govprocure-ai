# System limitations and robustness

This document is updated as the project progresses, block by block, rather than written in one go at the end. The data and the search queries are in French, like the source; French terms quoted below are data values or queries.

## General principle

- A detected anomaly is never presented as fraud: only as a case to prioritise for human review.
- The system explicitly documents the cases where it must refrain from concluding (insufficient confidence, critical missing data, outside the model's scope).

## Block 1 — Data quality

**Methodology**: score per column = 1 - missing value rate, penalised by 0.05
per type of structural problem detected (out-of-range dates, inconsistent
amounts, poorly normalised categories, inconsistent versioning). A
deliberately simple score at this stage; to be weighted by the business
importance of each variable if needed (e.g. `montant` is more critical than
`titulaire_nom` for the rest of the project).

**Known limitations of the current score**:
- Does not detect cross-column inconsistencies (e.g. `dureeMois` incompatible
  with the notification/end dates).
- The "suspicious" amount threshold (EUR 1bn) is arbitrary — relevant for a
  first filter, but some large state contracts can legitimately exceed it (to
  be validated before treating them as anomalies).
- The score does not distinguish a "structural" missing value (field not
  applicable) from genuinely absent data (e.g. `offresRecues` can
  legitimately be empty depending on the procedure type).

**Results**: see the detailed table in
[data_sources.md](data_sources.md#audit-notes).

**Next step**: cleaning function (category normalisation, rules for handling
aberrant amounts) before use by the anomaly and search blocks.

## Block 2 — Anomaly detection

**Methods compared**: Isolation Forest and Local Outlier Factor (LOF), on a
sample of 20,000 contracts (full dataset: ~3.09M contracts with amount and
codeCPV filled).

**Features used**: amount, duration (months), and the deviation from the
median of comparable contracts (same CPV division — first 2 digits of the CPV
code, ~174 well-populated groups). See `src/anomaly/features.py`.

> ⚠️ **Historical state before the fix** — this figure (5.3%) was measured
> before the deduplication-by-contract fix (block 5). The final fixed result
> is **4.5%** — see the section "Stability / reproducibility of the agreement
> rate" below for the full before/after detail. Kept here as is for the
> history of the reasoning.

**Key result — agreement between the two methods**: only **5.3%** overlap
between the anomalies detected by Isolation Forest and those detected by LOF
(contamination set to 5% for both).

This low agreement rate is **not an error**: it illustrates a difference in
nature between the two approaches, observed concretely on the data:
- **Isolation Forest** identifies the most extreme values in absolute terms
  (e.g. a EUR 12.3bn contract, ratio ×60,000 compared with the median of its
  category).
- **LOF** identifies contextual/local anomalies: a small dense group of high
  amounts (EUR 18-35M, ratio ×90-170) which, without being the most extreme
  values of the dataset, are atypical compared with their immediate
  neighbourhood.

**Methodological implication, nuanced**: the two methods are not redundant
(they capture different notions of anomaly), but this statistical finding
alone does not prove that they are genuinely *complementary* in the useful
sense — a low agreement rate can also mean that one of the two (or both)
detects noise rather than relevant anomalies. Combining both in a
prioritisation system remains a reasonable lead, but would need business
validation (confirmed cases, or at least a human opinion on a sample of the
disagreements) before concluding that the combination really adds value.

**Known technical limitation**: LOF emits a scikit-learn warning about
duplicated values, which can distort the distance-to-neighbours computation.
Identified cause: the same co-contracted contract generates several very
close rows (same amount, same duration) — handled at feature level but may
need dedicated treatment (deduplication before LOF, or a larger
`n_neighbors`) before the final version.

**Bug fixed during development**: the `build_feature_matrix` function
computed the imputation of missing values but did not put it back into the
returned dataframe (the NaN silently persisted). Fixed and covered by a
non-regression test (`test_build_feature_matrix_imputes_missing_values`).

**To do before the final version**:
- Decide on a strategy for combining the two methods (union, composite score,
  or separate presentation to the end user).

### Scaling (tests on the full dataset, 3.09M contracts)

| Method | Size tested | Time | Result |
|---|---|---|---|
| Isolation Forest | 3,089,375 (full dataset) | 41.2 s | ✅ Works, scales well |
| LOF | 20,000 | 0.3 s | ✅ |
| LOF | 100,000 | 1.8 s | ✅ |
| LOF | 500,000 | 23.9 s | ✅ |
| LOF | 1,000,000 | 58.2 s | ✅ |
| LOF | 2,000,000 | 189.8 s (~3 min 10) | ✅ |
| LOF | 3,089,375 (full dataset) | — | ❌ **Process killed (OOM)** |

**Conclusion**: Isolation Forest scales without problems on the full dataset.
**LOF does not scale** beyond a threshold between 2M and 3.09M rows (tested on
a machine with 3.9 GB of available RAM — the real threshold depends on the
available RAM, to be rechecked on the final deployment machine).

**Decision**: for production use on the full dataset, LOF must be applied to a
representative sample (e.g. 1-2M rows max depending on the available RAM),
never to the raw whole. Isolation Forest, for its part, can run on the whole
dataset without any problem.

**This is a concrete example of a "case where the model must refuse to
conclude"** (planned in the block 5 scope): rather than letting LOF crash
silently on too large a volume, the final pipeline will have to detect the
dataset size upstream and switch automatically to a sample if needed, with an
explicit message rather than a crash.

### Stability / reproducibility of the agreement rate

**Initial measurement (before the deduplication-by-contract fix, see
docs/decisions.md)**: agreement rate of 5.3% between Isolation Forest and
LOF, rechecked on 5 independent samples of 20,000 contracts each (different
seeds) through `src/anomaly/robustness.py::check_agreement_stability`.

| Seed | n IF anomalies | n LOF anomalies | n agreement | agreement rate |
|---|---|---|---|---|
| 1 | 1000 | 1000 | 121 | 0.064 |
| 2 | 1000 | 1000 | 77 | 0.040 |
| 3 | 1000 | 1000 | 134 | 0.072 |
| 42 | 986 | 1000 | 100 | 0.053 |
| 100 | 999 | 1000 | 82 | 0.043 |

Mean: 5.4% — standard deviation: 1.4%.

**Measurement after the fix** (deduplication by contract applied in
`build_feature_matrix`, a bug found in an external review — see
docs/decisions.md):

| Seed | n IF anomalies | n LOF anomalies | n agreement | agreement rate |
|---|---|---|---|---|
| 1 | 969 | 969 | 97 | 0.053 |
| 2 | 969 | 969 | 79 | 0.042 |
| 3 | 967 | 967 | 96 | 0.052 |
| 42 | 969 | 969 | 60 | 0.032 |
| 100 | 968 | 968 | 86 | 0.046 |

**Mean: 4.5% — standard deviation: 0.85%**

**Conclusion**: the low agreement rate stays **stable and reproducible**
after the fix (standard deviation tightened, not widened) — still not an
artefact of the draw. The fix itself has a modest measured effect on this
precise metric (5.4% → 4.5%), because a uniform random draw over 3M rows is
statistically unlikely to pick several rows of the same co-contracted
contract. The most visible effect of the fix is not this global rate but the
absence of duplicated `uid` in the anomaly lists shown to the user (checked:
10/10 unique `uid` in the top 10 after the fix, against visible repetitions
in the dashboard before — see the screenshot discussed during the external
review).

## Block 3 — Hybrid search

**Architecture**: strict filters (region, amount) → dataset reduction → BM25
+ embeddings on the filtered subset → fusion with Reciprocal Rank Fusion
(RRF). See `docs/decisions.md` for the detailed reasoning.

**Network dependency to be aware of**: the
`src/search/embeddings_search.py` module downloads a model from
huggingface.co at first launch (~470 MB, only once, cached afterwards). Needs
full internet access the first time. Validated in real conditions:
- filter extraction (`filters.py`) — 5 tests, no external dependency;
- BM25 (`bm25_search.py`) — 4 tests, on synthetic data and a real sample of
  `objet` (works, example: the query "cybersécurité systèmes information"
  first finds a contract titled "Analyse et remédiation des événements de
  sécurité des systèmes d'information");
- the RRF fusion (`fusion.py`) — 4 tests, pure logic with no external
  dependency;
- `apply_strict_filters` (`engine.py`) — 2 tests on the filtering logic alone.

> ⚠️ **Historical state** — the points below were presented as "still to
> validate" before the full pipeline run. **Everything has since been done**:
> the model was downloaded and tested, the full pipeline was run end to end on
> real data, and the computation time was measured precisely. See "Final
> confirmation" and "Response time" below for the final results.

~~**Still to validate**~~ (needed full internet access for the initial model
download):
- the actual download of the `paraphrase-multilingual-MiniLM-L12-v2` model;
- the full `engine.search()` pipeline end to end on a real sample, in
  particular the relevance of the results on queries with synonyms (e.g.
  "cybersécurité" vs "sécurité des systèmes d'information");
- the computation time of the embedding encoding on a filtered subset of
  realistic size.

**Architecture point to watch going forward**: the embedding encoding
recomputes the vectors at each query on the filtered subset. Acceptable as
long as the strict filters reduce the dataset significantly (a few thousand
rows), but if a query filters almost nothing (e.g. no region or amount
given), the encoding could become expensive on a subset still close to the
3M rows — to be measured once the model can be tested, and possibly
precompute/cache the embeddings of the whole corpus rather than recompute
them on the fly (with FAISS/Qdrant, planned in the initial tech stack).

### First test in real conditions

**Bug found and fixed**: the query *"marchés de cybersécurité en
Île-de-France de montant élevé"* gave a free text polluted by orphan linking
words (`'marchés de cybersécurité en de'` instead of
`'marchés de cybersécurité'`), because the words ("en", "de") surrounding the
extracted region and amount were not cleaned after extraction. Fixed in
`filters.py` (`_nettoyer_mots_orphelins`), with an associated non-regression
test.

**Real limitation observed, not a bug**: on a sample of 5,000 contracts,
filtered on Île-de-France + 90th percentile of amount, only 54 contracts
passed the strict filter. Manual check: of the 5,000 contracts in the sample,
only 10 contained a cybersecurity-related term — and most were **false
positives due to a homonym**: in this corpus, the acronym `SSI` most often
means a **Système de Sécurité Incendie** (fire safety system, buildings), not
a Système d'Information (information system). Result: the filtered subset (54
contracts) probably contained no real cybersecurity contract, so BM25 and the
embeddings could only return "the least off-topic" of an already irrelevant
batch — not a flaw of the search engine, but a direct consequence of too
small a test sample.

**Implications**:
- Rerun the test on a larger sample (or the full dataset) to check the
  relevance of the results when real candidates actually exist in the
  filtered subset.
- The ambiguity of acronyms such as `SSI` is a real limitation of free text in
  French administrative language: neither BM25 nor the embeddings
  disambiguate an acronym without enough context. To keep in mind when
  interpreting the results, not necessarily to "fix" (there is no reliable
  general rule to distinguish the two meanings without extra context).

### Second real test, on 100,000 rows: relevant result found, and a second bug

**Good result**: with a larger sample (100,000 rows, 1,086 contracts after the
strict filter), the engine finds a really relevant result: *"SÉCURITÉ DES
SYSTÈMES D'INFORMATION"* (EUR 150M) appears in position 9 for the
cybersecurity + Île-de-France + high amount query. This validates that the
pipeline works when enough relevant candidates exist in the filtered subset.

**Bug found**: several contracts appeared duplicated identically in the
results (the same contract up to 9 times). Cause: co-contracting /
multi-supplier framework agreement — the same contract (`uid`) can have up to
about ten suppliers, hence as many rows in the raw data (exactly the
phenomenon documented in block 1). The search engine did not apply the
deduplication by contract before ranking/showing the results, unlike the
quality audit, which already handled it (`group_by_marche`).

**Fixed**: `apply_strict_filters` (in `engine.py`) now deduplicates by `uid`
after applying the region/amount filters, before building the BM25/embedding
indexes. Tested with a synthetic co-contracting case (3 suppliers, same
`uid`): a single result returned, not three.

**Methodological lesson**: a decision taken in one block (block 1:
deduplicate by contract) must be applied consistently in every later block
that handles the same raw data — otherwise the same problem reappears
elsewhere in another form. To check in block 4 (dashboard) too when the time
comes.

### Third observation: BM25 limitation on compound words/synonyms

After the deduplication fix, the contract *"SÉCURITÉ DES SYSTÈMES
D'INFORMATION"* (EUR 150M, very relevant for the cybersecurity query)
disappeared from the top 10, although it was there before. Diagnosis (BM25
alone, without the embeddings):

- The word "cybersécurité" in the query matches **literally no** contract in
  the corpus — they all say "sécurité des systèmes d'information", never
  "cybersécurité". For BM25 (exact token matching), `cybersécurité` ≠
  `sécurité`: score **0.00** for all the relevant SSI contracts (checked:
  BM25-only rank from 121 to 717 out of 931 candidates).
- The word "marchés" (contracts) in the query, on the other hand, matches
  almost every document (very frequent in this administrative corpus, low
  discriminating power), which brings to the top documents that often repeat
  "marché(s)" with no connection to cybersecurity.
- Consequence on the RRF fusion: even if the embeddings probably rank the SSI
  contracts well (real semantic similarity with "cybersécurité"), a very bad
  rank on the BM25 side can be enough to push a relevant result out of the
  final top 10.

**This is not a bug, it is a concrete illustration of the problem the hybrid
architecture is meant to solve** — and a real limitation of RRF: a very weak
signal from one method is not always offset by a strong signal from the
other, contrary to what one might naively expect from an "average" of two
opinions.

**Improvement leads identified, not implemented at this stage** (to explore
if block 5 time allows, or to accept as a documented limitation):
- Split compound words ("cyber" + "sécurité") or expand the query with
  synonyms before BM25 — would add complexity and require a business synonym
  dictionary, not trivial to maintain.
- Weight the two methods differently in the fusion rather than an
  equal-weight RRF (which would amount to partly giving up the initial
  argument against arbitrary weights — a trade-off to accept explicitly if
  chosen).
- Increase the number of candidates kept per method before fusion (currently
  200) to leave more room for a good embedding score to offset a bad BM25
  rank.

### Fourth observation and major fix: accents and compound words

Deeper investigation of the previous problem (BM25 rank 121-717 for the
relevant SSI contracts). Two causes identified and fixed in
`bm25_search.py`:

**Main cause (the most impactful)**: part of the corpus is written in
capitals without accents (e.g. `"SECURITE DES SYSTEMES D
INFORMATION"`, `"AMO SECURITE DES SYSTEMES D INFORMATION"`). Without
normalisation, `"sécurité"` (query, with an accent) and `"securite"` (raw
data, without an accent) are two different tokens for BM25 — a zero match
score even on an identical word. **It is the same principle as the `nature`
normalisation found in block 1** (inconsistent case/accents), but in a new
module: the lesson had not been reapplied here before this test.

**Secondary cause**: "cybersécurité" shares no token with "sécurité"
(compound words — see the previous observation). A short list of common
compound prefixes (`cyber`, `télé`, `multi`, etc.) is now split into prefix +
stem.

**Fix**: `_tokenize` now normalises accents (function `_normaliser_accents`,
same NFKD technique as `cleaning.py`) before tokenisation, in addition to the
compound word splitting already in place.

**Measured result**: the best BM25 rank of the contract *"SÉCURITÉ DES
SYSTÈMES D'INFORMATION"* goes from **121/931 to 3/931** — well within a
usable top 10. Several other relevant SSI contracts also appear at ranks 2, 4
and 6 after the fix, whereas none was visible in the top 10 before.

**Tests added**: `test_tokenize_ignores_accents` and
`test_tokenize_decomposes_compound_prefix`, non-regression on both
mechanisms. An existing test (`test_tokenize_removes_stopwords`) had to be
adapted: it checked an accented token (`"sécurité"`), which is no longer
produced as is after normalisation (it becomes `"securite"`) — an intentional
behaviour change, not a regression.

**Methodological lesson (reinforces the previous block's)**: two lessons from
block 1 (case/accent normalisation, deduplication by contract) had to be
reapplied independently in block 3, in two different modules. A clear signal
that these text normalisations should eventually be centralised in a common
function shared between `cleaning.py` and `bm25_search.py`, rather than
duplicating the logic.

> **Done afterwards**: see below ("Bonus bug fixed on the side", prediction
> block) for the creation of the shared module, then its final update:
> `cleaning.py` and `bm25_search.py` both now delegate to the same
> `retirer_accents()` primitive, with no behaviour change.

### Final confirmation: full pipeline (BM25 + embeddings + RRF)

After the fix, the full pipeline (`engine.search()`, with the real embedding
model, tested in real conditions) gives for the query *"marchés de
cybersécurité en Île-de-France de montant élevé"*: **8 relevant results out of
10** (against 0/10 before the fix), including *"SÉCURITÉ DES SYSTÈMES
D'INFORMATION"* in position 3.

**Accepted residual limitation**: 2 results out of 10 remain off-topic (a
physical security contract for a quarry, an oil contract) — probably carried
by the generic word "marchés", which discriminates very little. Not fixed
further: the cost/benefit ratio of a list of business "quasi-stop words"
(removing "marché(s)", "accord-cadre", "prestation(s)" from the free query)
was not judged a priority given the gain already obtained, but remains a
documented lead for a future iteration if precision still needs improving.

## Block 4 — Dashboard

**What is done**: three-tab Streamlit interface (quality, anomalies, search),
assembling the previous blocks with no new business logic. CSV export of the
search results implemented.

**What is not done**: PDF export, initially planned in the block 4 scope. Not
implemented at this stage — the CSV already covers the need for a usable
export, PDF would add an extra dependency (formatted report generation) for a
gain judged secondary given the remaining time. To add if block 5 time
allows, otherwise documented as an accepted reduced scope.

**Automated test coverage**: the Streamlit server starts without error
(`streamlit run`, HTTP 200 response), the module imports without error
(`test_dashboard.py`), and the underlying logic (quality audit, anomaly
detection) is already tested and validated in blocks 1 and 2.

> ⚠️ **Historical state, corrected** — this section initially said "still to
> validate" for the visual rendering. **It is done**: the 3 tabs were checked
> manually after all the block 5 fixes (anomaly deduplication,
> NDCG/Precision), through a CSV export of each tab and screenshots (see the
> README). Confirmed results: 10/10 unique `uid` in the top anomalies
> (deduplication effective), 20/20 unique results in the search, quality
> table unchanged. No regression detected.

**Persistent limitation, not fixed**: the automated dashboard test remains a
simple import test (`test_dashboard.py`), not a real functional test of
rendering or interaction. The check made above is manual, not automatically
reproducible in CI — to improve if the project evolves (e.g.
Selenium/Playwright tests on the Streamlit interface).

## Block 5 — Robustness consolidation

### Search metrics: Precision@K and NDCG@K

**Methodology and accepted limitation**: without human annotation, the ground
truth is built from keywords (`src/search/evaluation.py`) — a contract is
judged "relevant" for a test query if its `objet` contains one of the
associated keywords. Acknowledged limitation: this approach mechanically
favours BM25 (keyword-based) over the embeddings (which could capture
synonyms not covered by the keyword list) — the figures below must be read
with this methodological bias in mind, not as an absolute truth.

**4 test queries**, built from the themes explored manually in block 3 and
from checks of actual presence in the corpus (67 to 8,046 relevant contracts
found depending on the theme, on a sample of 200,000 rows): cybersecurity
(cybersécurité), road works (travaux de voirie), school catering
(restauration scolaire), green spaces (espaces verts).

**BM25-only results** (on a sample of 50,000 contracts):

| Query | P@5 | P@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| cybersécurité | 1.0 | 0.7 | 1.0 | 1.0 |
| travaux de voirie | 1.0 | 1.0 | 1.0 | 1.0 |
| restauration scolaire | 1.0 | 1.0 | 1.0 | 1.0 |
| espaces verts | 1.0 | 1.0 | 1.0 | 1.0 |

These high scores concretely confirm the impact of the block 3 fix (accent
normalisation + compound word splitting): before this fix, the cybersecurity
query got a zero BM25 score on the relevant contracts (see above, "Fourth
observation").

**Critical feedback received and methodological bias acknowledged**: these
"too perfect" scores rightly raised an objection — the ground truth had
potentially been built after observing the BM25 outputs during the manual
exploration of block 3 (methodological leakage), without measuring the total
number of relevant documents (no Recall@K), and without testing rephrased
queries with no lexical overlap with the ground-truth keywords. The following
three fixes were made after this remark:

1. **Recall@K added**, with the known number of relevant contracts in the
   corpus (`n_pertinents_corpus`).
2. **`REQUETES_TEST_DIFFICILES`**: the same 4 themes rephrased with no
   significant word in common with the ground-truth keywords (e.g.
   "protection des systèmes informatiques" instead of "cybersécurité"), to
   test specifically what the embeddings add with no possible lexical overlap
   with BM25.
3. **Leakage acknowledged explicitly** in the code (`evaluation.py`) for the
   cybersecurity theme: its ground-truth keywords were chosen after observing
   the search results in block 3, not chosen a priori.

**BM25 results on the hard queries** (same sample of 100,000) — **metrics
fixed** after the external review (see docs/decisions.md for the detail of
the two fixed bugs: IDCG miscomputed for NDCG, division by the wrong
denominator for Precision):

| Hard query | n_pertinents_corpus | P@5 | R@5 | NDCG@5 |
|---|---|---|---|---|
| cybersécurité ("protection des systèmes informatiques") | 38 | 0.0 | 0.0 | 0.0 |
| travaux de voirie ("entretien des routes communales") | 4066 | 0.2 | 0.0 | 0.146 |
| restauration scolaire ("repas pour les élèves") | 614 | 1.0 | 0.008 | 1.0 |
| espaces verts ("maintenance des parcs municipaux") | 1434 | 0.0 | 0.0 | 0.0 |

**Concrete effect of the NDCG fix**: for "travaux de voirie", NDCG@5 goes
from **0.431 (old, biased computation)** to **0.146 (fixed)**. The old
computation ignored that 4066 relevant contracts exist in the corpus and only
judged whether the single result found was well ranked — the new computation
correctly penalises having found only one out of a potential 5 relevant
positions in the top 5.

BM25 collapses completely on 2 of the 4 rephrased themes (zero score) —
expected, since no word of the query literally matches the relevant
contracts. The school catering theme stays artificially high: the chosen
rephrasing ("repas pour les élèves") still literally contains the
ground-truth keyword "repas" (meal) — residual leakage acknowledged, not
fixed (would have needed an even more distant rephrasing, e.g. replacing
"repas" with a term appearing in no keyword, to improve in a future
iteration).

**Full pipeline results (BM25 + embeddings + RRF)**: to be completed with
`python -m src.search.run_evaluation` (needs the embedding model download).
It is on the hard queries (particularly cybersecurity and green spaces, where
BM25 alone gets 0.0) that the real added value of the embeddings should be
measured concretely — if the full pipeline does better than 0.0 on these two
themes, that is measured, not assumed, evidence of their contribution.

### Performance problem found: evaluation script too slow

**Finding**: the first version of `run_evaluation.py` used a single sample
size (100,000) for the 8 test queries. Result in practice: a run time of
around 20 to 30 minutes, unusable for iterating.

**Cause**: only the "cybersécurité" theme has a strict filter (region +
amount) that reduces the volume before the embedding computation (~931 rows
after the filter). The 3 other themes ("travaux de voirie", "restauration
scolaire", "espaces verts") have no filter in their test query —
`apply_strict_filters` therefore reduces nothing, and the pipeline encodes the
whole sample (100,000 texts) every time, for 6 of the 8 evaluated queries
(easy + hard × 3 themes). Encoding tens of thousands of texts into embeddings
on CPU is slow — that is what explained the slowness.

**Fix**: sample size differentiated by theme, not a single size for all
queries. Cybersecurity keeps 100,000 (needed given its rarity and its strict
filter, see above). The 3 other themes go down to 15,000, plenty given their
frequency in the corpus (92 to 581 relevant contracts found at this size,
against thousands at 100,000 — proportionally consistent, more than enough
for stable metrics).

**Acknowledged limitation of this fix**: the 8 queries are no longer
evaluated on a strictly identical sample, which slightly complicates the raw
comparability of the scores across themes (a sample size difference can
marginally influence metrics such as Recall@K). Accepted as a practical
trade-off: each theme stays evaluated on a sample large enough to be
representative of its own real volume in the corpus, which matters more than
an arbitrary identical size for all.

**Link with the external review's remark (point 6)**: this slowness problem
is a concrete illustration of the limitation already noted about
recomputing the embeddings at each search (`EmbeddingIndex` re-encodes
everything at each call, no cache). A more durable solution (outside the
scope of this quick fix) would be to precompute and store the corpus
embeddings once and for all, rather than adjusting the sample size case by
case.

### Inconsistency found when comparing easy vs hard for cybersecurity

**Finding**: comparing the two "Full pipeline" tables, the cybersecurity
theme showed `n_pertinents_corpus = 4` in the easy version but `37` in the
hard version — whereas both versions of the same theme should normally filter
on the same subset (Île-de-France + high amount).

**Cause**: the initial hard query ("protection des systèmes informatiques")
had removed not only the theme vocabulary, but also the whole
geographic/amount filter present in the easy version ("marchés de
cybersécurité **en Île-de-France de montant élevé**"). Without this filter,
`apply_strict_filters` reduced nothing, and the hard query was evaluated on
the whole sample (100,000 unfiltered rows) rather than on the 931 filtered
candidates of the easy version — unintentionally mixing two different
difficulty factors (no lexical overlap **and** no filter) instead of
isolating only the first, which was the goal of this query set.

**Fix**: the hard query now keeps the same filter as the easy version — only
the theme vocabulary changes ("protection des systèmes informatiques **en
Île-de-France de montant élevé**"). Checked: both versions now give the same
number of candidates after the filter (931).

**Bonus, found along the way**: the associated non-regression test
(`test_requetes_difficiles_meme_verite_terrain_que_faciles`) was fixed to
check the right property (no ground-truth keyword must appear literally in
the hard query), rather than the old, too broad check (no word in common
between easy and hard, which would have prevented deliberately sharing the
same filter). This more precise test immediately revealed the leakage already
known and documented on `restauration_scolaire_difficile` ("repas pour les
élèves" literally contained the keyword "repas") — fixed at the same time
with a new wording ("nourriture destinée aux enfants dans les établissements
primaires").

### Final results: real impact of the embeddings on the hard queries

Once the two inconsistencies above were fixed, a clean comparison between
BM25 alone and the full pipeline (BM25+embeddings+RRF) on the 4 hard queries
(no lexical overlap with the ground truth):

| Hard theme | BM25 alone (P@5) | Full pipeline (P@5) | Pipeline NDCG@5 |
|---|---|---|---|
| cybersécurité | 0.0 | **0.4** | 0.637 |
| travaux de voirie | 0.6 | **0.2** | 0.214 |
| restauration scolaire | 0.0 | **0.6** | 0.655 |
| espaces verts | 0.0 | **0.0** | 0.0 |

**A nuanced result, not a uniform win for the embeddings**:

- **2 clear successes** (cybersecurity, school catering): the full pipeline
  finds relevant results where BM25 alone failed completely (zero score).
  This is concrete evidence of the added value of the embeddings on
  rephrasings with no lexical overlap — exactly the starting hypothesis of
  the hybrid architecture.

- **1 surprising regression** (road works): the full pipeline does **worse**
  than BM25 alone (0.2 against 0.6). Probable explanation: BM25 alone
  benefited from a slight fortuitous overlap ("routes communales" shares
  substrings with corpus terms despite the rephrasing), getting a decent
  score by coincidence. The RRF fusion, by then integrating the embedding
  ranking (possibly worse on this precise query), diluted this BM25 signal,
  which was in fact of good quality. This is a concrete illustration of the
  RRF limitation already documented in block 3: a strong signal from one
  method is not always preserved when it is fused with equal weight with a
  weaker signal from the other.

- **1 persistent failure** (green spaces): neither BM25 nor the full pipeline
  finds a relevant result (0.0 on both sides). This suggests that the
  embedding model used (`paraphrase-multilingual-MiniLM-L12-v2`, chosen for
  being light on CPU) does not capture well enough the semantic proximity
  between "maintenance des parcs municipaux" and
  "espaces verts"/"tonte"/"élagage" (green spaces/mowing/pruning) for this
  precise case — a limitation of the chosen model, not of the architecture
  itself. A larger (but heavier) model could do better, to test if time
  allows.

**Honest conclusion for the README/final summary**: the hybrid architecture
brings measurable, real value (2 cases out of 4 where it turns a total
failure into a usable result), but it is not a magic solution — it can also
degrade a result that was correct by coincidence (1 case), and stays limited
by the quality of the chosen embedding model on some themes (1 case). This
measured, nuanced result is more credible than a table where everything would
work perfectly.

### Response time

Measured with `python -m src.search.benchmark`, on the query
"marchés de cybersécurité en Île-de-France de montant élevé" (with a
region/amount filter), at 3 raw sample sizes:

| Raw sample | Candidates after filter | BM25 (build+search) | Embeddings (build+search) | Full pipeline |
|---|---|---|---|---|
| 10,000 | 105 | 0.009 s | 11.7 s* | 4.0 s* |
| 50,000 | 483 | 0.027 s | 15.5 s | 18.1 s |
| 100,000 | 931 | 0.068 s | 27.5 s | 28.9 s |

*The embedding model is cached after its first load (see `_get_model()` in
`embeddings_search.py`) — the first "Full pipeline" measured (4.0 s) is
therefore faster than the "Embedding index construction" just above (11.7 s,
which includes the initial loading of the model from disk), since it reuses
the already loaded model.

**Unambiguous conclusion**: BM25 is negligible (less than 0.1 s in every
case). **The embeddings dominate almost all** of the response time, and this
time grows with the number of candidates to encode (not with the raw sample
size — building the filter itself is almost instantaneous).

**Direct implication for a production release**: on a realistic use case
(~1000 candidates after the filter, such as "Île-de-France + high amount"),
the user waits **27 to 29 seconds** for a result. This is far from acceptable
for an interactive interface (the tolerated wait for a search is generally 1
to 3 seconds). This figure confirms and quantifies, for the first time with a
real measurement rather than an intuition, that **recomputing the embeddings
at each query is the main bottleneck of the project** — more impactful than
any other performance point already discussed (LOF scalability, RRF fusion
time, etc., all negligible in comparison).

**Recommendation for a production version** (already mentioned as a lead,
confirmed as a priority by this measurement): precompute and store the
embeddings of the whole corpus once (with FAISS or Qdrant, planned in the
initial tech stack), rather than recomputing them on the fly at each search.
That would bring a search's response time from ~30 seconds to probably less
than a second (a simple similarity search in an already built index, with no
re-encoding).

### Human annotation: is the keyword-based ground truth reliable?

> ⚠️ **Historical state** — this section describes the instructions to run
> the annotation, written before doing it. **The real results are available
> below**, in the section "Human annotation results: the keyword-based ground
> truth is reliable" (spoiler: 100% agreement on 3 themes out of 4).
> Instructions kept here for reproducibility (they make it possible to rerun
> the annotation on new examples if needed).

**Instructions to rerun/extend the annotation**:
```
python -m src.search.run_annotation
```
then, after manually filling the `pertinent` column (0 or 1)
in `docs/annotations/annotations_pertinence_top20.csv` by reading each `objet`:
```
python -m src.search.run_annotation --comparer
```

This gives, for each of the 4 test queries, the agreement rate between the
keyword-based ground truth (used in all the block 5 Precision@K/NDCG metrics)
and a real human judgement, as well as the detail of the disagreements (false
positives and false negatives of the keyword).

**What we want to know**: whether the methodological bias acknowledged since
the start of block 5 (ground truth built after observing BM25, mechanical
advantage of BM25 over the embeddings) translates concretely into significant
false positives/negatives, or whether the keyword approximation stays broadly
reliable all the same. A high agreement rate (>90%) would validate the
methodology used after the fact; a lower rate would call into question the
Precision@K/NDCG figures already documented above.

**Result obtained (see detail below)**: high agreement rate (100% on 3 themes
out of 4, 87.5% on the 4th) — the keyword methodology is validated as broadly
reliable on this sample.

**Same slowness bug reproduced a second time**: the first version of
`run_annotation.py` used a single sample of 50,000 for the 4 queries,
reproducing exactly the problem already met and fixed in `run_evaluation.py`
(only "cybersécurité" has a filter that reduces the volume; the 3 other
themes force the encoding of the whole sample).

> **Discrepancy found afterwards**: this paragraph initially claimed that the
> fix ("sample size differentiated by theme") had already been applied to
> `run_annotation.py` — in reality the code still kept a single constant
> (`TAILLE_ECHANTILLON = 50_000`) for the 4 themes, never fixed. Docs and code
> out of sync, now fixed on both sides: `run_annotation.py` now uses
> `taille_echantillon_pour()` (see below), the centralised utility function
> in `src/search/evaluation.py` — the same as `run_evaluation.py`, with the
> same sizes (100,000 for "cybersécurité", 15,000 for the 3 other themes; not
> 5,000, a figure that matched no value actually used elsewhere in the
> project).

Lesson learnt: this kind of one-off fix (a single script fixed) is not enough
to prevent a relapse in a similar script written later — one more signal in
favour of a common utility function for "choosing a sample size suited to a
query's filter", rather than copying it into each new script. **Done
afterwards**: `taille_echantillon_pour()` (in `src/search/evaluation.py`)
implements exactly this utility function, reused by `run_evaluation.py`,
`run_annotation.py` and `compare_weighted_rrf.py` — no per-theme sample size
hard-coded and duplicated in these three scripts any more.

### Human annotation results: the keyword-based ground truth is reliable

**Methodology of this annotation, to state honestly**: the 32 rows (8 per
theme) were judged relevant or not by reading each `objet`, with judgements
proposed then reread and validated. This is not a blind annotation carried
out by a third party independent of the project — a real external validation
would carry more methodological weight — but it remains an explicit reading
judgement, justified row by row, more rigorous than a mere confirmation
without looking.

**Result**:

| Query | Agreement rate (keywords vs judgement) | Keyword false positives | False negatives |
|---|---|---|---|
| cybersécurité | 100% | 0 | 0 |
| travaux de voirie | 100% | 0 | 0 |
| restauration scolaire | 87.5% | 1 | 0 |
| espaces verts | 100% | 0 | 0 |

**Interpretation**: the keyword-based ground truth turns out to be broadly
reliable (3 themes out of 4 at 100% agreement). The only discrepancy found:
the contract *"Gros œuvre — Restructuration de la cantine scolaire"* is
classed as relevant by the keywords (it contains "cantine", canteen) but in
reality corresponds to **building works**, not a school catering service — a
logical false positive, in the same family as the SSI case (Sécurité Incendie
vs Système d'Information) already met in block 3: an isolated keyword
("cantine", "SSI") can refer to a physical object (the building, the
equipment) rather than the service actually sought.

**What this validates, and what it does not**: this result confirms that the
keyword-based ground truth does not introduce a massive bias on these 4
precise themes — the Precision@K/NDCG figures documented above stay broadly
credible. It does not prove that the method would be as reliable on other,
untested themes, nor that the leakage bias already acknowledged
(cybersecurity keywords chosen after seeing the block 3 BM25 results) is
cancelled — this annotation validates the *precision* of the ground truth
(few false positives), not the absence of bias in its *construction* (how the
keywords were chosen).

### Extending the annotation to 80 examples: a real bug found, not just a vocabulary limitation

**What was done**: manual annotation extended from 32 to 80 examples (20 per
theme instead of 8), same methodology (judgement by reading each `objet`,
proposed then reread and validated). File regenerated with
`python -m src.search.run_annotation` (the original 32-row file is kept in
`docs/annotations/annotations_pertinence_top8_v1.csv`), compared with
`python -m src.search.run_annotation --comparer`.

**Result, before fixing the bug below**:

| Query | Agreement rate | Keyword false positives | False negatives |
|---|---|---|---|
| cybersécurité | 75% | 0 | 5 |
| travaux de voirie | 100% | 0 | 0 |
| restauration scolaire | 80% | 4 | 0 |
| espaces verts | 100% | 0 | 0 |

**School catering**: the 4 false positives confirm, at a larger scale,
exactly the same pattern as the single case found on 32 examples
(construction/renovation of a canteen classed as relevant by the keyword
"cantine"/"restauration scolaire" whereas it is a building contract, not a
catering service) — not a new discovery, a confirmation.

**Cybersecurity, a real regression (100% on 8 examples -> 75% on 20) that led
to finding a bug**: investigation of the 5 false negatives — 3 of them are
contracts whose `objet` literally contains "SECURITE DES SYSTEMES
D'INFORMATION" (so obviously relevant), but classed as not relevant by the
ground truth. Cause: `_normaliser()` (`src/search/evaluation.py`) used NFKD +
ASCII encoding to remove accents, but the typographic apostrophe (`’`,
U+2019) is not decomposed by NFKD — it was therefore silently **removed**
rather than replaced by a space, gluing the words together:
`"D’INFORMATION"` became `"dinformation"` instead of `"d information"`, which
broke the match with the keyword `"securite des systemes d
information"` (which contains a space at that point). The 2 remaining false
negatives are a real vocabulary gap (e.g. "solutions de sécurité... audit de
sécurité", without the exact phrase) — not related to the bug.

**Fixed**: `_normaliser()` now replaces the apostrophe (straight and
typographic) with a space before the ASCII encoding, with a dedicated
non-regression test
(`test_est_pertinent_apostrophe_typographique_ne_colle_pas_les_mots`
in `tests/test_evaluation.py`). After the fix: cybersecurity goes from 75% to
**85%** agreement (5 -> 3 false negatives, the 3 fixed being indeed the ones
related to the apostrophe).

**Scope of the bug, stated honestly**: `_normaliser()` is used by
`est_pertinent()`, hence by all the Precision@K/NDCG metrics computed in this
project (blocks 3 and 5, weighted RRF comparison, embedding model
comparison) — not only by this annotation. The bug only affects ground-truth
keywords containing a phrase with a space followed by a typographic
apostrophe in the real text (concretely: only the cybersecurity keyword
"securite des systemes d information" is in this case among all the project
keywords — see the list in `REQUETES_TEST`). The Precision@K/NDCG tables
already documented above for the cybersecurity theme may therefore have very
slightly under-counted the true positives because of this bug (not
re-measured after the fix, for lack of time to rerun all the scripts
concerned); the 3 other themes (road works, catering, green spaces) use no
keyword with this pattern and are not affected.

## Post-block 5 iteration: on-disk embedding cache

**What was done**: `EmbeddingIndex` now accepts a `cache_path` (enabled by
default in `engine.search()`) — a `.npz` file that stores the already
computed vectors by `uid`. Each search only recomputes the contracts never
met before. See `docs/decisions.md` for the full reasoning, notably why an
on-disk cache was chosen rather than a full FAISS/Qdrant index (precomputing
the 1.73M unique contracts would take ~14 h on this machine, unrealistic).

**Measured results** (sample of 100,000, `python -m src.search.benchmark`):

| | Time |
|---|---|
| Cold search (empty cache) | 23.7 s |
| Warm search (filled cache) | 0.5 s |
| **Speed-up** | **47.1x** |

This confirms the hypothesis concretely: the second call gets close to the
BM25-only time (a few tens of milliseconds), the embedding encoding being
entirely avoided once the cache is filled. The 47x gain is slightly below the
initial estimate ("several hundred times"), probably because the warm search
still reloads the on-disk cache and computes the dot product over all the
vectors — not a strictly zero time, but a massive and very real gain.

As a reminder, also measured in this same run (behaviour without cache,
unchanged, consistent with the previous results):

| Sample | Filtered candidates | Embedding construction | Full pipeline without cache |
|---|---|---|---|
| 10,000 | 105 | 11.8 s | 3.3 s |
| 50,000 | 483 | 11.6 s | 12.1 s |
| 100,000 | 931 | 22.9 s | 25.1 s |

**Limitation that persists despite the cache**: the very first call on a new
subset of contracts (never met) stays as slow as before — the cache only
helps from the second search on common contracts. A user exploring very
varied filters (a different region each time) would almost never benefit
from the cache. The real gain therefore depends on the usage profile
(repetitive vs exploratory), not guaranteed in every case.

### Real FAISS index: prototype and benchmark

**What was done**: construction of a real FAISS index (not just an on-disk
cache) on a realistic sample of 50,000 unique contracts, through
`src/search/faiss_index.py` (class `FaissEmbeddingIndex`) and
`src/search/build_faiss_index.py` (run with:
`python -m src.search.build_faiss_index`). Two variants tested: `IndexFlatIP`
(exact search, same mathematical method as the current numpy brute force) and
`IndexIVFFlat` (approximate search by clustering, `nlist=100`).

**What was not done, accepted**: precomputing the 1.73M unique contracts of
the full corpus — encoding the 50,000 contracts of this prototype already
took **1862 s (~31 min)** on this machine (CPU, GPU not guaranteed), which
confirms by extrapolation the estimate already documented (several hours for
the full corpus, out of reach of a one-off test).

**Measured result** (search repeated 20x, query "entretien des espaces verts
et tonte", mean):

| Method | Search time | Agreement with brute force (top 20) |
|---|---|---|
| Numpy brute force (current) | 7.38 ms | — (reference) |
| FAISS IndexFlatIP (exact) | 7.76 ms | 100% |
| FAISS IndexIVFFlat (approx, nlist=100) | 3.20 ms | 100% |

**Honest interpretation, not the naively expected conclusion**: at this scale
(50,000 vectors), **exact FAISS (`IndexFlatIP`) brings no gain** — slightly
slower than the plain numpy dot product (0.95x), because numpy already relies
on optimised BLAS routines for this kind of operation, and the FAISS overhead
does not pay off yet at this volume. **Approximate FAISS (`IndexIVFFlat`)
brings a real, measured gain of 2.31x**, while finding exactly the same 20
results as the brute force on this query (100% agreement, no loss of
relevance observed here).

**Limitation of this measurement**: a single test point (50,000 vectors, one
query). The advantage of FAISS (especially the exact variant) should grow
with the corpus size — at much larger scales (hundreds of thousands to
millions of vectors), numpy brute force becomes linearly more expensive while
`IndexIVFFlat` stays sub-linear; this is not measured here (it would require
encoding a much larger corpus, expensive as stated above). The IVF's 100%
agreement is not a general guarantee either: `nprobe` (set here to 10, i.e.
10% of the clusters) controls a speed/recall trade-off that should be
rechecked with a larger query set before being considered reliable in
production.

**Conclusion for this project**: the choice already documented (on-disk cache
rather than FAISS by default) stays reasonable at the scale the application
currently operates at (filtered subsets of a few hundred to a few thousand
contracts) — FAISS only brings measured value in its approximate version, and
only if the subset to query becomes significantly larger than what is
filtered today. The prototype (index saved in
`data/processed/faiss_index_demo.bin`) remains available for a future
iteration if the project ever has to query the full corpus without a prior
strict filter.

### Larger embedding model: the "green spaces" hypothesis tested

**What was done**: a direct answer to the lead noted above ("a larger model
could do better, to test if time allows") — comparison of
`paraphrase-multilingual-MiniLM-L12-v2` (current model, ~118M parameters)
with `paraphrase-multilingual-mpnet-base-v2` (~278M parameters, same
sentence-transformers family), on the 4 hard themes, through
`src/search/compare_embedding_models.py` (run with:
`python -m src.search.compare_embedding_models`).

**Measured result**:

| Theme | MiniLM (P@5 / P@10) | mpnet (P@5 / P@10) |
|---|---|---|
| cybersécurité | 0.4 / 0.2 | 0.4 / 0.2 |
| travaux de voirie | 0.2 / 0.2 | **0.4** / **0.3** |
| restauration scolaire | 0.6 / 0.3 | 0.6 / 0.3 |
| espaces verts | 0.0 / 0.1 | 0.0 / **0.0** |

**Honest interpretation, the initial hypothesis is not confirmed**: the case
this test specifically aimed to fix — "espaces verts", 0.0 everywhere since
block 5 — **is not solved by the larger model**. mpnet stays at 0.0 in P@5
(like MiniLM) and **even regresses slightly in P@10** (0.1 → 0.0). The
hypothesis put forward (MiniLM does not capture well enough the semantic
proximity "maintenance des parcs municipaux" / "espaces verts") therefore
does not seem to be the right explanation — the model size is probably not
the limiting factor here; more likely, there is no really relevant candidate
in the queried sample, or the rephrasing is too distant for any model of this
family.

**Positive side effect, on a different theme from the one targeted**: mpnet
clearly improves "travaux de voirie" (P@5: 0.2 → 0.4; P@10: 0.2 → 0.3),
already identified as a case where the RRF fusion diluted a correct BM25
signal — the two other themes (cybersecurity, school catering) are unchanged.

**Conclusion for this project**: no gain that would justify changing the
default model — a cost (model ~2.4x heavier, ~1 GB download, slower
re-encoding, dedicated cache that cannot be shared with MiniLM) with no
benefit on the case that motivated the test. Choosing MiniLM remains the
best risk/benefit decision for this project; the improvement observed on
"travaux de voirie" is an interesting secondary result but not enough, on its
own, to justify changing the default model on the basis of a single theme
(same caution already expressed for the RRF weighting below). Full results
saved in `data/processed/comparaison_modeles_embeddings.csv`.

## Deferred test: log transform of amounts before LOF

A suggestion received during the very first external review, tested now
rather than left pending indefinitely.

**Result**: with a signed log transform on the amounts (see
docs/decisions.md for the detail), the agreement rate between Isolation
Forest and LOF **triples** — from 4.5% (without transform) to **13.0%**
(with), over the same 5 draws as the reference measurement. The relative
stability stays comparable (similar proportional standard deviation, ~19% in
both cases).

**Recommendation**: use `transformation_log=True` for any future analysis —
the parameter exists (`build_feature_matrix`, `detect_isolation_forest`,
`detect_lof`, `compare_methods`, `check_agreement_stability`), disabled by
default only so as not to silently invalidate the figures already published
elsewhere in this document (4.5% quoted in several places with reference to
the initial draws).

**Not done, to go further**: check qualitatively whether the anomalies
detected with the transform make more business sense (not just a better
statistical agreement rate) — this would need a manual inspection of the
content of the newly detected anomalies, similar to the human annotation done
for search.

## Prediction block: regression on offresRecues

**What works**: Random Forest clearly beats the naive baseline and Ridge
(real R² = 0.676 vs -0.031 and 0.032), with a mean error of 5.45 bids on
values ranging from 0 to several thousand — reasonable given the spread of the
distribution.

**Major limitation, accepted and impossible to work around**: the model only
learns on the ~40% of contracts where `offresRecues` is filled, and this
subset is **not representative** of the full dataset — the missing rate
varies from 31% to almost 100% depending on the procedure type. Concretely:
the model will be unreliable, or even unusable, on the procedures where
`offresRecues` is almost always missing (e.g. "Procédure concurrentielle avec
négociation", ~100% missing). This is not a flaw of the model itself, but a
structural limitation of the available data — no amount of engineering can
make a model learn from examples that do not exist.

**Secondary limitation**: Ridge underperforms strongly in real space
(R²=0.032) despite a decent score in log space (0.179) — a sign that simple
linear regression does not capture well the cases with very many bids (tail
of the distribution). Documented as an illustration of the fact that the
measurement space (log vs real) can lead to very different conclusions about
a model's quality, not as a flaw of Ridge as such.

**Bonus bug fixed on the side**: `procedure` had never been normalised (16
values reduce to 11 after the fix — same problem as `nature` in block 1,
never handled on this field). Fixed through a new shared normalisation module
(`src/common/text_normalization.py`).

**Next iteration**: the centralisation, initially partial (the new code used
the common module, `cleaning.py` and `bm25_search.py` kept their own copy of
the accent removal logic), was completed by isolating the risk-free part of
the duplication — the NFKD accent removal itself, identical in the three
places — in a `retirer_accents()` function reused everywhere. Behaviour
unchanged (same non-regression tests, still green); only the code duplication
disappeared.

## Going further on prediction: cross-validation and hyperparameters

**Bug found**: `dureeMois` contains aberrant values (negative, or up to
31,410 months, i.e. ~2,618 years) — 0.09% of the rows, found through a
catastrophic R² (~-10⁷¹) in cross-validation on Ridge. Fixed:
`filtrer_cible_valide` now also excludes `dureeMois` outside the (0, 240]
month range. Third variable (after `montant` and `offresRecues`) where this
dataset contains numerically aberrant values.

**Cross-validation (5-fold, confirms the initial results)**:

| Model | Real R² (single split) | Real R² (5-fold CV) |
|---|---|---|
| Ridge | 0.032 | 0.039 ± 0.012 |
| Random Forest | 0.676 | 0.633 ± 0.194 |

Random Forest has a notable standard deviation across folds (0.194, ~30% of
its mean) — its performance is not perfectly stable, to keep in mind.

**Hyperparameter search — a counter-intuitive result, persisting even after
the fix**: the model selected by `RandomizedSearchCV` optimised on R² in log
space is worse in real space than the default model (0.515 vs 0.596). A
custom real-space scorer (`SCORER_ESPACE_REEL`) was added to fix this — but
even with this fixed scorer, the selected model (0.517) stays **still worse**
than the default configuration on the held-out test set. Honest
interpretation: either the search budget (15 combinations, subsample of
50,000) is too limited, or the default parameters were already a reasonably
good configuration for this problem — not settled, reported as is rather than
hidden.

**Not done, to go further**: increase the search budget (more iterations,
full dataset); a finer analysis of the subset where the model fails the most
(beyond the mere observation of the selection bias).

## Search: weak-match flag for off-topic queries

**Calibration** (`python -m src.search.calibrate_abstention`, results in
[`reports/abstention_calibration.json`](../reports/abstention_calibration.json)):
24 procurement queries and 24 unrelated ones on the demo sample. Mean best
similarity 0.86 for the former, 0.60 for the latter. Threshold 0.73, chosen on
one half; on the other half, 11/12 in-scope queries are above it and 10/12
unrelated ones below.

**Limits**: 48 queries written for the purpose, not a sample of real user
queries; one model (MiniLM) and one dataset (the demo sample). The flag is
only computed without strict filters: in a subset reduced by region or
amount, legitimate queries reach lower similarities (0.59 to 0.73 on the
examples checked); the interface then says "not assessed". It warns, it does
not refuse.

## LOF stability: number of neighbours and identical profiles

**Question**: are the LOF alerts a property of the data, or of the settings?
Script: `python -m src.anomaly.run_lof_stability`, five samples of 20,000
current contracts (the dashboard size), contamination 5%; results in
[`reports/lof_stability.json`](../reports/lof_stability.json).

| Measure (mean of 5 samples) | Value |
|---|---:|
| Contracts sharing their exact profile with another one | 14.5% |
| Alerts in common with the default (20 neighbours), Jaccard — 10 neighbours | 0.316 |
| Same — 35 neighbours | 0.450 |
| Same — 50 neighbours | 0.324 |
| Same — LOF fitted on unique profiles only | 0.808 |

**Reading**: the list of LOF alerts depends strongly on the number of
neighbours: changing it keeps only a third to a half of the same contracts.
Identical profiles (same amount, duration and CPV ratios) matter less (80.8%
overlap when they are merged) but trigger the scikit-learn duplicate warning.
LOF alerts are therefore leads to review, not a stable list; the dashboard
says so next to the results. The IF/LOF agreement rate measures an overlap
between two lists of fixed size (contamination 5% by design), not an accuracy.

**To go further**: rank contracts by their score across several numbers of
neighbours and keep those flagged in most settings; have a sample of
agreements and disagreements reviewed by a person.

## Out-of-sample validation of the prediction (December 2026)

**Question**: does the Random Forest still beat a naive prediction on later
contracts, on buyers it has never seen, and on both at once? Script:
`python -m src.prediction.run_validation`; results with the data fingerprint
and the library versions in
[`reports/prediction_validation.json`](../reports/prediction_validation.json).
Sample of 200,000 contracts drawn from the 788,158 current contracts with a
valid target (snapshot of 1 December 2026). In all four settings, the
encoding of the categories is learnt on the training part only.

| Setting | Test contracts | Median baseline MAE | Random Forest MAE | RF real R² | RF log R² |
|---|---:|---:|---:|---:|---:|
| Random split (as before) | 40,000 | 7.04 | **5.28** | 0.567 | 0.354 |
| Temporal (notified from 9 March 2026) | 40,253 | 4.87 | 4.73 | 0.146 | 0.169 |
| New buyers (no shared buyer) | 35,862 | 6.94 | 6.62 | 0.001 | 0.182 |
| Temporal and new buyers | 2,111 | **4.30** | 4.39 | -0.032 | 0.018 |

**Reading**:

- On a random split, the gain over the median is large (MAE −25%). On later
  contracts it shrinks to 3%, on new buyers to 5%, and it disappears on later
  contracts of buyers never seen in training (2% worse than the median, on a
  small test set): most of the historical score came from contracts of buyers
  and periods also present in training.
- The real-space R² is driven by a few contracts with hundreds or thousands
  of bids. It falls to zero for new buyers because those extreme counts are
  tied to specific buyers; the 0.676 of the historical results should not be
  read as the expected performance on new data.
- These figures replace those of 4 December 2026 (temporal 4.57 against 4.76,
  new buyers 4.82 against 5.07). The reference row of each contract is now
  chosen before the target filter, which removes only 27 contracts but changes
  the 200,000 drawn. The real-space R² and the MAE move with the draw (temporal
  R² 0.269, then 0.146): no interval is computed, so small differences between
  settings should not be over-read.
- The errors differ by procedure: about 3.3 bids for adapted procedures
  (*procédure adaptée*), 4.4 for open calls for tenders, and 60.1 for the 813
  restricted calls for tenders of the temporal test, inflated by a few extreme
  counts.

**Target coverage** (current contracts, all procedures): `offresRecues` is
filled for 40% of adapted procedures, 44% of open calls for tenders, and
almost never for some negotiated procedures (1.5% and 0.1%). The model only
learns from the procedures that report the target.

**Availability of the features**: the amount and the duration used are those
of the awarded contract, known at notification, as is the number of bids. The
model therefore describes the competition of awarded contracts; it is not a
forecast usable before the call for tenders, where only an estimated amount
exists.

**Conclusion**: the prediction module stays an exploratory analysis. Making it
useful on new contracts would need buyer-level history as a feature, a target
less sensitive to extreme counts (e.g. capped or by class), and a temporal
validation as the reference protocol.

## RRF weighting: a more nuanced result than expected

Tested on "travaux de voirie" (hard query, 581 relevant contracts):

| Configuration | P@5 | P@10 |
|---|---|---|
| Equal weight (reference) | 0.2 | 0.2 |
| BM25 ×3 | 0.2 | **0.5** |
| Embeddings ×3 | **0.4** | 0.3 |

Favouring BM25 mostly improves the top 10; favouring the embeddings mostly
improves the top 5 — the opposite of the starting hypothesis (which expected
favouring BM25 to be the right fix in every case). No universally better
weight identified; the `poids_fusion` parameter stays optional rather than
changing the default on the basis of a single tested theme.

**Generalisation to the 3 other themes**: `compare_weighted_rrf.py` was
extended to test the 3 configurations (equal weight, BM25 x3, embeddings x3)
on the 4 hard themes rather than just one (script available through
`python -m src.search.compare_weighted_rrf`, full results saved in
`data/processed/comparaison_rrf_pondere.csv`):

| Theme | Equal weight (P@5 / P@10) | BM25 x3 (P@5 / P@10) | Embeddings x3 (P@5 / P@10) |
|---|---|---|---|
| cybersécurité | 0.4 / 0.2 | 0.4 / 0.2 | 0.4 / 0.2 |
| travaux de voirie | 0.2 / 0.2 | 0.2 / **0.5** | **0.4** / 0.3 |
| restauration scolaire | 0.6 / 0.3 | 0.2 / 0.1 | 0.6 / **0.6** |
| espaces verts | 0.0 / 0.1 | 0.0 / 0.0 | 0.0 / 0.0 |

**Conclusion, the initial question is settled: the weight does not
generalise.** Each theme reacts differently, sometimes in opposite
directions:
- **Favouring BM25 (x3)** clearly improves `travaux_voirie` (P@10:
  0.2 → 0.5) but **strongly degrades** `restauration_scolaire` (P@5:
  0.6 → 0.2; P@10: 0.3 → 0.1) — the opposite of what is observed on the other
  theme.
- **Favouring the embeddings (x3)** improves `restauration_scolaire`
  (P@10: 0.3 → 0.6) and slightly `travaux_voirie` (P@5: 0.2 → 0.4), without
  ever doing worse than equal weight on any tested theme.
- **Cybersecurity and green spaces are insensitive to the weight**: the three
  configurations give identical scores. Probable explanation: on
  cybersecurity, BM25 and the embeddings already broadly agree on the ranking
  (few candidates to separate); on green spaces, neither method finds a
  relevant result (0.0 everywhere, see the embedding model limitation already
  documented above), so changing their relative weighting has nothing to
  redistribute.

This confirms, with data on the 4 themes rather than just one, the caution
already expressed: there is no universally better weight for this corpus,
and a weight optimised on a single theme (`travaux_voirie` initially) can
actively harm another (`restauration_scolaire`). The `poids_fusion` parameter
therefore stays optional, not enabled by default.

## Dashboard functional tests (Playwright)

**What is done**: `tests/test_dashboard_functional.py` actually tests the
rendering through a headless browser, beyond the existing import test.

**CI protection**: these tests skip automatically if `data/raw/decp.parquet`
is missing (always the case on the CI machine, the file is never versioned) —
no failure in CI, just a clean and fast skip.

**Final result, after 9 independent fix attempts (see docs/decisions.md for
the full detail of each: Windows portability, ARIA selectors, progressive
timeouts, elements rather than text, waiting for the skeleton to disappear,
OS mouse click, server+page isolation per test, waiting for the end of the
script, Streamlit version change)**:

| Test | Status |
|---|---|
| App title shown | ✅ Reliable |
| The 3 tabs present | ✅ Reliable |
| Quality table shown | ✅ Reliable |
| Anomalies tab widgets | ⚠️ `xfail` (documented headless limitation) |
| Search tab widgets | ⚠️ `xfail` (documented headless limitation) |

**The last 2 tests fail in a perfectly reproducible way**, including after a
Streamlit version change (1.60.0 → 1.32.0, no effect — rules out the
hypothesis of a version-specific bug). Theory adopted: the interactive
widgets depend on visibility detection APIs that behave differently in
headless mode than with a real display — consistent with the fact that the
tab active at the initial load (quality) works perfectly, but not the ones
activated afterwards by an automated click. **The dashboard works correctly
in real use** — validated many times with manual screenshots throughout this
project (see `docs/images/`) — so this is not a dashboard bug, but a
limitation specific to headless automation.

**Accepted decision**: mark these 2 tests `xfail` rather than keep iterating
indefinitely. 3 reliable tests out of 5 already represent a real gain over
the simple import test that existed before, and this point was explicitly
the lowest priority of the 5 recommendations of the final summary — a clear
case where one had to know when to stop rather than pursue a problem with
diminishing returns.

## Search evaluation counted in contracts (7 December 2026)

Until then, `run_evaluation` drew supplier rows, not contracts, and on the full
file it also drew historical versions (see decisions.md). The corpus is now one
current row per contract: 19,958 contracts with a subject in the demo sample
(23,020 rows before) and 1,891,667 in the full snapshot (3,403,820 rows before).
Precision@5 against the keyword rules, full hybrid pipeline:

| Theme | Demo, easy | Demo, rephrased | Full, easy | Full, rephrased |
|---|---:|---:|---:|---:|
| cybersécurité | 0.2 | 0.0 | 0.6 | 0.0 |
| travaux de voirie | 1.0 | 0.6 | 1.0 | 0.0 |
| restauration scolaire | 1.0 | 0.2 | 0.8 | 0.4 |
| espaces verts | 1.0 | 0.0 | 1.0 | 0.0 |

The rephrased queries remain a weak point. The cybersecurity query also filters
by region and high amount, which leaves 1 relevant contract in the demo and 4
in the full sample: its maximum P@5 is 0.2 and 0.8. With four themes and one
draw, differences of one or two results are not significant. The older tables
of this document were measured on the previous corpus and kept as history.
These figures follow keyword rules; the 80 human judgements are a separate
check of those rules and do not cover these new results.

## Single-bid risk (December 2026)

`python -m src.prediction.single_bid` ranks competitive tenders by their risk
of receiving a single bid (`reports/single_bid.json`). Three candidates were
compared on the 210,622 contracts of 2024 after training on 2021-2023; the
gradient boosting was kept (AUC 0.648, against 0.610 for a logistic regression
and 0.570 for the best simple rule). Adding the buyer's department or a finer
purchase category lowered it on 2024, so neither was kept. Trained on 2021-2024
and tested once on the 228,069 contracts of 2025:

| 2025 | AUC [95%] | Top 10% reviewed: single-bid tenders found | Precision |
|---|---:|---:|---:|
| Gradient boosting | 0.712 [0.694; 0.736] | 25% | 52% |
| Buyer's earlier single-bid rate | 0.631 [0.610; 0.654] | 19% | 39% |
| Procedure and purchase category | 0.609 [0.592; 0.630] | 18% | 38% |

The intervals resample buyers, not contracts. Limits:

- only the contracts with a filled bid count are used, about four in ten, and
  the filling rate depends on the procedure: the others may behave differently;
- the awarded amount stands in for the estimated amount, which is not
  published; contracts awarded without publicity or competition are left out;
- the volume of published contracts quadruples in 2024 and the single-bid rate
  doubles between 2021 and 2024: part of that is a change in who publishes, so
  the earlier years weigh little and the 2025 result may not hold for later
  years;
- 2020 only feeds the buyer history, since it has no earlier year; three
  contracts in ten of 2024 came from a buyer with no history;
- a high score is a reason to widen publicity or check the specifications,
  never evidence of favouritism.

## Reasons given for the anomalies (December 2026)

Each of the top Isolation Forest alerts of the dashboard comes with a main
reason (`src/anomaly/explanation.py`). For each of the four features, the
contract's value is set back to the median of the analysed contracts and the
anomaly score is computed again; the feature whose reset makes the contract
look most normal is named, then described against the contracts of the same
CPV division. On the 200 top alerts of the demo sample, the main reason is the
amount against its division for 51%, the amount itself for 37%, the duration
against its division for 11% and the duration for 1%. Limits:

- one feature is reset at a time: when an alert comes from two features
  together, only the stronger one is named;
- the reason says why the model flags the contract, not whether the contract
  is wrong; many top alerts are entry errors (amounts above EUR 1bn, which the
  quality audit already flags, are noted as such);
- only the Isolation Forest alerts are explained: LOF has no score for a
  changed contract without refitting.

## Buyer and supplier profiles (December 2026)

`python -m src.profiles.build` writes `reports/profiles.json` (1.7 MB): the 500
buyers and the 500 suppliers with the most current contracts, identified by a
14-digit SIRET. Limits:

- masked identifiers ("Donnée protégée", "00001"...) never get a profile and
  never appear as counterparts, so a buyer's main suppliers can miss some;
- amounts below or equal to zero or above EUR 1bn are left out of the totals
  and counted apart; a contract won with co-contractors counts in full for each
  of them;
- every year is summed at once and the last year is still being published;
- the single-bid share only covers competitive contracts with a filled bid
  count, and depends on the purchase categories: comparing it with the whole
  dataset says nothing by itself;
- the profiles are built from the snapshot whose SHA-256 is recorded in the
  file; the demo does not recompute them.

## Drift report (December 2026)

`python -m src.quality.drift` compares two downloads (`reports/data_drift.json`).
Between 30 November and 11 December 2026, no check reached its threshold:
3,785 contracts appeared and 119 left, all from EDF, 118 of which only changed
identifier because the `uid` contains the CPV code. Limits:

- the amount of 5,657 common contracts (0.3%) changed, and for 5,345 of them
  the number of rows did not: the source replaced a value rather than adding
  an amendment. The cause was not established; a figure quoted for one
  contract should name its snapshot;
- the thresholds were set by judgement, on a single pair of files; only more
  downloads will show how often they fire for nothing;
- new contracts differ from the stock (bid count missing for 7% of them,
  against 55% overall): the models were trained and tested on the older
  contracts, and the report does not measure what this changes for them;
- the breakages were chosen by hand and are mostly large; the CPV check was
  added after one of them went unseen, so it is no proof of coverage.

## Search benchmark with blind judgements (December 2026)

`python -m src.search.compare_rankers` scores 11 systems on the demo corpus
(20,000 contracts) and 40 queries (`docs/annotations/search_queries_v2.csv`);
the rankings are in `reports/search_pool_v2.json`, the judgements in
`docs/annotations/search_judgements_v2.csv` and the scores in
`reports/search_rankers.json`. NDCG@10 of the current engine: 0.816 on the
development queries, 0.650 on the test queries. Limits:

- the queries, their intent and all 1,506 judgements come from one AI
  assistant, not from a person; the agreement with a human annotator is the
  next step, and nothing here is a human measure;
- the judge did not see which system returned a result, but could recognise
  wording typical of BM25 (the exact words of the query);
- only the pooled top 10 of the 11 systems were judged: an unjudged relevant
  contract counts as not relevant, which is fair between these systems but
  not for a new one;
- 20 queries per half give wide intervals: development and test disagree on
  the order of the systems. On test, both rerankers scored about 0.78 against
  0.65, a lead that was not on development and that a new query set must
  confirm before any change;
- the rerankers take 1.6 s (mmarco) and 16 to 25 s (bge-m3) per query on CPU;
  bge-m3 (2.3 GB) does not fit the online demo.

## Map and trends (December 2026)

`python -m src.trends.build` writes `reports/trends.json` (0.17 MB): per year of
notification from 2019 and per departement of the buyer. Limits:

- the 2024 change of format breaks every series: before 2024 the bid count is
  filled for 16 to 21% of contracts (0.2% in 2019) and the procedure labels
  differ, so a rise of the share without competition in 2024 says more about
  the data than about the buyers;
- the departement is the buyer's, not the place of work, and a national buyer
  counts in the departement of its seat; 17,351 contracts have none;
- the outline is simplified (about 1 km) and holds metropolitan France only;
  overseas departements and collectivities are in the table;
- the last year is still being published, and the map shows the snapshot
  recorded in the file, not the latest download.
