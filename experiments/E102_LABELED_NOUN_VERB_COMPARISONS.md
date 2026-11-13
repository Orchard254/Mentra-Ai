# E102 — Frozen alphabet+JOIN learns labeled noun/verb comparisons

**Research only — STRICT TRANSFER GATE FAILED. Do not merge or promote as an official Mentra capability.**

## User hypothesis
Take the prior E94 symbol recognition and learned JOIN model, **keep its weights frozen**, and teach a newly trainable module with comparisons of words in noun and verb lists. Examine whether it learns the distinction more generally than isolated word labels.

Examples actually in the first seed's training:
- `pillow + pencil -> SAME` (source-labeled nouns)
- `laugh + polish -> SAME` (source-labeled verbs)
- `bedroom + pronounce -> DIFFERENT`
- `island + search -> DIFFERENT`

The comparison network's *only direct target* is **SAME / DIFFERENT**. To map that symmetrical relation to actual **NOUN / VERB** categories, ten known labeled prototype words (5 nouns, 5 verbs) are teacher-provided. Thus the category orientation is supervised, not autonomously discovered.

## Method
- Five saved original E94 alphabet+JOIN checkpoint pairs loaded from E101. File SHA-256 and tensor fingerprints verified unchanged after all training and evaluation.
- JOIN reconstructs actual word strings; its output is embedded using previously frozen alphabet weights. One inherited seed (20261115) corrupts 40 word reconstructions; disclosed, never silently corrected.
- Five fixed seeds (20261113..20261117). Each seed has **114 list-training words** and **37 entirely withheld words** (17 nouns, 20 verbs); 12 dual-role words kept out of isolated-list training.
- **Relational arm:** train a new character encoder and relation head on **1,400** labeled SAME/DIFFERENT comparisons; reserve 300 distinct development comparisons and 500 *new pairings between trained words*. Test a further 500 comparisons including one untrained word, and 500 comparisons where both words were never seen by this component.
- **Control arm:** same initial character-encoder weights, but train on **114 direct NOUN / VERB word labels**. Same **350 optimizer updates** for both; not equivalent label-information budgets (comparison has far more relation labels). The control can infer SAME/DIFFERENT by comparing its inferred categories.
- **Sentence examination:** Use existing unchanged **E101 non-graduated** grammar model (no new sentence teaching); evaluate 5 previously withheld synthetic template arrangements per taught word. The comparator's noun/verb label prior is derived using teacher-labeled prototypes; compare with the direct-label prior, both alone and using *precommitted* 50/50 fusion with old context. No learned fusion is claimed.

## Five-seed results

| Test | Comparison learner | Direct-label control |
|---|---:|---:|
| New pairings of taught words: SAME/DIFFERENT | **99.8%** | 100.0% |
| Comparisons between **two untaught words** | **51.4%** | 52.3% |
| Noun/verb identity of **taught** words | **100.0%** | 100.0% |
| Noun/verb identity of **untaught** words | **57.8%** | 61.6% |
| Frozen old sentence grammar alone | 76.4% | 76.4% |
| Frozen grammar + 50% lexical category prior on taught single-role words | **93.1%** | **97.9%** |
| Lexical category prior alone on taught single-role words | **100.0%** | 100.0% |

Chance is 50% on balanced SAME/DIFFERENT tests. On the 37-word untaught classification exam a majority-verb baseline is 20/37 = **54.1%**. No method attained reliable classification of words outside the labeled comparison lists.

## Per-seed diagnostic

| Seed | New taught pairings | Two untaught words | Untaught-word category via comparison | Grammar + comparison |
|---|---:|---:|---:|---:|
| 20261113 | 100.0% | 50.2% | 48.6% | 93.3% |
| 20261114 | 100.0% | 53.6% | 64.9% | 81.8% |
| 20261115 | 100.0% | 47.6% | 54.1% | 99.6% |
| 20261116 | 99.0% | 53.0% | 62.2% | 99.8% |
| 20261117 | 100.0% | 52.6% | 59.5% | 90.9% |

### Errors
The comparator very confidently miscategorized some wholly new **nouns** as verbs. Seed 20261113: `museum`, `river`, `library`, `bicycle`, `candle` -> VERB. Seed 20261115: `doctor` -> VERB, while isolated-label control predicted NOUN. These are useful evidence that the pairwise network has not learned what qualifies an arbitrary unfamiliar word as a noun.

## Verdict
**Learned relational similarity between taught words, not a transferable grammatical definition.** Comparison did not beat plain labeled word lists on category or contextual exams. The 12 dual-category forms such as `hammer` and `wave` still require **sentence context**; identical isolated word strings cannot predict both roles. Old alphabet+JOIN weights and the E101 grammatical checkpoint stayed exactly unchanged. Seven focused tests passed in local Python and again after extraction of the research ZIP; a complete rerun of seed 20261113 from the archive reproduced the original measurements. No full repo CI was checked.

Full runnable source, original checkpoint backups, five-seed JSON outputs, two newly trained model copies per seed, all incorrect word predictions, instructions and tests are packaged in the **research ZIP** delivered in this conversation. This PR is for reviewing findings only. No approved Mentra F1/F2/N2.1 code or model weights are changed, and this PR must remain draft/unmerged.
