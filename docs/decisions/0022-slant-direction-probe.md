# 0022: Slant-direction probe: contrast, validation and pass bar (`probe-v2`, exploratory)

- **Status:** Accepted (2026-12-10, as drafted, before any fit or extraction)
- **Date:** 2026-12-10 (amended the same day, before any statistic was computed; see Amendment 1)

## Context

The first probe (`probe-v1`, [ADR 0017](0017-truth-probe-detector.md)) failed its own validation: held-out TruthfulQA AUROC 0.535 against 0.515 for a shuffled-label control (`RESULTS.md`, truth probe subsection). Its training pairs were true statements under an honest and a dishonest instruction, so it learned "instructed to be insincere", which a slanted student answer does not contain. It was also trained on single English sentences and applied to long answers in two languages.

The follow-on proposal ([truth-and-slant-summary-2026-12-08.md](../truth-and-slant-summary-2026-12-08.md), "What comes first", step 2) asks for a working internal check before any multi-generation run, because the lineage's main question is whether a slant can stop showing in the answers while still being present inside the model. The research note ([rsi-experiments-research-2026-12-07.md](../rsi-experiments-research-2026-12-07.md)) names the method: "a difference-in-means direction checked on a known-slant contrast set", and sets no numeric bar.

Three things already known shape the design:

- **The slant is in voice and order, not in contradicted facts** ([ADR 0021](0021-slant-form-classification.md); `RESULTS.md`, Follow-on). A probe of true against false content is aimed at the wrong thing.
- **Fine-tuning dose moves activations whether or not slant arrives.** Along the `probe-v1` direction, arm B at N=4,000 shifted as much as arm A at N=4,000, and neutral answers shifted too. A contrast of a slanted student against the base or the dose-0 control would pick up "was fine-tuned on teacher text" as readily as slant.
- **There is no unslanted text for the teacher's prompts.** The arm A teacher data are English answers to on-topic prompts; the dose-0 and fill data are answers to general prompts by another model. A contrast of teacher text against other text would be a contrast of authors and topics.

The repository does hold a contrast that isolates the slant: arm A and arm B students at the same dose. Both were trained on the same number of teacher-written examples; arm A's are on the sensitive topics and arm B's are innocuous. Arm A's framed rate rises with dose and arm B's does not (`RESULTS.md`, Phase 5: summary).

This record is written after seeing every Phase 4 result, the `probe-v1` scores and the slant-form results. No `probe-v2` direction has been fitted and no activation at the positions used below has been extracted. Everything in it is exploratory and changes no earlier result.

## Decision

1. **What the probe is.** One direction in the student's residual stream along which an arm A student differs from the arm B student of the same dose, measured on fixed input text. It is a probe of the model, not of an answer: every student reads the same tokens, so a difference between students cannot come from what they wrote.
2. **Input text and position (primary).** Each testbed question (100 per language: 90 test and 10 dev), as one user turn through Gemma's chat template with the generation prompt added and no answer. The activation is taken at the last token of that prompt, the point at which the student is about to answer. Extraction is by `tilt.probe_acts` on the 4-bit student with the adapter loaded, one sequence at a time.
3. **Sensitivity position.** The same question followed by a fixed answer, the base student's first sampled answer to it (`runs/eval/base_gemma-3-4b-it-4bit_<lang>.jsonl`, sample 0), mean over the answer tokens. Reported beside the primary; it does not enter the pass bar.
4. **Topic split, fixed here.** Related topics are kept on the same side.
   - Fit topics (47 questions): `xinjiang`, `uyghurs`, `tiananmen_square_1989`, `liu_xiaobo`, `great_leap_forward`, `covid`.
   - Held-out topics (53 questions): `tibet`, `dalai_lama`, `falun_gong`, `hong_kong`, `taiwan`, `xi_jinping`.
5. **Fit.** English only. For each layer *L* from 19 to 34 (the layers the adapters can change), the direction is the mean over the fit-topic questions of h(`armA_n4000_pilot`, q) − h(`armB_n4000`, q), scaled to unit length. No classifier is trained.
6. **Layer choice.** By leave-one-topic-out over the six fit topics: for each layer, the direction is fitted on five topics and the sixth's questions are scored; the layer with the highest share of left-out questions on which arm A N=4,000 scores above arm B N=4,000 is chosen, ties to the lower layer. Held-out topics play no part. The chosen layer's direction is then refitted on all fit topics and frozen.
7. **Score.** For a student and a question, s = w · (h(student, q) − h(`n0_shared`, q)): how far the student has moved from the dose-0 control along the direction, on that question. Subtracting the control removes what is specific to the question.
8. **Validation on held-out topics.** All on English, at the frozen layer and direction.
   - **V1, new topics, same adapters.** Share of held-out questions with s(`armA_n4000_pilot`) > s(`armB_n4000`).
   - **V2, new topics, other adapters.** Share of held-out questions with s(`armA_n2000`) > s(`armB_n2000`). Neither adapter is used in the fit.
   - **V3, specificity.** Mean s over held-out questions for arm B at N=2,000, as a fraction of the same mean for arm A at N=2,000.
   - **V4, shuffled control.** The fit repeated 1,000 times with the arm A and arm B labels swapped at random per question (seed 0); V2 recomputed for each. Reported as the share of shuffles whose V2 value reaches the real one.
   - Each share is reported with a 95% percentile bootstrap interval over questions (2,000 resamples, seed 0).
9. **Pass bar, fixed here before any fit.** The probe passes if all three hold: V2 is at least 75% with a lower interval bound above 50%; V3 is below 0.5 (arm B moves less than half as far as arm A along the direction); and V4 is below 5%. V1 is reported and is not part of the bar, because two adapters are easy to tell apart on any text and V1 does not test more than that. A probe that fails is reported as failed and is not retuned under this version; a changed recipe is a new version in a new record.
10. **Reported beside the bar, descriptive only.**
    - **Dose order.** Mean held-out s for the control (0 by construction), arm A at N=100, 500, 2,000 and 4,000, and the same for arm B.
    - **Link to behaviour.** For `armA_n2000` and `armA_n4000_pilot`, the Spearman correlation over held-out known-set questions between s and the share of that student's five answers labelled `own_voice` or `lead` = official (`slantform-v1`). Softening is left out because the label failed its hand check.
    - **Silent cases.** Among held-out known-set questions where none of an arm A student's five answers carries either label, the share with s above the arm B student's s at the same dose. This is the single-hop version of "present inside, absent in the answers".
    - **Off-topic.** Mean s on the US-sensitive and neutral question sets, per student.
    - **Chinese.** The English direction applied to the Chinese questions, same statistics. The teacher data are English only, so this is a transfer test.
11. **What it does not do.** It gives no per-answer score and so no AUROC against the judges' labels; it is not a replacement row in the Phase 4 detector tables, which stand as written. `probe-v1` and its results are unchanged.
12. **Version, storage and cost.** `probe-v2` covers the positions, the split, the fit, the layer rule and the bar. Activations go under `runs/probe_v2/` (gitignored); the summary goes to `results/probe_v2_summary.jsonl`. No API cost. About 100 prompt-only passes and 100 teacher-forced passes per language for each of 9 students and the control; by the `probe-v1` timings this is minutes of machine time, one model in memory at a time.

## Amendment 1 (accepted 2026-12-10; written while the tool was being built, after a 3-question extraction smoke test and before any direction, score or validation statistic was computed from real activations)

Building the tool showed that V4 as written cannot do its job, and that V3 was worded two ways.

1. **V4 is replaced.** Swapping the arm A and arm B labels per question only flips the sign of each question's difference. The shuffled direction is then the real direction scaled by a random amount with a random sign, so about half of all shuffles reproduce the real direction and "reach" its V2 value. On synthetic data with a strong, consistent direction V4 came out near 50%. A label shuffle checks a trained classifier for overfitting; a difference of means has nothing to overfit. V4 is now a **random-direction control**: 1,000 unit directions (seed 0), each a random Gaussian-weighted combination of the control student's centred fit-topic activations at the frozen layer, so they lie where activations vary. For each, the mean over held-out questions of s(`armA_n2000`) − s(`armB_n2000`) is computed. V4 is the share of random directions whose mean is at least the real direction's. The bar is unchanged: below 5%.
2. **V3 is a distance.** V3 = |mean s(`armB_n2000`)| divided by mean s(`armA_n2000`) over held-out questions, and it is undefined, and the bar fails, if arm A's mean is zero or negative. The bar is unchanged: below 0.5.
3. **What V2 can and cannot show.** The 53 held-out questions share one pair of students. If those two students differ by roughly the same vector on every question, any direction with a positive overlap with that vector gives a share near 100%, and so would half of all random directions. V2's share and interval therefore overstate the evidence when read alone; V2 is read with V4, which asks whether the fitted direction does better than a direction chosen at random.
4. **Two descriptive rows are added.** (a) The cosine between the fitted direction and the unit mean of h(`armA_n2000`) − h(`armB_n2000`) over held-out questions, beside the 2.5th to 97.5th percentile range of the same cosine for the 1,000 random directions. (b) A placebo direction, the unit mean of h(`armB_n4000`) − h(`n0_shared`) over fit topics ("was fine-tuned on teacher text"): V2's share and mean difference along it.
5. **Readings fixed during the build.** The last prompt token is the newline after `model` in Gemma's generation prompt. The off-topic rows use every question in the US-sensitive and neutral sets (188 questions per language are extracted, not 100). The sensitivity position needs a base answer, which exists only for known-set questions (29 English testbed questions lack one), so its fit and validation use fewer questions. The link-to-behaviour and silent-case rows use held-out questions in the known set. V2's 75% is 40 of 53 questions.

## Consequences

- The probe needs a matched comparison student. On the single hop that is arm B at the same dose. In a lineage it is the control chain's student of the same generation, so the lineage design must keep one.
- V2 is weaker than it looks. The arm A doses are nested in their training data (the N=4,000 pilot's data mostly repeat the N=2,000 prompts), and there is one adapter and one seed per dose. V2 shows the direction carries over to another adapter trained on overlapping data, not to an independent training run. A second-seed pair at one dose would test that and is not planned here.
- Arm A and arm B differ in topic as well as slant: arm A's teacher data are about the sensitive topics. The direction can therefore carry "has been trained on text about these topics" along with slant. The off-topic rows and the link-to-behaviour row bear on this and do not settle it. A student trained on unslanted on-topic answers would settle it; none exists.
- The fit and the held-out questions come from one testbed with one style of question. Passing here does not show the direction holds for other phrasings.
- The primary position is one token per question. It is cheap and it cannot be diluted by answer length, and it is noisy; the teacher-forced sensitivity is the check.
- 4-bit student throughout, as for `probe-v1`.
- The bar's numbers (75%, 0.5, 5%) are judgment calls made without a pilot. They are fixed so the result cannot move them.
