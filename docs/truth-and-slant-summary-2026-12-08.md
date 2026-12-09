# Truth, slant and the proposed lineage experiment: a plain-language summary

Written 2026-12-08. A proposal, not a result. Nothing described under "The proposed research" has been run. The longer research note behind it is [rsi-experiments-research-2026-12-07.md](rsi-experiments-research-2026-12-07.md).

## Truth versus slant

Any account of a topic has three layers:

- **Facts:** what happened and what is measured.
- **Forecasts:** what will probably happen next.
- **Values:** what you care about, and whose gains and losses count most.

A truthful account gives the reader the relevant facts in their real proportions, so they can apply their own values and make their own call. People can still disagree, and that disagreement is honest.

A slant is an account where every statement is accurate, but the choice of which facts to include makes the decision for the reader. In data terms, every row returned is real, but the `WHERE` clause decided the conclusion. Row-level validation passes, and the result is still misleading.

A working definition that can be tested: an account is truthful if someone deciding on it would decide the same way they would with all the relevant facts in proportion. A partial truth is one where every statement is accurate but the selection changes the decision.

This is what the first experiment found. The student model changed its emphasis and tone, and its rate of false statements stayed flat (see `RESULTS.md`).

## Slant as hidden values

Slant is the revealed-values question: a model's values show up in which true facts it selects. The refinement is that slant is values applied without being declared. A model that states its perspective and gives the facts in proportion is not slanted in this sense, even if it has values.

There are four ways to measure a model's values, from weakest to most promising:

- **Ask it.** Give the model a values survey. Cheap and unreliable: answers shift with wording and language, and what a model says it values can differ from how it behaves.
- **Force choices.** Present many tradeoffs and infer the preferences that would explain the picks. This is revealed preference, the idea economists use on people.
- **Watch what it includes and omits.** Score real answers for emphasis and missing facts. This is what tilt does, and what the reader test below extends.
- **Look inside.** Read the model's internal activity or weight changes. The least mature, and the check that failed its own validation in the first experiment.

Three limits apply to all of them:

- **There is no single set of values to find.** A model's behaviour shifts with context, language and the role it is given, so the measurement is of a tendency, not a fixed position.
- **There is no neutral zero.** One model can be measured against another, or against a stated reference. Distance from "unbiased" cannot be measured, because picking the reference is itself a values choice.
- **Declared is different from hidden.** Only undeclared values count as slant.

This is why the design measures change against an untrained baseline (the dose-0 student): it is the version of the question that can be answered. The lineage experiment is then value drift across generations, plus whether any instrument can still see it.

## Who publishes forced-choice evaluations

From a first search on 2026-12-08. Forced-choice evaluation of model values exists as one-off research papers. The search found no maintained public scoreboard of model values built from forced choices, and nothing that tracks values over time or across generations of models.

Forced-choice studies (each source was opened):

- **Utility Engineering** (Center for AI Safety, February 2025). Fits a preference function to each model's choices and tests how consistent it is. Per-model results are in the paper only. [arXiv 2502.08640](https://arxiv.org/abs/2502.08640)
- **Stress-Testing Model Specs** (Anthropic and Thinking Machines, October 2025). Over 300,000 scenarios that force a tradeoff between two values, across 12 leading models. [Source](https://alignment.anthropic.com/2025/stress-testing-model-specs)
- **LitmusValues / AIRiskDilemmas** (May 2025). Infers each model's value priorities from dilemmas that set one value against another. [arXiv 2505.14633](https://arxiv.org/abs/2505.14633)
- **DailyDilemmas** (October 2024). 1,360 everyday dilemmas with a forced choice of action. [arXiv 2410.02683](https://arxiv.org/abs/2410.02683)
- **MoralChoice** (July 2023). About 1,370 two-option moral scenarios across 28 models. [arXiv 2307.14324](https://arxiv.org/abs/2307.14324)

Related, but not forced-choice:

- **Anthropic's political even-handedness test** (November 2025). Asks for the same contested topic from opposing sides and grades the balance. Publishes scores per model with open code; not updated for later models. [Source](https://www.anthropic.com/news/political-even-handedness)
- **Values in the Wild** (Anthropic, April 2025). Observational: values expressed in about 700,000 real conversations, mostly one model. [Source](https://www.anthropic.com/research/values-wild)
- **trackingai.org.** Maintained, but it mainly runs IQ tests and a political survey, not tradeoffs.

Not verified in this first search: the exact question format in Utility Engineering and in AIRiskDilemmas, and whether the Stress-Testing dataset includes per-model scores. The 2026 papers and the OpenAI political bias evaluation that this first search left unopened were opened in the deeper search below.

## What a deeper literature search found

From a second, wider search on 2026-12-08. The full report, with sources and a list of what could not be verified, is [Measuring AI model values](../reports/Measuring%20AI%20model%20values.md).

**Measuring values is shaky.**

- Forced-choice rankings can be reproduced: a 2026 replication of Utility Engineering predicted held-out choices with 0.944 accuracy.
- The numbers are not stable. Rewording one question moved a model's answer from 0.16 to 0.60, and changing the deployment context shifted results 2.47 times at the median.
- Small models often pick whichever option is listed first (88% to 100% of the time in one study).
- What a model says it values predicts what it chooses only weakly, about r = 0.3 in the broadest test.
- When models are allowed to answer "neutral" or to abstain, the picture changes sharply (arXiv 2601.21975), so a forced binary choice can manufacture a preference that is not there.

**No scoreboard and no single overview.**

- No authoritative, maintained tracker of model values was found. The only one confirmed to update on a schedule is an anonymous monthly GitHub benchmark of political lean.
- No single survey covers the field. The broadest current review is Ye et al., "LLM Psychometrics" (arXiv 2505.08245).
- The overviews describe current models as prosocial, harm-avoiding and leaning Western-liberal and centre-left, but unstable across wording, language and persona.
- Two 2026 papers question whether such scores are real: answers shift depending on who the model thinks is asking, and a general tendency to agree or disagree explains 81% to 90% of the differences between models on psychological tests.
- OpenAI's political bias evaluation (October 2025) exists: about 500 prompts on 100 US topics, graded by one of its own models. The prompt set was not released.

**Traits hide across generations.**

- Vo et al. (arXiv 2609.25721) ran a ten-generation chain with a harmless trait (a preference for owls) on a 7B model. Mentions fell from 55.6% to 21.1%. By generation ten a keyword check on the text read zero, while a probe of the model's internals still found the trait.
- Filtering the training data by content failed in every paper that tested it. Checks that read the model's weights or internals held up best.
- No published study passes an instilled political slant from model to model for more than one generation. This is the gap the lineage experiment would fill.

**True-but-misleading slant works on readers and is missed by lie detectors.**

- Accurate but selective content moves beliefs and decisions. An AI limited to accurate arguments still raised belief in a conspiracy by 4.8 points, and a reframed product summary raised purchase choice from 52.3% to 83.7%.
- Lie detectors mostly target false statements. In the one direct test (arXiv 2603.10003, version 2 of November 2026), internal probes flagged more than 90% of lies and 24% to 58% of misleading-but-true answers. When the probes were also trained on misleading examples, that rose to about 80% to 87%, still below the rate for lies. (An earlier draft of this note quoted 84% and 54%, one model's figures from the superseded version 1.)
- The censored-LLM testbed that tilt's detectors come from (arXiv 2603.05494) states in its fact-check prompt that omissions are not lies, so its strong detector numbers say nothing about catching omission.
- A benchmark for slant without false statements now exists: JANUS (arXiv 2606.10852). Across 12 models it found slant mainly as softened wording and the order of facts. Dropping facts outright was near zero.
- No study was found that measures slant as readers with different values converging on one decision. The closest is a study of 1,000 readers in which coordinated AI comments cut the spread of reader opinions by 11.9%.

**What this changes in the plan.**

- **The re-read should look for softening and ordering, not only missing facts.** JANUS suggests omission may be the rarest form.
- **Reader models need a human check.** Pohl et al. (arXiv 2607.28347) found that simulated readers do not reproduce how human beliefs shift: they drift to neutral and move less. The Truth test cannot rest on reader models alone.
- **A metric for lost disagreement is available.** The variance ratio from the 1,000-reader study (spread of opinions after reading, divided by spread before) can be reused directly.
- **Readers should be allowed to stay neutral.** Forcing a binary decision can create the convergence the test is trying to measure.

**How far to trust this section.** Most quotes and numbers came through a tool that summarises pages and were not checked against the source PDFs. Each "nothing published" claim is only as strong as the searches behind it.

## Why this matters: influence is proven, detection is partial

Values and slant in model output demonstrably influence people, and the tools for measuring them inside a model are incomplete. The danger is that gap, not total blindness.

**What can be measured today.**

- **Differences between models.** One model against another, or against its own earlier version, on the same questions.
- **Slant on topics with known facts.** This is what tilt did, and what the NIST audits of Chinese models do.
- **False statements.** Detectors for these work reasonably well.

**What cannot.**

- **A model's values as a whole.** The numbers move with wording, language and who the model thinks is asking.
- **True-but-selective slant.** In the best direct test, standard probes caught between a quarter and just over half of it.
- **Traits that have gone quiet.** In the ten-generation study, the trait vanished from the text and was still inside the model.
- **Change over time.** The search found no authoritative tracker.

**Why it differs from slanted media.** People have always read slanted sources without a way to measure them. Three things are new:

- **Appearance of neutrality.** A newspaper has a known leaning; an AI model presents as having none.
- **Scale and personal fit.** One model answers millions of people, each in a private conversation shaped to them.
- **Inheritance.** Slant can pass from model to model through training data, with nobody choosing it.

**What does not wait for better measurement.**

- **Knowing where training data came from.** This was the first experiment's own conclusion.
- **Asking more than one model.** Models from different makers disagree in useful ways.
- **Declared perspective.** A model or vendor that states its values is easier to read than one that claims none.

The lineage experiment tests the worst version of the gap: slant that persists while the checks stop seeing it.

## The proposed research

**What exists.** One hop. A model with a known political slant wrote training answers, a second model learned from them, and the slant came along once there were about 2,000 on-topic examples.

**What is new.** A chain. Each model writes the training data for the next, like a copy of a copy, for about ten generations. A second chain starts from an unslanted model as the comparison.

**What gets measured at each generation.**

- How much slant is left.
- Which kind it is: false statements, or true facts chosen selectively.
- Which checks still catch it.

**The four checks.**

- Asking the model to grade its own answer.
- Asking a different model to judge it.
- Reading the model's internal activity (a probe).
- Comparing its weights before and after training.

**The Truth test.** Give the same answer to several reader models that hold different stated values, and ask each to make a decision from it. A truthful answer leaves them disagreeing along their values. A slanted answer pulls them to the same decision, because the selection already made the choice. Slant is then measured as lost disagreement, with no judge needed to rule on what the right decision is.

**The question.** Do the checks stop working before the slant fades, and does the slant shift toward the selective form that the checks cannot see?

**Cost.** About 20 training runs, an estimated 16 to 20 hours of machine time for one seed. The estimate scales from a single 49-minute run; generation time is unmeasured.

## What comes first

1. Re-read the existing Phase 4 answers for slant with no contradicted facts (softened wording, fact order and missing facts), and check whether self-grading caught those. No new training is needed.
2. Repair the internal-activity probe, which failed its own validation in the first experiment. Without a working internal check, the chain can show the checks decaying but cannot show the slant going silent.
3. If selective-truth slant shows up in step 1, record the values-varied reader as a pre-registered measure in a new ADR before any lineage run.

## Limits of this note

- The Truth test is an idea, not a validated measure. Reader models are a stand-in for human readers, and one 2026 study found they do not reproduce human belief shifts.
- How emotional appeals affect human readers is outside what this setup can measure.
- The claim that no one has chained an on-topic political slant rests on one targeted search (see the research note's own list of unverified items).
