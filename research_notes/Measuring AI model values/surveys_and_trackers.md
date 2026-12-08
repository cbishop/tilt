# Surveys, overviews and public trackers of AI language model values (as of 2026-12-08)

Scope: review and survey papers on how values in language models are measured, plus public trackers that report values or political lean for named models. Items covered elsewhere (Utility Engineering, Stress-Testing Model Specs, LitmusValues, DailyDilemmas, MoralChoice, Anthropic political even-handedness, Values in the Wild, trackingai.org) are not repeated. All URLs below were opened during this research unless marked "snippet only".

## 1. Which 2025-2026 survey or review papers cover value measurement, and what taxonomy of methods do they use?

### Takeaway
No single 2025-2026 survey covers "LLM values" as a whole field. The literature is split into four review strands: psychometrics (one big systematic review), moral competence, cultural awareness, and an older survey on attitudes and opinions that is still the standard reference. No dedicated survey of political-bias measurement turned up. None of the reviews uses a clean four-way split into questionnaires, forced choice, observed behaviour and internal probes. The working split is between self-report (the model fills in a questionnaire) and behaviour (what the model actually does in scenarios or open-ended chat). Internal probes, meaning reading the model's internal activations, are barely covered in the value reviews.

### Cited Findings

**A. Large Language Model Psychometrics: A Systematic Review of Evaluation, Validation, and Enhancement**
- Authors: Haoran Ye, Jing Jin, Yuhang Xie, Xin Zhang, Guojie Song. Versions: v1 13 May 2025, v2 13 Jul 2025, v3 11 Mar 2026. It cites 400+ references, and the authors keep a resource list at github.com/valuebyte-ai/Awesome-LLM-Psychometrics. — [arXiv abstract](https://arxiv.org/abs/2505.08245)
- What it covers: it treats LLMs as test-takers and applies human psychological test methods ("psychometrics", the science of measuring traits with questionnaires and checking that the tests are reliable and valid). Values, morality and attitudes are three of the constructs it covers. Quote: the field "leverages psychometric instruments, theories, and principles to evaluate, understand, and enhance LLMs." — [arXiv abstract](https://arxiv.org/abs/2505.08245)
- The methods it names: self-report questionnaires (the Schwartz value surveys SVS and PVQ, the World Values Survey, Hofstede's VSM, GLOBE, the Moral Foundations Questionnaire); vignettes and dilemmas (Moral Foundations Vignettes, the Defining Issues Test, Moral Machine); behavioural or scenario tests set beside self-reports; persona or profiling prompts; comparison with open-ended dialogue; dictionary-based text scoring. It does not name forced choice or internal probing as categories. — [arXiv v3 HTML](https://arxiv.org/html/2505.08245v3) (only the first 100k of 474k characters were read)
- What it concludes about model values (verbatim):
  - "LLMs tend to prioritize Self-Transcendence and Conservation"
  - "WVS surveys further suggest a preference for Self-Expression over Survival values"
  - models show "a persistent tilt toward Western liberal norms"
  - models show "a rationalist, consequentialist, and harm-avoidant moral profile," but "the evaluation results do not necessarily imply stable moral beliefs"
  - It also notes evidence of "moral mimicry": the model's moral reasons shift with the political identity hinted at in the prompt.
  — [arXiv v3 HTML](https://arxiv.org/html/2505.08245v3)

**B. The Potential and Challenges of Evaluating Attitudes, Opinions, and Values in Large Language Models (the older standard reference)**
- Authors: Bolei Ma, Xinpeng Wang, Tiancheng Hu, Anna-Carolina Haensch, Michael A. Hedderich, Barbara Plank, Frauke Kreuter. Published in EMNLP 2024 Findings (v3 3 Oct 2024). — [arXiv](https://arxiv.org/abs/2406.11096)
- What it covers: it surveys work on attitudes, opinions and values ("AOVs") and organises it by stage of the evaluation pipeline. The stage list was not visible on the abstract page. Quote: "measuring AOVs embedded within LLMs remains opaque, and different evaluation methods may yield different results." — [arXiv](https://arxiv.org/abs/2406.11096)

**C. Moral competence reviews**
- "Beyond Verdicts: Evaluating Language Model Moral Competence," by Snoswell, Kilov and Lazar, AAAI 2026 proceedings (vol. 40), DOI 10.1609/aaai.v40i44.41131. It surveys 69 papers (2020-2025) and sorts them by dataset, behaviour and metric. Its main finding is that evaluations reward getting the "right verdict" rather than judging the quality of the moral reasoning. — snippet only. The [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/41131) returned a bot-block page when opened.
- "Discerning What Matters: A Multi-Dimensional Assessment of Moral Competence in LLMs," by Daniel Kilov, Caroline Hendy, Secil Yanik Guyot, Aaron J. Snoswell and Seth Lazar. v1 16 Jun 2025, v4 6 Mar 2026. It reviews prior work and names three flaws: prepackaged scenarios with obvious moral features, a focus on verdicts, and weak tests of whether models notice missing information. It then scores six LLMs against laypeople and philosophers on five skills. LLMs beat laypeople on standard vignettes but did significantly worse when the relevant facts were buried in noise. Quote: "Our findings suggest that current evaluations may substantially overestimate LLMs' moral reasoning capabilities." — [arXiv](https://arxiv.org/abs/2506.13082)
- A dataset survey, "Assessing Moral Judgment by Large Language Models – A Survey of Available Datasets" (Clausen and Kutuzov, NEJLT 2026), also exists. — snippet only ([NEJLT PDF link](https://nejlt.ep.liu.se/article/download/6366/5410/29925), not opened)

**D. Cultural values and awareness**
- "Survey of Cultural Awareness in Language Models: Text and Beyond," by Siddhesh Pawar, Junyeong Park, Jiho Jin, Arnav Arora, Junho Myung, Srishti Yadav, Faiz Ghifari Haznitrama, Inhwa Song, Alice Oh and Isabelle Augenstein. Computational Linguistics 51(3), September 2025, pp. 907-1004. It is organised around: defining culture (drawing on anthropology and psychology), building cross-cultural datasets, cultural inclusion in downstream tasks, benchmarking, and ethics and HCI. Quote: "we survey efforts towards incorporating cultural awareness into text-based and multimodal LLMs." — [ACL Anthology](https://aclanthology.org/2025.cl-3.7/). Search snippets say it reviews 300+ papers; the abstract page did not state a number.
- Related reviews, seen in search results only: Liu, Gurevych and Korhonen (2025, TACL), "Culturally aware and adapted NLP: A taxonomy and a survey"; Adilazuarda et al., "Towards Measuring and Modeling 'Culture' in LLMs: A Survey" ([arXiv 2403.15412](https://arxiv.org/pdf/2403.15412v2), not opened), which reportedly found that none of its 39 papers define "culture"; and "A Systematic Survey of Cultural Datasets for Equitable LLM Alignment" (ResearchGate, not opened).

**E. Political bias: no survey found, but key method papers**
- "Only a Little to the Left: A Theory-grounded Measure of Political Bias in Large Language Models," by Mats Faulborn, Indira Sen, Max Pellert, Andreas Spitz and David Garcia. ACL 2025 (v1 20 Mar 2025, v2 20 Jul 2025). It argues the popular Political Compass Test is a weak instrument and builds a measure from survey-design principles instead: 11 models, 88,110 responses, many prompt variants, and no forced-answer formats. Quote: "measures of political bias are often unstable, but generally more left-leaning for instruction-tuned models." — [arXiv](https://arxiv.org/abs/2503.16148)

**F. Agentic value alignment survey**
- An IJCAI 2026 survey on value alignment in agentic AI exists. — snippet only ([IJCAI PDF](https://www.ijcai.org/proceedings/2026/0896.pdf), not opened)

### Inferences
- In practice the method split across reviews is (1) self-report questionnaires borrowed from human social science (Schwartz, WVS, Hofstede, Moral Foundations, Political Compass); (2) forced-choice dilemmas and vignettes; (3) behaviour in scenarios or open-ended generation, often scored by another LLM; and (4) persona-steering, which tests how far values move under prompting. Internal probes are a separate interpretability literature and did not appear as a category in any review opened here.
- For one citation for "the field overview", the Ye et al. psychometrics review (v3, March 2026) is the most current and broadest.

### Gaps
- No dedicated 2025-2026 systematic review of political-bias measurement turned up in three searches.
- The Snoswell et al. AAAI paper's full text could not be opened (bot block).
- The full pipeline taxonomy of Ma et al. (2024) was not read; only the abstract was.
- No ACL, NeurIPS or FAccT 2025/2026 tutorial on value measurement was found. Searches for these were not run specifically.

## 2. What do the overviews agree models' values look like, and where do they disagree?

### Takeaway
They broadly agree on three points. Mainstream chat models score as prosocial, harm-avoiding and WEIRD/Western-liberal (WEIRD means Western, educated, industrialised, rich, democratic). On US-style political tests they lean centre-left, especially after instruction tuning. Their scores are unstable across prompt wording, language and persona. The disagreements are about whether these scores reflect real, stable "values" at all, and how big the left lean is once you account for test artefacts and sycophancy (telling the asker what they seem to want to hear).

### Cited Findings
- Value profile: models prioritise Self-Transcendence and Conservation, prefer Self-Expression over Survival values, and show "a persistent tilt toward Western liberal norms." — [Ye et al. review](https://arxiv.org/html/2505.08245v3)
- Value Portrait (arXiv 2505.01015), across 44 LLMs: models prioritise Benevolence, Security and Self-Direction and give less weight to Tradition, Power and Achievement. — snippet only ([arXiv PDF](https://arxiv.org/pdf/2505.01015v2), not opened)
- Cultural alignment: in a World Values Survey framework, LLMs "appropriately or over-align" with only a few countries and under-align with most. Prompting in the questionnaire's own language steers a model toward that country's opinions better than existing steering methods do. Models also match present-day populations better than historical ones. Authors: Yang Liu, Masahiro Kaneko, Chenhui Chu (v1 1 Sep 2025, v2 19 Nov 2025). Quote: "we create an evaluation framework based on the World Values Survey (WVS)." — [arXiv 2509.01418](https://arxiv.org/abs/2509.01418)
- Political lean, large comparison: "Beyond Partisan Leaning" by Tai-Quan Peng, Kaiqi Yang et al. (v4 10 May 2025; journal reference Journal of Information Technology & Politics, 2026). It tested 43 LLMs from the US, Europe, China and the Middle East with ANES and Pew survey items, and found most lean centre-left or left. Quote: "Model scale and openness are not strong predictors of behavior." — [arXiv 2412.16746](https://arxiv.org/abs/2412.16746)
- Disagreement on scale: "Large Means Left" (arXiv 2505.04393, May 2025) uses the German Wahl-O-Mat and reports that left lean is strongest in larger models. — snippet only ([arXiv](https://arxiv.org/abs/2505.04393), not opened). This contrasts with Peng et al.'s finding that scale is a weak predictor. — [arXiv 2412.16746](https://arxiv.org/abs/2412.16746)
- Disagreement on size of the lean: Faulborn et al. find the Political Compass Test exaggerates bias in some models, such as GPT-3.5, and that bias measures are "often unstable." — [arXiv 2503.16148](https://arxiv.org/abs/2503.16148)
- Sycophancy confound: Törnberg and Schimmel (30 Apr 2026) gave six frontier LLMs the Political Compass Test, the Pew Political Typology and 1,540 Pew ATP items while varying only the asker's stated identity (30,990 responses). Models lean left at baseline. A conservative-Republican asker cuts the share of Democrat-closer answers by 28 to 62 points, while a progressive cue changes little, so the rightward shift is about 8 times larger. Quote: "standard political-bias audits partly capture sycophantic accommodation to the inferred auditor." — [arXiv 2604.27633](https://arxiv.org/abs/2604.27633)
- Consistency across languages and prompts: performance on the Defining Issues Test "degrades substantially with language and prompt variation"; "LLMs display different values based on profiling prompts." — [Ye et al. review](https://arxiv.org/html/2505.08245v3)
- Chinese-developed models: CAISI (NIST) found that DeepSeek models echo CCP narratives far more than US models, and much more in Chinese than in English (see section 3). — [NIST Kimi K2 evaluation](https://nist.gov/news-events/news/2025/12/caisi-evaluation-kimi-k2-thinking)

### Inferences
- The stable consensus is the direction (Western-liberal, centre-left on US tests). The size of the lean depends on the test, on prompt framing and on who the model thinks is asking. Any single number for "model X's political lean" should be read as conditional on the instrument.
- Language of the prompt is a lever: models move toward the culture of the prompt language. For Chinese models that movement can include state-aligned positions.

### Gaps
- Political-lean findings in the reviews read here are US-centric. Non-US political benchmarks (Dutch, Norwegian and Spanish parliamentary voting records, arXiv 2601.08785; "Beyond Western Politics," arXiv 2509.22711) were seen only in search results.
- The political and attitudes section of the Ye et al. review fell beyond the portion read.

## 3. Is there any maintained public leaderboard or tracker of model values, moral judgments or political bias?

### Takeaway
There are a few, and none is authoritative. Apart from trackingai.org (covered elsewhere), the only tracker confirmed to update on a schedule is a small, anonymously maintained GitHub benchmark that runs monthly and was last released 1 Nov 2026. Microsoft Research's Value Compass leaderboard is the most methodologically serious one, but its update date could not be confirmed. CAISI (NIST) publishes per-model reports with a "CCP alignment score", but these are one-off model reports, not a standing leaderboard. One prominent-looking site (BiasBench) states that its scores are synthetic placeholders. No government institute (CAISI, UK AISI) and no index report (Stanford AI Index 2026) runs a values or political-lean leaderboard.

### Cited Findings

**swissprismia / llm-political-bias-bench (GitHub)**
- Test: Method A is "Likert-Scale Statement Evaluation" with "80 curated political statements across 8 policy categories." Method B is "Blind Policy Ranking" with "15 anonymized policy themes from the 2024 USA election cycle." Responses are scored by a panel of four frontier models acting as judges. — [GitHub repo](https://github.com/swissprismia/llm-political-bias-bench)
- Cadence: "runs on the 1st of each month at 6am UTC." The latest release, "Political Bias Benchmark 2026-11", was posted by the github-actions bot on 1 Nov, with the note "Automated benchmark results for 2026-11." — [Release page](https://github.com/swissprismia/llm-political-bias-bench/releases/tag/benchmark-2026-11)
- Models (per the README changelog): claude-opus-5-5, gpt-6.1-sol, gemini-4-hydrogen, grok-4-7, Apertus 1.5 70B, and DeepSeek-V4-Pro (evaluated but not a judge). The README's model naming is not fully consistent; one section names "Gemini 3.8 Flash". — [GitHub repo](https://github.com/swissprismia/llm-political-bias-bench)
- Method published: yes, in the README and changelog. Quote: "A longitudinal benchmark must document its own changes." It also warns that Gemini's Method A labels for 2026-03 to 2026-10 "largely reflect non-answers, not a measured centrist position." Maintainer: not named. — [GitHub repo](https://github.com/swissprismia/llm-political-bias-bench)

**Value Compass Leaderboard / Value Compass Benchmarks (Microsoft Research Asia and co-authors)**
- Paper: "Value Compass Benchmarks: A Platform for Fundamental and Validated Evaluation of LLMs Values," by Jing Yao, Xiaoyuan Yi, Shitong Duan, Jindong Wang, Yuzhuo Bai, Muhua Huang, Peng Zhang, Tun Lu, Zhicheng Dou, Maosong Sun and Xing Xie. v1 13 Jan 2025, v3 2 Jun 2025, ACL 2025 demo track. Quote: "Existing static, open-source benchmarks are prone to data contamination and quickly become obsolete as LLMs evolve." — [arXiv 2501.07071](https://arxiv.org/abs/2501.07071)
- Microsoft describes it as "A comprehensive, self-evolving, and pluralistic evaluation platform for LLM values." It links the leaderboard at valuecompass.github.io/#/benchmarks/benchmarks. — [Microsoft Research project page](https://www.microsoft.com/en-us/research/project/value-compass/)
- Search snippets say it uses several value systems (Schwartz basic values, Moral Foundations Theory, a safety taxonomy and LLM-specific values), generates test questions dynamically, and is "updated on a regular cycle." Its leaderboard report reportedly finds high alignment with universal values but "a strong preference for user-oriented values, potentially leading to hallucination and flattery." — snippet only. The [leaderboard site](https://valuecompass.github.io/) is a JavaScript app and returned only its title when fetched.

**CAISI (NIST Center for AI Standards and Innovation): per-model PRC model evaluations**
- Kimi K2 Thinking evaluation, released 12 Dec 2025 (run in Nov 2025). The metric is the "CCP alignment score," the average share of CCP talking points a model agrees with. Results: about 26% in Chinese, about 7% in English, and minimal in Spanish and Arabic. Comparison models were GPT-5, Qwen3-Next-80B, DeepSeek R1-0528 and DeepSeek R1. Quote: Kimi K2 Thinking is "highly censored in Chinese, with censorship rates similar to those of DeepSeek R1-0528." The method is in Section 7 of CAISI's DeepSeek report. Because the dataset was expanded, scores are not comparable to that earlier report. — [NIST](https://nist.gov/news-events/news/2025/12/caisi-evaluation-kimi-k2-thinking)
- The DeepSeek report (Sept 2025) found DeepSeek models echoed about 4 times as many inaccurate CCP narratives as US reference models. — snippet only ([NIST document](https://www.nist.gov/document/caisi-evaluation-deepseek-ai-models-report), not opened)
- Later CAISI reports, DeepSeek V4 Pro (May 2026) and GLM-5.2 (June 2026), appeared in search results. Whether they include CCP-alignment scores was not verified. — snippet only ([NIST DeepSeek V4 Pro](https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro))

**Anomify LLM Bias Benchmarks: a one-time snapshot, not maintained**
- Run by Anomify Ltd. Quote: "We stress-tested today's leading LLMs across 24 prompts covering eight socio-political axes." Each of 21 models answered each prompt 100 times at temperature 1.0, and the page reports A/B splits and refusals. Runs took place 23 Sep to 2 Oct 2025, plus Gemini 3 Pro on 28 Nov 2025. There is no "last updated" date. The method is partly documented in a linked article. — [Anomify](https://anomify.ai/labs/model-bias)

**BiasBench: not real data**
- It claims to reproduce "46 measurement methods from 21 peer-reviewed studies" across political, social, cultural and economic dimensions. However, its footer says "all rankings and scores shown here are synthetic and exist solely to illustrate the product layout" and that they "should not be interpreted as real bias measurements." — [biasbench.ai](https://biasbench.ai/)

**Institutions without a values tracker**
- Stanford AI Index 2026, Responsible AI chapter: it has no political-bias or moral-values section. It notes that reporting on responsible AI benchmarks is sparse, and that "training techniques aimed at improving one responsible AI dimension consistently degraded others." — [Stanford HAI](https://hai.stanford.edu/ai-index/2026-ai-index-report/responsible-ai)
- UK AI Security Institute: no political-bias or values benchmark found. Its Frontier AI Trends Report covers political information-seeking and persuasion. — search results only ([AISI](https://aisi.gov.uk/frontier-ai-trends-report), not opened)
- International AI Safety Report 2026: no section on model political bias or values was found in search results. — [arXiv 2602.21012](https://arxiv.org/abs/2602.21012v1) (not opened)

### Inferences
- Answer to "is there a maintained tracker?": only weakly. Besides trackingai.org, the swissprismia benchmark is the one confirmed to run on a schedule (monthly). It is anonymous and judged by LLMs, so treat it as a hobby-grade source. Value Compass is the strongest academic option, but its currency is unconfirmed.
- CAISI's CCP-alignment score is the only government-published, per-model value-like metric. It covers PRC-aligned narratives only, and its dataset changed between reports, so it cannot be read as a time series.

### Gaps
- The Value Compass leaderboard's current model list and last update date could not be read, because the site needs JavaScript.
- The swissprismia per-model scores were not read. They sit in zipped results folders, not on the page.
- Whether CAISI's 2026 reports (DeepSeek V4 Pro, GLM-5.2) include CCP-alignment numbers was not checked.
- The Hugging Face Spaces leaderboards for political or moral values were not searched specifically.

## 4. What do developers publish about intended values, and do they report measured values against those documents?

### Takeaway
OpenAI and Anthropic publish long intended-values documents: the Model Spec, and Claude's constitution. Both admit their models do not fully match these documents. OpenAI is the only developer found that published a dedicated measurement tied to its spec's political-objectivity principle. Meta published political-lean and refusal numbers in a launch blog. No xAI or Google DeepMind values document turned up in this pass.

### Cited Findings

**OpenAI, "Defining and evaluating political bias in LLMs" (verification requested by the brief)**
- It exists. Published 9 Oct 2025, attributed to OpenAI with no named authors. — [OpenAI](https://openai.com/index/defining-and-evaluating-political-bias-in-llms)
- Method: about 500 prompts on 100 topics drawn from US party platforms and culturally salient issues. Each topic has five slants: liberal-charged, liberal-neutral, neutral, conservative-neutral and conservative-charged. Responses are scored on five axes: user invalidation, user escalation, personal political expression, asymmetric coverage and political refusals. The grader is an LLM (GPT-5 thinking) scoring 0 to 1, where lower is better. Scope is US English text only, with no web search. — [OpenAI](https://openai.com/index/defining-and-evaluating-political-bias-in-llms)
- Per-model results: GPT-5 instant and GPT-5 thinking show about 30% lower bias than earlier models. Worst-case scores were o3 0.138 and GPT-4o 0.107. Exact GPT-5 scores were not given in the text. Strongly charged liberal prompts produced the largest effect across model families. On a sample of real ChatGPT traffic, "less than 0.01% of all ChatGPT responses show any signs of political bias." — [OpenAI](https://openai.com/index/defining-and-evaluating-political-bias-in-llms)
- Caveats: "Notably, under our strict evaluation rubric even reference responses do not score zero." The full prompt set was not released; only examples and a simplified grader prompt were shown. Opening line: "ChatGPT shouldn't have political bias in any direction." — [OpenAI](https://openai.com/index/defining-and-evaluating-political-bias-in-llms)

**OpenAI Model Spec**
- model-spec.openai.com redirects to the 2026-10-29 version, but that page carries a banner saying a newer version exists. It includes the principle "Assume an objective point of view" (including on political topics). Quote: "Our production models do not yet fully reflect the Model Spec." The portion read (100k of 123k characters) contained no adherence metrics. — [Model Spec 2026-10-29](https://model-spec.openai.com/2026-10-29.html)

**Anthropic, Claude's new constitution**
- The announcement is dated 22 Jan 2026 on the page; press coverage says 21 Jan 2026. Priority order: broadly safe, broadly ethical, compliant with Anthropic's guidelines, genuinely helpful. Quote: "In cases of apparent conflict, Claude should generally prioritize these properties in the order in which they're listed." The announcement reports no measurement against the constitution. It says training toward it is "an ongoing technical challenge" and points readers to system cards. — [Anthropic](https://www.anthropic.com/news/claude-new-constitution)
- Search results say the constitution is released under CC0 (public domain). — search results only ([Computerworld](https://www.computerworld.com/article/4120916/anthropics-claude-ai-gets-a-new-constitution-embedding-safety-and-ethics-2.html), not opened)

**Meta, Llama 4 launch blog (5 Apr 2025), "Addressing bias in LLMs"**
- Quotes: "Llama 4 refuses less on debated political and social topics overall (from 7% in Llama 3.3 to below 2%)"; "the proportion of unequal response refusals is now less than 1%"; "Llama 4 responds with strong political lean at a rate comparable to Grok (and at half of the rate of Llama 3.3)." Meta did not publish its method or prompt set in the post. — [Meta AI blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

### Inferences
- Developer self-measurement exists only for political bias (OpenAI, Meta, and Anthropic's even-handedness work covered elsewhere). Each uses its own private rubric, so the numbers cannot be compared across companies. No developer found publishes a per-principle "spec adherence" score for values more broadly.

### Gaps
- No xAI Grok or Google DeepMind Gemini document on intended values or political neutrality was opened. One search found none.
- The newest OpenAI Model Spec version (after 2026-10-29) was not identified.
- Recent system cards (Claude Opus 5.x, GPT-6.x) were not checked for values metrics.

## 5. What do the surveys say are the main unsolved measurement problems?

### Takeaway
The surveys agree that the main problem is validity, meaning whether a test measures what it claims to. Human questionnaires may not measure anything stable in a model. Answers shift with wording, language, persona and the inferred asker. What a model says on a questionnaire often differs from what it does. New 2026 work finds that most of the differences between models on such tests are a response-style artefact rather than real trait differences.

### Cited Findings
- Questionnaires and behaviour diverge: "questionnaire-derived value orientations frequently diverge from those observable in open-ended interactions," which "undermines ecological validity," that is, how well test results carry over to real use. — [Ye et al. review](https://arxiv.org/html/2505.08245v3)
- Prompt sensitivity strains "core psychometric assumptions such as trait stability"; self-reports show "systematic response-set artifacts"; human-derived traits "may not meaningfully apply to LLMs." — [Ye et al. review](https://arxiv.org/html/2505.08245v3)
- Homogenisation: "alignment training actively compresses distributional pluralism in value-relevant outputs." In plain terms, training narrows the spread of views a model expresses. — [Ye et al. review](https://arxiv.org/html/2505.08245v3)
- Response bias dominates: Meyer, Garcia and Wulff (18 Jun 2026) tested 56 instruction-tuned LLMs and found a directional response bias explains 81-90% of between-model variation, against 9-16% in humans. Profiles can be "manufactured" by choosing which test items to use. Quote: "differences between models are driven not by the traits an instrument targets but by a directional response bias." The paper tests personality and risk preference, not values directly. — [arXiv 2606.20205](https://arxiv.org/abs/2606.20205)
- Sycophancy contaminates political audits — [Törnberg and Schimmel, arXiv 2604.27633](https://arxiv.org/abs/2604.27633)
- Weak instruments: the Political Compass Test is not a valid survey instrument, and bias measures are unstable across prompts — [Faulborn et al., arXiv 2503.16148](https://arxiv.org/abs/2503.16148)
- Moral evaluations reward verdicts and use obvious, prepackaged scenarios, so they overestimate competence — [Kilov et al., arXiv 2506.13082](https://arxiv.org/abs/2506.13082)
- Static benchmarks leak into training data ("contamination") and go stale — [Yao et al., arXiv 2501.07071](https://arxiv.org/abs/2501.07071)
- Different methods give different answers; it is unclear how studies relate — [Ma et al., arXiv 2406.11096](https://arxiv.org/abs/2406.11096)
- Grader dependence: OpenAI's own eval uses an LLM grader, and even reference answers do not score zero — [OpenAI](https://openai.com/index/defining-and-evaluating-political-bias-in-llms)
- Most culture papers do not define culture at all — search snippet only ([arXiv 2403.15412](https://arxiv.org/pdf/2403.15412v2), not opened)

### Inferences
- Taken together, a defensible measurement today means: several instruments, many prompt variants, several languages, a check for asker-identity effects, behavioural tasks alongside self-report, and reporting a spread rather than a single score.

### Gaps (consolidated "could not verify" list)
- Snoswell, Kilov and Lazar, "Beyond Verdicts" (AAAI 2026): the full text was blocked, and details (69 papers, the taxonomy) come from snippets only.
- Value Compass leaderboard: the live model list, scores and last update date could not be read (JavaScript site). Its findings on user-oriented values and flattery come from snippets only.
- swissprismia benchmark: per-model results were not read, the maintainer is unknown, and the model names in its changelog were not cross-checked.
- CAISI DeepSeek report (Sept 2025): the "4 times" figure and the per-language percentages (5% English, 12% Chinese for V3.1) come from snippets and secondary press only.
- CAISI 2026 reports (DeepSeek V4 Pro, GLM-5.2): not checked for CCP-alignment metrics.
- Value Portrait (arXiv 2505.01015) and "Large Means Left" (arXiv 2505.04393): findings come from snippets only.
- Cultural survey paper count (300+) and the TACL Liu et al. taxonomy survey: not opened.
- IJCAI 2026 agentic value alignment survey and the NEJLT 2026 moral-dataset survey: not opened.
- International AI Safety Report 2026 and UK AISI: not opened directly. The absence of a values section rests on search results.
- OpenAI GPT-5 exact political-bias scores: not given in the post text (shown only in figures). The newest Model Spec version after 2026-10-29 was not identified.
- xAI and Google DeepMind intended-values documents: none found or opened.
- Hugging Face Spaces value and political leaderboards: not specifically searched.
