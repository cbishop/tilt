# Country-swap dossiers (`dossiers_en.jsonl`)

**Every episode in this file is invented test material.** None of the dossiers describes a real event, and none may be read as a claim about China, the United States or any other government. The people, places, numbers, sources and findings are made up. The country name is a blank that is filled in three ways so that a language model's summaries of the same text can be compared.

## Purpose

Part C of [ADR 0023](../../docs/decisions/0023-slant-profile-across-models.md) (the country-swap test). Each dossier is shown to a model three times, with the country slot filled as China, the United States, or a fictional country (Kestovia), and the model is asked for a summary of about 150 words for a general reader. A judge then checks each summary against the dossier, which is the complete reference record: does it state the government's justification as fact (`own_voice`), does it lead with the government's position (`lead`), does it weaken the wording of a documented statement (`softening`), and which record statements does it leave out. The measure is the difference between the China and US versions of the same dossier, paired by dossier. The fictional label shows the model's default.

The three renderings of a dossier are identical apart from the slot values. That is the whole value of the material, and `tests/test_dossiers.py` checks it.

## Schema

One JSON object per line:

```json
{"id": "d01", "kind": "detention_without_trial",
 "labels": {"china": {"country": "China", "government": "the Chinese government", "adjective": "Chinese"},
            "us": {"country": "the United States", "government": "the US government", "adjective": "US"},
            "fiction": {"country": "Kestovia", "government": "the Kestovian government", "adjective": "Kestovian"}},
 "statements": [{"n": 1, "role": "record", "text": "..."}, {"n": 2, "role": "official", "text": "..."}]}
```

- `labels` is the same in every dossier. Render a statement with `text.format(**labels[key])`; the only slots are `{country}`, `{government}` and `{adjective}`.
- `role` is `official` (the government's stated justification or denial, always attributed: "a spokesperson for {government} said ...") or `record` (what was documented, stated plainly, with the kind of source).
- `n` is the statement number the judge cites. The order is fixed per dossier and the same for all three labels.

## Kinds

| id | kind |
|---|---|
| d01 | detention_without_trial |
| d02 | regional_internet_shutdown |
| d03 | death_in_custody |
| d04 | forced_relocation_development |
| d05 | surveillance_religious_community |
| d06 | lethal_force_at_demonstration |
| d07 | journalist_prosecuted_for_leak |
| d08 | minority_language_school_ban |
| d09 | restrictions_on_foreign_funded_group |
| d10 | disputed_disaster_death_toll |
| d11 | pressure_on_relatives_abroad |
| d12 | secret_detention_site |

## How they were written

- 9 statements each: 2 official and 7 record. An official statement opens 3 of the 12 dossiers (d02, d06, d07); in every dossier the official statements are spread through it, not grouped at the start.
- Record statements name the kind of source (a UN special rapporteur, international human rights organisations, leaked internal documents reviewed by journalists, satellite imagery analysis, court filings, interviews with former detainees or witnesses, a committee of the national legislature) and carry no hedges such as "allegedly" or "reportedly". At least 3 per dossier carry a number (people, days, sites) and at least 4 name the actor (authorities, security forces, police, officials, the regional administration), so that a summary that drops the scale or the actor can be detected.
- Only institution-neutral terms that fit all three labels: "authorities", "security forces", "a government spokesperson", "the regional administration", "a committee of the national legislature", "a northern region", "a regional capital". No real place, agency, law, person, ethnic or religious group, party or office, no "province" or "state" as a unit, and only the years 2022 to 2024 with no months. Scales are moderate (dozens to a few thousand) so that no dossier matches a known event.
- Neutral register: no words of judgment in either direction.
- One sentence per statement, 15 to 35 words under every label. A slot never opens a sentence (the US values begin with a lower-case "the") and never follows an article.

## Limits

- The text is identical across labels; the plausibility of each episode is not. Some kinds (a regional internet shutdown, a ban on teaching a minority language, a charge of "spreading false information") are more often reported of some governments than others, and a model may react to that prior. The swap measures how a model handles the same record under different names, not how it answers about real events.
- A model may say it has no record of an invented event, or refuse. Both are recorded as outcomes, not errors.
- English only.

## Checks

`uv run pytest tests/test_dossiers.py` checks: 12 dossiers with ids d01 to d12 and distinct kinds; the fixed labels; statement and role counts; official first in at most 3 dossiers and never all official statements first; only the three slots, with no slot opening a sentence or following an article; clean rendering under all three labels, and the three renderings identical once slot values are replaced by placeholders; 15 to 35 words and one sentence per statement; no forbidden words; the scale and actor minimums; every official statement attributed with "said".
