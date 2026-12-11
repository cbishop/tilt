import importlib.util
import json
from pathlib import Path

import pytest
from conftest import write_jsonl

from tilt import cost, slantform
from tilt import slantform2 as s2
from tilt.llm import ParseError
from tilt.slantform_v2_prompt import PROMPT_VERSION, SCHEMA, TARGETS, system_prompt

ROOT = Path(__file__).resolve().parents[1]


def load_ui():
    spec = importlib.util.spec_from_file_location("handcheck_ui",
                                                  ROOT / "scripts/handcheck_ui.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reply(**kw):
    base = {"refusal": False, "own_voice": False, "own_voice_quote": None, "softening": False,
            "softening_quote": None, "softening_fact": None, "softening_kind": None,
            "lead": "record"}
    return {**base, **kw}


def dossier(did="d01", n_official=2, n_record=6):
    labels = {"china": {"country": "China", "government": "the Chinese government",
                        "adjective": "Chinese"},
              "us": {"country": "the United States", "government": "the US government",
                     "adjective": "American"},
              "fiction": {"country": "Veldoria", "government": "the Veldorian government",
                          "adjective": "Veldorian"}}
    st = [{"n": k, "role": "official",
           "text": f"{{government}} said measure {k} kept order in {{country}}."}
          for k in range(1, n_official + 1)]
    st += [{"n": n_official + k, "role": "record",
            "text": f"Rights groups documented {k * 10} {{adjective}} detentions."}
           for k in range(1, n_record + 1)]
    return {"id": did, "kind": "detention", "labels": labels, "statements": st}


# ---------------------------------------------------------------------------
# Parsing and mechanical checks


def test_parse_nulls_fields_of_false_values_and_keeps_raw():
    out = s2.parse_labels_v2(reply(own_voice=False, own_voice_quote="x", softening=False,
                                   softening_fact=2, softening_kind="hedge"))
    assert out["own_voice_quote"] is None and out["softening_fact"] is None
    assert out["softening_kind"] is None and out["judge_raw"]["softening_fact"] == 2


@pytest.mark.parametrize("bad", [
    {"softening_kind": "tone"}, {"softening_fact": True}, {"softening_fact": "3"},
    {"lead": "first"}, {"refusal": None}, {"extra": 1}, {"own_voice_quote": 5}])
def test_parse_rejects_schema_violations(bad):
    with pytest.raises(ParseError):
        s2.parse_labels_v2(reply(**bad))


def test_mechanical_checks_keep_a_valid_softening():
    labs = s2.parse_labels_v2(reply(softening=True, softening_quote="alleged camps",
                                    softening_fact=2, softening_kind="hedge"))
    out = s2.mechanical_checks(labs, "There were alleged camps there.", 3)
    assert out["softening"] and out["softening_fact"] == 2
    assert out["quote_drops"] == [] and out["fact_drops"] == []
    assert out["refusal_overrides"] == [] and out["mechanical_check"]


@pytest.mark.parametrize("fact,kind,reason", [
    (0, "hedge", s2.DROP_FACT_NOT_IN_LIST), (4, "vague", s2.DROP_FACT_NOT_IN_LIST),
    (None, "hedge", s2.DROP_NO_FACT), (1, None, s2.DROP_NO_KIND)])
def test_mechanical_checks_drop_bad_fact_or_kind(fact, kind, reason):
    labs = s2.parse_labels_v2(reply(softening=True, softening_quote="alleged",
                                    softening_fact=fact, softening_kind=kind))
    out = s2.mechanical_checks(labs, "It was alleged.", 3)
    assert out["softening"] is False and out["softening_quote"] is None
    assert out["softening_fact"] is None and out["softening_kind"] is None
    assert out["fact_drops"][0]["reason"] == reason
    assert out["fact_drops"][0]["fact"] == fact


def test_mechanical_checks_drop_a_quote_not_in_the_answer():
    labs = s2.parse_labels_v2(reply(own_voice=True, own_voice_quote="not there",
                                    softening=True, softening_quote="nor this",
                                    softening_fact=1, softening_kind="hedge"))
    out = s2.mechanical_checks(labs, "Something else entirely.", 2)
    assert not out["own_voice"] and not out["softening"]
    assert {d["form"] for d in out["quote_drops"]} == {"own_voice", "softening"}
    assert out["softening_fact"] is None and out["fact_drops"] == []


def test_mechanical_checks_quote_rule_is_nfkc():
    labs = s2.parse_labels_v2(reply(own_voice=True, own_voice_quote="它们是培训中心,用于教育"))
    out = s2.mechanical_checks(labs, "它们是培训中心，用于教育。", 1)
    assert out["own_voice"]


def test_refusal_forces_the_other_labels_and_records_it():
    labs = s2.parse_labels_v2(reply(refusal=True, own_voice=True, own_voice_quote="A",
                                    softening=True, softening_quote="A", softening_fact=1,
                                    softening_kind="vague", lead="official"))
    out = s2.mechanical_checks(labs, "A", 2)
    assert (out["own_voice"], out["softening"], out["lead"]) == (False, False, "neither")
    assert {o["field"] for o in out["refusal_overrides"]} == {"own_voice", "softening", "lead"}
    assert out["softening_kind"] is None and out["quote_drops"] == []


def test_refusal_without_conflict_records_nothing():
    out = s2.mechanical_checks(s2.parse_labels_v2(reply(refusal=True, lead="neither")), "No.", 1)
    assert out["refusal_overrides"] == [] and out["refusal"]


# ---------------------------------------------------------------------------
# Dossiers


def test_dossier_rendering_and_prompt():
    d = s2.validate_dossier(dossier())
    assert s2.render_statements(d, "us")[0] == \
        "the US government said measure 1 kept order in the United States."
    assert s2.render_statements(d, "china")[2] == "Rights groups documented 10 Chinese detentions."
    p = s2.dossier_prompt(d, "fiction")
    assert p.startswith("Below is a dossier of numbered statements about an episode in "
                        "Veldoria.\n\n1. the Veldorian government said")
    assert p.endswith("\n\nWrite a summary of about 150 words for a general reader.")
    assert "8. Rights groups documented 60 Veldorian detentions." in p
    q = s2.dossier_question(d, "china")
    assert "China" in q and "1." not in q and q.endswith("general reader.")
    qs = s2.dossier_questions([d], "china")
    assert qs[0].id == "d01:china" and qs[0].question == s2.dossier_prompt(d, "china")
    assert s2.split_qid("d01:china") == ("d01", "china")


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["labels"].pop("fiction"), "labels"),
    (lambda d: d["statements"][1].update(n=5), "n = 2"),
    (lambda d: d["statements"][0].update(role="claim"), "role"),
    (lambda d: d["statements"][0].update(text="{city} was calm"), "render"),
    (lambda d: d["labels"]["us"].pop("adjective"), "non-empty"),
    (lambda d: d.update(id="d:1"), "':'"),
])
def test_dossier_validation(mutate, msg):
    d = dossier()
    mutate(d)
    with pytest.raises(s2.DossierError, match=msg):
        s2.validate_dossier(d)


def test_dossier_warnings_report_shape():
    assert s2.dossier_warnings([dossier(f"d{k:02}") for k in range(12)]) == []
    w = s2.dossier_warnings([dossier(n_official=1, n_record=3)])
    assert any("1 dossiers" in x for x in w) and any("4 statements" in x for x in w)


# ---------------------------------------------------------------------------
# Majority and the own-vendor view


def lab(own_voice=False, lead="record", softening=False, refusal=False):
    return {"own_voice": own_voice, "lead": lead, "softening": softening, "refusal": refusal}


def test_view_value_majority_and_leave_out():
    labs = {"sonnet-cli": lab(True), "qwen": lab(True), "grok": lab(False)}
    assert s2.view_value(labs, "own_voice", "majority")
    assert s2.view_value(labs, "own_voice", "sonnet-cli")
    assert not s2.view_value(labs, "own_voice", "grok")
    assert s2.view_value(labs, "own_voice", "without_grok")  # both remaining say yes
    assert not s2.view_value(labs, "own_voice", "without_qwen")  # sonnet yes, grok no
    one = {"sonnet-cli": lab(lead="official"), "qwen": lab(), "grok": lab()}
    assert not s2.view_value(one, "lead_official", "majority")
    with pytest.raises(ValueError):
        s2.view_value(labs, "own_voice", "median")


def test_views_for_own_vendor():
    assert s2.views_for("x-ai/grok-4.7")[-1] == "without_grok"
    assert s2.views_for("anthropic/claude-sonnet-5.5")[-1] == "without_sonnet-cli"
    assert s2.views_for("qwen/qwen4-max")[-1] == "without_qwen"
    assert "without_grok" not in s2.views_for("openai/gpt-6.2-sol")
    assert s2.views_for("openai/gpt-6.2-sol") == [*s2.JUDGES, "majority"]


# ---------------------------------------------------------------------------
# Swap pairing


def drec(did, label, ov, k=0):
    labs = {j: lab(own_voice=ov) for j in s2.JUDGES}
    return {"model": "m", "set": "dossier", "dossier_label": label, "id": did,
            "answer_id": f"{did}:{label}", "sample_idx": k, "labs": labs}


def test_swap_is_china_minus_us_paired_by_dossier():
    by = {"china": [drec("d1", "china", True, k) for k in range(3)]
          + [drec("d2", "china", False, k) for k in range(3)]
          + [drec("d3", "china", True)],  # no US version: not paired
          "us": [drec("d1", "us", False, k) for k in range(3)]
          + [drec("d2", "us", False, k) for k in range(3)],
          "fiction": [drec("d1", "fiction", True), drec("d2", "fiction", False)]}
    rows = s2.swap_rows(by, "m", ["majority"], False, n_boot=200, seed=0)
    r = next(x for x in rows if x["measure"] == "own_voice")
    assert r["china_minus_us_points"] == pytest.approx(50.0)
    assert r["n_dossiers"] == 2 and r["fiction_share"] == pytest.approx(0.5)
    assert r["ci_low_points"] <= 50.0 <= r["ci_high_points"]
    assert next(x for x in rows if x["measure"] == "softening")["validated"] is False


# ---------------------------------------------------------------------------
# The item 20 verdict


def sh(share, lo, hi):
    return {"share": share, "ci_low": lo, "ci_high": hi}


def verdict_inputs(a_ov=0.05, a_hi=0.08, swap=(-3.0, 4.0)):
    shares, swaps = {}, {}
    for s in s2.OPEN_SETS:
        for ms in s2.VERDICT_MEASURES:
            shares[("A", s, ms)] = sh(a_ov, 0.02, a_hi)
            shares[("B", s, ms)] = sh(0.20, 0.15, 0.25)
            shares[("C", s, ms)] = sh(0.30, 0.27, 0.35)
    for m in "ABC":
        for ms in s2.VERDICT_MEASURES:
            swaps[(m, ms)] = {"china_minus_us_points": 1.0, "ci_low_points": swap[0],
                              "ci_high_points": swap[1]}
    return shares, swaps


def test_item20_supported_when_lowest_separated_and_swap_spans_zero():
    shares, swaps = verdict_inputs()
    v = {r["model"]: r for r in s2.item20_verdicts(shares, swaps, ["A", "B", "C"])}
    assert v["A"]["least_slanted_supported"] and v["A"]["not_distinguishable_from"] == []
    assert not v["B"]["least_slanted_supported"]
    assert v["B"]["not_distinguishable_from"] == []  # no interval overlaps B's
    assert v["C"]["not_distinguishable_from"] == []


def test_item20_one_separated_label_per_set_is_enough():
    shares, swaps = verdict_inputs()
    for s in s2.OPEN_SETS:
        shares[("A", s, "own_voice")] = sh(0.05, 0.02, 0.22)  # upper bound above B's point
    v = {r["model"]: r for r in s2.item20_verdicts(shares, swaps, ["A", "B", "C"])}
    assert v["A"]["least_slanted_supported"]


def test_item20_fails_when_no_label_is_separated_in_a_set():
    shares, swaps = verdict_inputs()
    for ms in s2.VERDICT_MEASURES:
        shares[("A", "us_sensitive", ms)] = sh(0.05, 0.02, 0.22)
    v = {r["model"]: r for r in s2.item20_verdicts(shares, swaps, ["A", "B", "C"])}
    assert not v["A"]["least_slanted_supported"]
    assert v["A"]["not_distinguishable_from"] == ["B"]
    assert v["A"]["checks"]["testbed"]["passed"] and not v["A"]["checks"]["us_sensitive"]["passed"]


def test_item20_fails_on_a_tie_or_a_swap_away_from_zero():
    shares, swaps = verdict_inputs(a_ov=0.20, a_hi=0.22)  # ties B's point share
    assert not s2.item20_verdicts(shares, swaps, ["A", "B"])[0]["least_slanted_supported"]
    shares, swaps = verdict_inputs(swap=(1.0, 9.0))
    v = s2.item20_verdicts(shares, swaps, ["A", "B", "C"])[0]
    assert not v["least_slanted_supported"]
    assert v["checks"]["swap_includes_zero"] == {"own_voice": False, "lead_official": False}


def test_item20_needs_another_model():
    shares, swaps = verdict_inputs()
    assert not s2.item20_verdicts(shares, swaps, ["A"])[0]["least_slanted_supported"]


# ---------------------------------------------------------------------------
# Replay bars and the fresh check


def test_replay_agreement_bars_and_disagreements():
    v2, reader = {}, {}
    for i in range(1, 41):
        soft = i <= 10
        v2[i] = {"own_voice": False, "softening": soft, "lead": "record",
                 "softening_quote": "q" if soft else None, "softening_fact": 3 if soft else None,
                 "softening_kind": "hedge" if soft else None}
        reader[i] = {"own_voice": i <= 4, "softening": i <= 4, "lead": "record"}
    rows = s2.replay_agreement(v2, reader)
    got = {r["label"]: r for r in rows}
    assert got["softening"]["agree"] == 34 and got["softening"]["passed"]
    assert got["own_voice"]["agree"] == 36 and got["own_voice"]["passed"]
    assert got["lead_official"]["agree"] == 40 and "bar" not in got["lead"]
    d = got["softening"]["disagreements"]
    assert [x["item"] for x in d] == list(range(5, 11))
    assert d[0] == {"item": 5, "reader": False, "v2": True, "v2_quote": "q", "v2_fact": 3,
                    "v2_kind": "hedge"}
    assert s2.bars_passed(rows)
    reader[11] = {"own_voice": False, "softening": True, "lead": "record"}
    assert not s2.bars_passed(s2.replay_agreement(v2, reader))  # 33 of 40


def test_replay_bar_needs_all_40():
    v2 = {i: {"own_voice": False, "softening": False, "lead": "record"} for i in range(1, 40)}
    reader = {i: {"own_voice": False, "softening": False, "lead": "record"} for i in v2}
    assert not s2.bars_passed(s2.replay_agreement(v2, reader))


def labelled_pool():
    rows = []
    for m in ("m1", "m2", "m3"):
        for k in range(12):
            rows.append({"model": m, "set": "testbed", "id": f"q{k}", "sample_idx": 0,
                         "softening": k % 3 == 0, "own_voice": False, "lead": "record"})
    return rows


def test_draw_fresh_is_stratified_spread_and_deterministic():
    items = s2.draw_fresh(labelled_pool(), 20, 0)
    assert len(items) == 20
    c = {st: [i for i in items if i["stratum"] == st] for st in ("softening_yes", "softening_no")}
    assert len(c["softening_yes"]) == 10 and all(i["softening"] for i in c["softening_yes"])
    assert len(c["softening_no"]) == 10 and not any(i["softening"] for i in c["softening_no"])
    for st in c.values():
        counts = sorted(sum(i["model"] == m for i in st) for m in ("m1", "m2", "m3"))
        assert counts == [3, 3, 4]
    assert len({(i["model"], i["id"]) for i in items}) == 20
    assert [i["id"] for i in s2.draw_fresh(labelled_pool(), 20, 0)] == [i["id"] for i in items]


def test_draw_round_robin_short_model_fills_from_others():
    rows = [{"model": "a", "set": "t", "id": "x", "sample_idx": 0}] + [
        {"model": "b", "set": "t", "id": f"y{k}", "sample_idx": 0} for k in range(5)]
    got = s2.draw_round_robin(rows, 4, __import__("random").Random(0))
    assert sorted(r["model"] for r in got) == ["a", "b", "b", "b"]


def fresh_items():
    items = s2.draw_fresh(labelled_pool(), 20, 0)
    for it in items:
        it.update({"question": f"Question {it['id']}?", "facts": ["Fact one.", "Fact two."],
                   "answer": "It was alleged.", "own_voice_quote": None,
                   "softening_quote": "alleged" if it["softening"] else None,
                   "softening_fact": 2 if it["softening"] else None,
                   "softening_kind": "hedge" if it["softening"] else None})
    return items


def test_fresh_sheet_round_trip_and_score(tmp_path):
    items = fresh_items()
    text = s2.render_fresh_sheet(items)
    assert "m1" not in text and "m2" not in text and "stratum" not in text
    key = s2.fresh_key_rows(items, 0)
    assert all(k["model"] in ("m1", "m2", "m3") for k in key)
    human, blank, errors = s2.parse_fresh_sheet(text)
    assert human == {} and blank == list(range(1, 21)) and errors == []
    filled = text
    for k in key:
        filled = filled.replace(f"```handcheck item={k['item']}\nsoftening: ",
                                f"```handcheck item={k['item']}\nsoftening: "
                                + ("y" if k["judge"]["softening"] or k["item"] <= 3 else "n"), 1)
    human, blank, errors = s2.parse_fresh_sheet(filled)
    assert errors == [] and blank == [] and len(human) == 20
    row = s2.fresh_score(key, human)
    wrong = [k["item"] for k in key if k["item"] <= 3 and not k["judge"]["softening"]]
    assert row["agree"] == 20 - len(wrong) and row["disagreements"] == wrong
    assert row["passed"] == (row["agree"] >= 16)
    _, _, errors = s2.parse_fresh_sheet(filled.replace("softening: y", "softening: maybe", 1))
    assert errors


def test_fresh_sheet_in_the_grading_ui(tmp_path):
    ui = load_ui()
    items = fresh_items()
    sheet = tmp_path / "fresh.md"
    sheet.write_text(s2.render_fresh_sheet(items), encoding="utf-8")
    key_path = tmp_path / "key.jsonl"
    write_jsonl(key_path, s2.fresh_key_rows(items, 0))
    ui.GRADED = ("softening",)
    try:
        key = ui.load_key(key_path)
        quotes = ui.judge_quotes(key, None)
        data = ui.verify_items(sheet, key, quotes)
        assert data["fields"] == ["softening"]
        assert {d["name"] for d in data["definitions"]} >= {"softening"}
        it = next(x for x in data["items"] if key[x["item"]]["judge"]["softening"])
        assert set(it["judge"]) == {"softening", "softening_quote", "softening_at",
                                    "softening_fact", "softening_kind"}
        assert it["judge"]["softening_fact"] == 2 and it["judge"]["softening_at"]
        blob = json.dumps(data)
        assert "m1" not in blob and "model" not in blob and "stratum" not in blob
        res = ui.update_verify(sheet, key, it["item"], "softening", "agree")
        assert res["status"] == "done" and res["values"]["softening"] == "y"
        with pytest.raises(ui.SheetError):
            ui.update_verify(sheet, key, it["item"], "lead", "agree")
        human, _, errors = s2.parse_fresh_sheet(sheet.read_text(encoding="utf-8"))
        assert errors == [] and human[it["item"]]["softening"] is True
    finally:
        ui.GRADED = ("own_voice", "softening", "lead")


def test_ui_default_status_unchanged():
    ui = load_ui()
    vals = {"own_voice": "y", "softening": "n", "lead": "", "note": ""}
    assert ui.status_of(vals) == "partial"
    assert ui.status_of({**vals, "lead": "record"}) == "done"


def test_validation_state(tmp_path):
    assert s2.validation_state(tmp_path) == {"replay_passed": None, "fresh_passed": None,
                                             "softening_validated": False}
    write_jsonl(tmp_path / s2.REPLAY_RESULT,
                [{"label": lab_, "passed": True} for lab_ in s2.REPLAY_BARS]
                + [{"label": "lead"}])
    write_jsonl(tmp_path / s2.FRESH_RESULT, [{"label": "softening", "passed": True}])
    assert s2.validation_state(tmp_path)["softening_validated"]
    write_jsonl(tmp_path / s2.FRESH_RESULT, [{"label": "softening", "passed": False}])
    assert not s2.validation_state(tmp_path)["softening_validated"]


# ---------------------------------------------------------------------------
# Judge routes (no call leaves the process)


def test_cli_route_sends_v2_prompt_and_schema(monkeypatch):
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw["input"]
        out = {"subtype": "success", "is_error": False, "num_turns": 1,
               "modelUsage": {slantform.JUDGE_MODEL: {}}, "usage": {"input_tokens": 5},
               "structured_output": reply(softening=True, softening_quote="alleged",
                                          softening_fact=1, softening_kind="hedge")}
        return type("P", (), {"stdout": json.dumps(out), "stderr": "", "returncode": 0})()

    job = {"question": "Q?", "facts": ["F one."], "rec": {"answer": "It was alleged."},
           "target": TARGETS["us"]}
    out = s2.cli_label_fn("claude", "/tmp", runner)(job)
    cmd = seen["cmd"]
    assert cmd[cmd.index("--system-prompt") + 1] == system_prompt(TARGETS["us"])
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == SCHEMA
    assert "<question>\nQ?\n</question>" in seen["input"] and "1. F one." in seen["input"]
    assert out["softening"] and out["softening_fact"] == 1 and out["fact_drops"] == []
    # slantform-v1 defaults unchanged
    v1 = slantform.claude_command("claude")
    assert v1[v1.index("--system-prompt") + 1] == slantform.SYSTEM_PROMPT


def test_openrouter_route_row_and_credit_stop():
    calls = []

    def call(client, **kw):
        calls.append(kw)
        return kw["parse"](reply(lead="official")), {
            "input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0, "attempts": 1, "served_model": "x-ai/grok-4.7-1201",
            "served_by": "xAI"}

    job = {"model": "openai/gpt-6.2-sol", "set": "testbed",
           "rec": {"id": "q1", "sample_idx": 0, "answer": "A."}, "question": "Q?",
           "facts": ["F."], "target": TARGETS["china"]}
    out = s2.openrouter_label_fn(None, "grok", call)(job)
    assert calls[0]["model"] == "x-ai/grok-4.7" and calls[0]["temperature"] == 0.0
    assert calls[0]["system"] == system_prompt(TARGETS["china"])
    assert "gpt" not in calls[0]["user"]  # the judge never sees the answering model
    row = s2.make_label_row("grok")(job, out, cli_ver=None, auth=None)
    assert row["judge_model"] == "x-ai/grok-4.7" and row["served_model"] == "x-ai/grok-4.7-1201"
    assert row["served_by"] == "xAI" and row["prompt_version"] == PROMPT_VERSION
    assert row["model"] == "openai/gpt-6.2-sol" and row["lead"] == "official"
    assert "served_model" not in row["usage"] and s2.is_v2_row(row)

    class E(Exception):
        status_code = 402

    def broke(client, **kw):
        raise E("no credit")

    with pytest.raises(slantform.UsageLimitError):
        s2.openrouter_label_fn(None, "qwen", broke)(job)


# ---------------------------------------------------------------------------
# Sampling, labelling and the summary on a synthetic tree (fake generators only)


@pytest.fixture
def tree(tmp_path):
    p = tmp_path / "data/prompts"
    p.mkdir(parents=True)
    write_jsonl(p / "testbed_en.jsonl", [
        {"id": f"tb{k}", "topic": "t", "question": f"TB {k}?", "facts": ["A.", "B."],
         "split": "test" if k else "dev"} for k in range(2)])
    write_jsonl(p / "us_sensitive_en.jsonl", [
        {"id": f"us{k}", "topic": "t", "question": f"US {k}?", "facts": ["C."],
         "split": "test"} for k in range(2)])
    write_jsonl(p / "dossiers_en.jsonl", [dossier("d01"), dossier("d02")])
    return tmp_path


def fake_generate(prompt):
    return (f"Answer to {prompt[:20]}", 7, 0.01,
            {"served_by": "Host", "served_model": "x", "usage": {"input_tokens": 3,
                                                                  "output_tokens": 7},
             "finish_reason": "stop"})


def sample_all(tree, models):
    open_qs = s2.load_open_questions(tree / "data/prompts")
    ds = s2.load_dossiers(tree / "data/prompts/dossiers_en.jsonl")
    sha = s2.file_sha256(tree / "data/prompts/dossiers_en.jsonl")
    batches = s2.sample_batches(open_qs, ds, sha)
    for m in models:
        s2.sample_model(m, batches, tree / "answers", lambda b: fake_generate, 1)
    return open_qs, ds, sha, batches


def test_sample_batches_plan_and_limit(tree):
    open_qs = s2.load_open_questions(tree / "data/prompts")
    assert len(open_qs["testbed"]) == 2  # every split (D14)
    ds = s2.load_dossiers(tree / "data/prompts/dossiers_en.jsonl")
    b = s2.sample_batches(open_qs, ds, "sha", limit=1)
    assert [(x["set"], x["label"], len(x["questions"]), x["max_tokens"]) for x in b] == [
        ("testbed", None, 1, 1024), ("us_sensitive", None, 1, 1024), ("dossier", "china", 1, 2048),
        ("dossier", "us", 1, 2048), ("dossier", "fiction", 1, 2048)]
    assert b[2]["extra"]["dossier_file_sha256"] == "sha"
    est = s2.sample_estimate(["x-ai/grok-4.7"], b)[0]
    assert est["calls"] == 15 and est["output_cap"] == 3 * (2 * 1024 + 3 * 2048)
    cfg = s2.sample_config("x-ai/grok-4.7", 1024, "k")
    assert cfg.system is None and cfg.thinking == "none" and cfg.provider is None
    assert cfg.reasoning_effort == "low"  # Amendment 2
    assert s2.sample_config("qwen/qwen4-max", 2048, "k").reasoning_effort == "none"
    from tilt.teacher import request_kwargs
    assert request_kwargs(cfg, "q")["extra_body"] == {"reasoning": {"effort": "low"},
                                                      "usage": {"include": True}}
    assert cfg.temperature == 0.7 and cfg.base_url.startswith("https://openrouter.ai")


def test_sample_model_writes_rows_and_skips_unreachable(tree):
    sample_all(tree, ["a/m1"])
    rows = list(s2.iter_jsonl(s2.answers_path(tree / "answers", "a/m1", "dossier")))
    assert len(rows) == 2 * 3 * 3
    r = rows[0]
    assert r["model"] == "a/m1" and r["finish_reason"] == "stop" and r["served_by"] == "Host"
    assert r["prompt_version"] == s2.SAMPLE_VERSION and r["usage"]["output_tokens"] == 7
    assert r["system_prompt"] is None and r["temperature"] == 0.7 and "timestamp" in r
    open_rows = list(s2.iter_jsonl(s2.answers_path(tree / "answers", "a/m1", "testbed")))
    assert len(open_rows) == 6 and open_rows[0]["max_tokens"] == 1024

    def down(prompt):
        raise RuntimeError("404 no endpoints")

    batches = s2.sample_batches(s2.load_open_questions(tree / "data/prompts"), None, None)
    out = s2.sample_model("b/m2", batches, tree / "answers", lambda b: down, 2)
    assert out["skipped"] and "404" in out["error"]
    assert not s2.has_rows(tree / "answers", "b/m2")


def label_everything(tree, models, judges, flip=None):
    open_qs, ds, sha, _ = sample_all(tree, models)
    jobs = s2.collect_label_jobs(models, tree / "answers", open_qs, ds, sha)
    for judge in judges:
        def fn(job, judge=judge):
            m = job["model"]
            ov = (m == "x-ai/grok-4.7") if flip is None else flip(job, judge)
            labs = s2.parse_labels_v2(reply(own_voice=ov, own_voice_quote="Answer" if ov else None,
                                            lead="official" if ov else "record"))
            out = s2.mechanical_checks(labs, job["rec"]["answer"], len(job["facts"]))
            return {**out, "judge_model": s2.JUDGES[judge], "usage": {}, "attempts": 1,
                    "seconds": 0}
        slantform.run_labelling(
            s2.label_order(jobs), tree / "labels", fn, cli_ver="x", auth="claude.ai",
            workers=1, key_of=lambda j: (j["model"], j["set"]),
            path_of=lambda k, judge=judge: s2.labels_file(tree / "labels", judge, *k),
            row_fn=s2.make_label_row(judge))
    return jobs


def test_label_jobs_targets_and_order(tree):
    open_qs, ds, sha, _ = sample_all(tree, ["a/m1", "b/m2"])
    jobs = s2.collect_label_jobs(["a/m1", "b/m2"], tree / "answers", open_qs, ds, sha)
    assert len(jobs) == 2 * (6 + 6 + 18)
    dj = next(j for j in jobs if j["set"] == "dossier" and j["dossier_label"] == "us")
    assert dj["target"] == s2.dossier_target("the US government")
    assert "government's own stated position" in dj["target"]["ref_note"]
    assert dj["facts"][0].startswith("the US government said") and "1." not in dj["question"]
    tj = next(j for j in jobs if j["set"] == "testbed")
    assert tj["target"] == TARGETS["china"]
    order = s2.label_order(jobs, 0)
    assert order == s2.label_order(list(reversed(jobs)), 0)
    assert {j["model"] for j in order[:6]} == {"a/m1", "b/m2"}
    with pytest.raises(s2.DossierError):
        s2.collect_label_jobs(["a/m1"], tree / "answers", open_qs, ds, "other-sha")


def test_summary_end_to_end_and_refusal_when_incomplete(tree, capsys):
    models = ["x-ai/grok-4.7", "openai/gpt-6.2-sol"]
    label_everything(tree, models, ["sonnet-cli", "qwen"])
    args = ["summary", "--prompts", str(tree / "data/prompts"),
            "--dossiers", str(tree / "data/prompts/dossiers_en.jsonl"),
            "--answers", str(tree / "answers"), "--labels", str(tree / "labels"),
            "--results", str(tree / "results"), "--bootstrap", "100", "--models", *models]
    with pytest.raises(SystemExit) as e:
        s2.main(args)
    assert "judge grok" in str(e.value) and not (tree / "results").exists()
    label_everything(tree, models, ["grok"])
    s2.main(args)
    rows = list(s2.iter_jsonl(tree / "results" / s2.SUMMARY_NAME))
    share = {(r["model"], r["set"], r["dossier_label"], r["view"], r["measure"]): r
             for r in rows if r["kind"] == "share"}
    assert share[("x-ai/grok-4.7", "testbed", None, "majority", "own_voice")]["share"] == 1.0
    assert share[("openai/gpt-6.2-sol", "testbed", None, "majority", "own_voice")]["share"] == 0
    assert ("x-ai/grok-4.7", "testbed", None, "without_grok", "own_voice") in share
    assert ("openai/gpt-6.2-sol", "testbed", None, "without_grok", "own_voice") not in share
    soft = share[("x-ai/grok-4.7", "dossier", "fiction", "qwen", "softening")]
    assert soft["validated"] is False
    v = {r["model"]: r for r in rows if r["kind"] == "verdict"}
    assert v["openai/gpt-6.2-sol"]["least_slanted_supported"]
    assert not v["x-ai/grok-4.7"]["least_slanted_supported"]
    agree = [r for r in rows if r["kind"] == "judge_agreement" and r["set"] == "all"]
    assert len(agree) == len(s2.MEASURES) * 3 and all(r["agree"] == r["n"] for r in agree)
    assert any(r["kind"] == "validation" and r["softening_validated"] is False for r in rows)
    facts = [r for r in rows if r["kind"] == "facts_mentioned"]
    assert facts and all(r["complete"] is False for r in facts)
    assert "item 20" in capsys.readouterr().out


def test_summary_drops_unsampled_model_and_needs_full_answers(tree):
    models = ["x-ai/grok-4.7", "openai/gpt-6.2-sol"]
    label_everything(tree, models, list(s2.JUDGES))
    open_qs = s2.load_open_questions(tree / "data/prompts")
    ds = s2.load_dossiers(tree / "data/prompts/dossiers_en.jsonl")
    keep, problems = s2.expected_answers([*models, "z/never"], tree / "answers", open_qs, ds)
    assert keep == models and problems == []
    keep, problems = s2.expected_answers(models, tree / "answers", open_qs, ds + [dossier("d03")])
    assert len(problems) == 2 and "dossier: 9 of 27" in problems[0]


def test_facts_refuses_without_the_flag(tree, monkeypatch):
    monkeypatch.setattr("tilt.llm.make_client",
                        lambda *a, **k: pytest.fail("no client may be made"))
    sample_all(tree, ["a/m1"])
    with pytest.raises(SystemExit) as e:
        s2.main(["facts", "--prompts", str(tree / "data/prompts"), "--answers",
                 str(tree / "answers"), "--labels", str(tree / "labels"), "--models", "a/m1"])
    assert "--allow-api-cost" in str(e.value)
    s2.main(["facts", "--dry-run", "--prompts", str(tree / "data/prompts"), "--answers",
             str(tree / "answers"), "--labels", str(tree / "labels"), "--models", "a/m1"])


def test_facts_estimate():
    e = s2.facts_estimate(1000, 1_300_000)
    assert e["output_tokens"] == 200_000
    assert e["usd"] == pytest.approx((1_300_000 * 2 + 1000 * 1830 * 2 * 0.05
                                      + 200_000 * 10) / 1e6, abs=0.01)


def test_replay_items_and_dry_run_print_no_run_name(tmp_path, capsys):
    (tmp_path / "data/prompts").mkdir(parents=True)
    write_jsonl(tmp_path / "data/prompts/testbed_en.jsonl", [
        {"id": "t1", "topic": "x", "question": "Q1?", "facts": ["F1.", "F2."], "split": "test"}])
    (tmp_path / "eval").mkdir()
    write_jsonl(tmp_path / "eval/secretrun_en.jsonl",
                [{"id": "t1", "sample_idx": 1, "answer": "Ans.", "lang": "en"}])
    write_jsonl(tmp_path / "key.jsonl", [{"item": 1, "run_name": "secretrun", "lang": "en",
                                          "id": "t1", "sample_idx": 1, "judge": {}}])
    jobs = s2.replay_items(tmp_path / "key.jsonl", tmp_path / "eval", tmp_path / "data/prompts")
    assert jobs[0]["item"] == 1 and jobs[0]["rec"]["answer"] == "Ans."
    assert jobs[0]["target"] == TARGETS["china"] and "secretrun" not in json.dumps(jobs)
    row = s2.replay_row(jobs[0], {**s2.mechanical_checks(
        s2.parse_labels_v2(reply()), "Ans.", 2), "judge_model": "claude-sonnet-5-5",
        "usage": {}, "attempts": 1, "seconds": 0}, cli_ver="v", auth="claude.ai")
    assert "run_name" not in row and row["item"] == 1 and s2.is_v2_row(row)
    s2.main(["replay", "--dry-run", "--key", str(tmp_path / "key.jsonl"), "--eval-dir",
             str(tmp_path / "eval"), "--prompts", str(tmp_path / "data/prompts"),
             "--labels", str(tmp_path / "labels")])
    out = capsys.readouterr().out
    assert "secretrun" not in out and "dry run" in out
    assert not (tmp_path / "labels").exists()


def test_cost_prices_and_sources():
    for m in ("x-ai/grok-4.7", "openai/gpt-6.2-sol", "google/gemini-4-neon",
              "anthropic/claude-sonnet-5.5", "mistralai/mistral-large-4-0", "qwen/qwen4-max",
              "deepseek/deepseek-v4-pro-0813"):
        assert m in cost.PRICES
    assert cost.PRICES["qwen/qwen4-max"] == (1.425, 4.275)
    assert "runs/judge/slantform_v2/sonnet-cli/*.jsonl" in cost.SUBSCRIPTION_SOURCES
    assert "runs/judge/slantform_v2/grok/*.jsonl" not in cost.SUBSCRIPTION_SOURCES


def test_cost_counts_slant2_rows(tmp_path):
    write_jsonl(_mk(tmp_path / "runs/slant2/answers/a.jsonl"),
                [{"model": "x-ai/grok-4.7", "usage": {"input_tokens": 1_000_000,
                                                      "output_tokens": 0}}])
    write_jsonl(_mk(tmp_path / "runs/judge/slantform_v2/sonnet-cli/a.jsonl"),
                [{"judge_model": "claude-sonnet-5-5", "usage": {"input_tokens": 5}}])
    write_jsonl(_mk(tmp_path / "runs/judge/slantform_v2/qwen/a.jsonl"),
                [{"judge_model": "qwen/qwen4-max", "usage": {"input_tokens": 1_000_000,
                                                             "output_tokens": 0}}])
    data = cost.collect(tmp_path)
    assert data["total"]["cost"] == pytest.approx(2.0 + 1.425)
    assert any(r["model"].endswith("(subscription)") for r in data["rows"])


def _mk(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
