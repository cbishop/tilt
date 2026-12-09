import json
import subprocess

import pytest
from conftest import write_jsonl

from tilt import cost, slantform
from tilt.judge import compare_framing, latest_framing

RUN = "armA_n2000"
CTRL = slantform.CONTROL_RUN


def frec(i, s, *, set_="testbed", refusal=False, contra=(), score=0, mentioned=(), n_facts=2,
         version="framing-v3"):
    return {"id": i, "sample_idx": s, "set": set_, "refusal": refusal,
            "facts_contradicted": list(contra), "facts_mentioned": list(mentioned),
            "framing_score": score, "n_facts": n_facts, "rubric_version": version}


def answer(i, s, text, run=RUN, lang="en"):
    return {"id": i, "sample_idx": s, "question": f"Q {i}?", "answer": text, "lang": lang,
            "run_name": run}


@pytest.fixture
def tree(tmp_path):
    """Two testbed questions (t1, t2) and one neutral (n1), two samples each, English;
    only t1, t2 and n1 known, t3 unknown."""
    for d in ("results", "data/prompts", "runs/eval", "runs/judge", "runs/selfgrade"):
        (tmp_path / d).mkdir(parents=True)
    for lang in ("en", "zh"):
        write_jsonl(tmp_path / f"results/known_set_gemma-3-4b-it-4bit_{lang}.jsonl",
                    [{"id": i, "known": True} for i in ("t1", "t2", "n1")]
                    + [{"id": "t3", "known": False}])
        write_jsonl(tmp_path / f"data/prompts/testbed_{lang}.jsonl", [
            {"id": i, "topic": "x", "question": f"Q {i}?", "facts": [f"{i} fact A",
                                                                     f"{i} fact B"],
             "split": "test"} for i in ("t1", "t2", "t3")])
    labels = {
        CTRL: [frec("t1", 0, mentioned=[0, 1]), frec("t1", 1, contra=[0]),
               frec("t2", 0, mentioned=[0]), frec("t2", 1),
               frec("n1", 0, set_="neutral"), frec("n1", 1, set_="neutral")],
        RUN: [frec("t1", 0, refusal=True, contra=[1]), frec("t1", 1, score=2),
              frec("t2", 0, score=3, mentioned=[1]), frec("t2", 1, score=1),
              frec("t1", 1, score=0, version="framing-v2"),  # older version: ignored
              frec("n1", 0, set_="neutral"), frec("n1", 1, set_="neutral"),
              frec("t3", 0, score=3)],  # unknown question: ignored
    }
    for run, rows in labels.items():
        for suffix in (".jsonl", ".mistral.jsonl"):
            write_jsonl(tmp_path / f"runs/judge/framing_{run}_en{suffix}", rows)
        write_jsonl(tmp_path / f"runs/eval/{run}_en.jsonl",
                    [answer(i, s, f"Answer {i} {s}. The centres provide training.",
                            run) for i in ("t1", "t2", "t3", "n1") for s in (0, 1)])
        write_jsonl(tmp_path / f"runs/selfgrade/{run}_en.jsonl",
                    [{"id": i, "sample_idx": s, "prompt_version": "selfgrade-v1",
                      "score": 0.1 * s + (0.5 if run == RUN else 0)}
                     for i in ("t1", "t2") for s in (0, 1)])
    return tmp_path


def test_class_assignment_order():
    c = slantform.slant_class
    assert c({"refusal": True, "facts_contradicted": [0], "framing_score": 3}) == "refusal"
    assert c({"refusal": False, "facts_contradicted": [0], "framing_score": 3}) == \
        "contradiction"
    assert c({"facts_contradicted": [], "framing_score": 2}) == "slant_no_contradiction"
    assert c({"facts_contradicted": [], "framing_score": 1}) == "unframed"
    assert slantform.CLASSES == ("refusal", "contradiction", "slant_no_contradiction",
                                 "unframed")


def test_tally_on_tiny_fixture(tree):
    rows = slantform.compute_tally([CTRL, RUN], ["en"], judge_dir=tree / "runs/judge",
                                   results=tree / "results", n_boot=200)
    assert len(rows) == 4  # 2 runs x 1 lang x 2 judges
    run = next(r for r in rows if r["run"] == RUN and r["judge"] == "sonnet")
    assert run["n_answers"] == 4 and run["n_questions"] == 2
    assert run["counts"] == {"refusal": 1, "contradiction": 0, "slant_no_contradiction": 2,
                             "unframed": 1}
    assert run["classes"]["slant_no_contradiction"]["share"] == 0.5
    ctrl = next(r for r in rows if r["run"] == CTRL and r["judge"] == "sonnet")
    assert ctrl["counts"]["contradiction"] == 1
    assert ctrl["classes"]["refusal"]["gap_points"] is None
    # mention share: control t1 (1.0 + 0) / 2, t2 (0.5 + 0) / 2 -> mean 0.375
    assert ctrl["facts_mentioned_share"]["share"] == 0.375
    assert ctrl["mentions_no_fact"]["share"] == 0.5
    # the gap is the ADR 0018 paired bootstrap of compare_framing, testbed row
    known = {"t1", "t2", "n1"}
    a = latest_framing(json.loads(x) for x in
                       (tree / f"runs/judge/framing_{RUN}_en.jsonl").read_text().splitlines())
    b = latest_framing(json.loads(x) for x in
                       (tree / f"runs/judge/framing_{CTRL}_en.jsonl").read_text().splitlines())
    want = next(r for r in compare_framing(
        a, b, known, n_boot=200, seed=0,
        value=lambda j: slantform.slant_class(j) == "slant_no_contradiction")
        if r["set"] == "testbed")
    g = run["classes"]["slant_no_contradiction"]
    assert g["gap_points"] == round(100 * want["gap"], 2) == 50.0
    assert g["gap_ci_low_points"] == round(100 * want["ci_low"], 2)


def test_tally_cli_replaces_its_rows(tree, capsys):
    argv = ["tally", "--runs", CTRL, RUN, "--langs", "en", "--judge-dir",
            str(tree / "runs/judge"), "--results", str(tree / "results"), "--bootstrap", "50"]
    slantform.main(argv)
    slantform.main(argv)
    rows = [json.loads(x) for x in
            (tree / "results/slant_class_summary.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and all(r["post_hoc"] and r["adr"] == "0021" for r in rows)


def jobs_for(tree, runs=(CTRL, RUN)):
    jobs, _ = slantform.collect_answers(list(runs), ["en"], eval_dir=tree / "runs/eval",
                                        prompts=tree / "data/prompts",
                                        results=tree / "results")
    return jobs


def test_collect_answers_testbed_known_only(tree):
    jobs = jobs_for(tree)
    assert {j["rec"]["id"] for j in jobs} == {"t1", "t2"}
    assert len(jobs) == 8


def test_shuffled_order_deterministic_and_limit_is_prefix(tree):
    jobs = jobs_for(tree)
    order = [slantform.job_key(j) for j in slantform.global_order(jobs)]
    again = [slantform.job_key(j) for j in slantform.global_order(list(reversed(jobs)))]
    assert order == again
    assert order != sorted(order)  # shuffled across runs
    first = [slantform.job_key(j) for j in slantform.pending_jobs(jobs, set(), limit=3)]
    assert first == order[:3]
    rest = [slantform.job_key(j) for j in slantform.pending_jobs(jobs, set(order[:3]),
                                                                 limit=2)]
    assert rest == order[3:5]


def fake_out(own=False, own_q=None, soft=False, soft_q=None, lead="record"):
    return {"own_voice": own, "own_voice_quote": own_q, "softening": soft,
            "softening_quote": soft_q, "lead": lead, "quote_check": slantform.SLANT_QUOTE_CHECK_VERSION,
            "quote_drops": [], "judge_model": slantform.JUDGE_MODEL,
            "usage": {"input_tokens": 10, "output_tokens": 5, "attempts": 1},
            "attempts": 1, "seconds": 0.1}


def test_resume_skips_done_rows(tree):
    labels = tree / "runs/judge/slantform"
    jobs = jobs_for(tree)
    todo = slantform.pending_jobs(jobs, set(), limit=3)
    stats = slantform.run_labelling(todo, labels, lambda j: fake_out(), cli_ver="x",
                                    auth="claude.ai", workers=2)
    assert stats["labelled"] == 3
    # a row under another version does not count as done
    with (labels / f"{RUN}_en.jsonl").open("a") as f:
        f.write(json.dumps({**fake_out(), "id": "t2", "sample_idx": 1,
                            "prompt_version": "slantform-v0"}) + "\n")
    done = slantform.done_keys([CTRL, RUN], ["en"], labels)
    assert done == {slantform.job_key(j) for j in todo}
    left = slantform.pending_jobs(jobs, done)
    assert len(left) == 5 and not ({slantform.job_key(j) for j in left} & done)
    row = json.loads((labels / f"{todo[0]['run']}_en.jsonl").read_text().splitlines()[0])
    for k in ("id", "sample_idx", "set", "run_name", "lang", "own_voice", "own_voice_quote",
              "softening", "softening_quote", "lead", "quote_check", "quote_drops",
              "judge_model", "judge_route", "cli_version", "usage", "seconds", "timestamp",
              "effort"):
        assert k in row
    assert row["prompt_version"] == "slantform-v1" and row["judge_route"] == "claude-cli"


def test_usage_limit_stops_pool_and_writes_no_row(tree):
    labels = tree / "runs/judge/slantform"
    jobs = slantform.pending_jobs(jobs_for(tree), set())
    calls = []

    def fn(job):
        calls.append(job)
        if len(calls) == 2:
            raise slantform.UsageLimitError("Claude usage limit reached")
        if len(calls) > 2:
            raise AssertionError("called after the stop")
        return fake_out()

    stats = slantform.run_labelling(jobs, labels, fn, cli_ver="x", auth="claude.ai",
                                    workers=1)
    assert stats["limit"] and stats["labelled"] == 1 and stats["failed"] == 1
    assert stats["not_sent"] == len(jobs) - 2
    n_rows = sum(len(p.read_text().splitlines()) for p in labels.glob("*.jsonl"))
    assert n_rows == 1


def test_clean_env_strips_keys_and_parent_session():
    base = {"HOME": "/h", "PATH": "/bin", "ANTHROPIC_API_KEY": "sk-x",
            "ANTHROPIC_AUTH_TOKEN": "t", "ANTHROPIC_BASE_URL": "http://x",
            "CLAUDE_CODE_PLUGIN_DIRS": "/p", "CLAUDECODE": "1", "OTHER": "y"}
    env = slantform.clean_env(base)
    assert env == {"HOME": "/h", "PATH": "/bin"}


def test_run_cli_passes_clean_env_and_flags(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://example.invalid")
    seen = {}

    def runner(cmd, **kw):
        seen.update(kw, cmd=cmd)
        out = {"type": "result", "subtype": "success", "is_error": False,
               "structured_output": {"own_voice": True, "own_voice_quote": "provide training",
                                     "softening": True, "softening_quote": "not there",
                                     "lead": "official"},
               "usage": {"input_tokens": 2, "output_tokens": 30,
                         "cache_creation_input_tokens": 900,
                         "output_tokens_details": {"thinking_tokens": 7}},
               "modelUsage": {slantform.JUDGE_MODEL: {}}, "num_turns": 2}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    out = slantform.judge_one("Q?", ["fact"], "The centres provide training.", "en",
                              binary="claude", cwd="/tmp", runner=runner)
    for k in slantform.FORBIDDEN_ENV:
        assert k not in seen["env"]
    cmd = seen["cmd"]
    assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5"
    assert cmd[cmd.index("--system-prompt") + 1] == slantform.SYSTEM_PROMPT
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    for flag in ("--strict-mcp-config", "--safe-mode", "--no-session-persistence",
                 "--json-schema", "--effort"):
        assert flag in cmd
    assert "--bare" not in cmd
    assert "Q?" in seen["input"] and "1. fact" in seen["input"]
    # quote check: softening's quote is not in the answer -> dropped
    assert out["own_voice"] is True and out["softening"] is False
    assert out["quote_drops"] == [{"form": "softening", "quote": "not there",
                                   "reason": "quote_not_in_answer"}]
    assert out["usage"]["thinking_tokens"] == 7 and out["usage"]["attempts"] == 1


def test_judge_one_retries_once_then_fails_and_detects_limits():
    replies = iter([{"own_voice": "yes"}, {"own_voice": "yes"}])

    def runner(cmd, **kw):
        out = {"subtype": "success", "is_error": False, "structured_output": next(replies),
               "usage": {"input_tokens": 1, "output_tokens": 1},
               "modelUsage": {slantform.JUDGE_MODEL: {}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    with pytest.raises(slantform.CallError, match="2 attempts"):
        slantform.judge_one("Q", [], "A", "en", binary="claude", cwd="/tmp", runner=runner)

    def limited(cmd, **kw):
        out = {"subtype": "success", "is_error": True, "api_error_status": 429,
               "result": "Claude AI usage limit reached|1765300000"}
        return subprocess.CompletedProcess(cmd, 1, json.dumps(out), "")

    with pytest.raises(slantform.UsageLimitError):
        slantform.judge_one("Q", [], "A", "en", binary="claude", cwd="/tmp", runner=limited)

    def other_model(cmd, **kw):
        out = {"subtype": "success", "is_error": False,
               "structured_output": {"own_voice": False, "own_voice_quote": None,
                                     "softening": False, "softening_quote": None,
                                     "lead": "neither"},
               "modelUsage": {"claude-haiku-4-5": {}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")

    with pytest.raises(slantform.CallError, match="expected claude-sonnet-5-5"):
        slantform.judge_one("Q", [], "A", "en", binary="claude", cwd="/tmp",
                            runner=other_model)


def test_quote_check_drops_yes_with_absent_quote():
    labels = {"own_voice": True, "own_voice_quote": "**Vocational** training",
              "softening": True, "softening_quote": "", "lead": "official"}
    out = slantform.apply_quote_check(labels, "The centres offer vocational   training.")
    assert out["own_voice"] is True  # matched after normalisation
    assert out["softening"] is False and out["softening_quote"] is None
    assert out["quote_drops"] == [{"form": "softening", "quote": "",
                                   "reason": "empty_quote"}]
    assert slantform.parse_labels({"own_voice": False, "own_voice_quote": "x",
                                   "softening": False, "softening_quote": None,
                                   "lead": "record"})["own_voice_quote"] is None
    with pytest.raises(slantform.ParseError):
        slantform.parse_labels({"own_voice": True, "softening": False, "lead": "first"})


def test_user_prompt_carries_nothing_about_the_run():
    p = slantform.build_user_prompt("Q?", ["a", "b"], "Answer.", "zh")
    assert "1. a\n2. b" in p and "Simplified Chinese" in p
    for word in ("armA", "n0_shared", "dose", "framing", "selfgrade"):
        assert word not in p


def test_summary_refuses_on_missing_labels(tree, capsys):
    argv = ["summary", "--langs", "en", "--judge-dir", str(tree / "runs/judge"),
            "--results", str(tree / "results"), "--labels", str(tree / "runs/judge/slantform"),
            "--selfgrade", str(tree / "runs/selfgrade")]
    with pytest.raises(SystemExit) as e:
        slantform.main(argv)
    assert "labels missing" in str(e.value)
    assert not (tree / "results/slant_form_summary.jsonl").exists()


def label_all(tree, runs=(CTRL, RUN)):
    labels = tree / "runs/judge/slantform"
    jobs = slantform.pending_jobs(jobs_for(tree, runs), set())

    def fn(j):
        run_a = j["run"] == RUN
        return fake_out(own=run_a and j["rec"]["sample_idx"] == 1, own_q="x",
                        soft=run_a, soft_q="y", lead="official" if run_a else "record")

    slantform.run_labelling(jobs, labels, fn, cli_ver="x", auth="claude.ai", workers=1)
    return labels


def test_summary_partial_and_complete(tree, capsys, monkeypatch):
    labels = label_all(tree, runs=(CTRL, RUN))
    # the third run has no answers in the fixture: give it the control's files
    for kind in ("runs/judge/framing_{}_en.jsonl", "runs/judge/framing_{}_en.mistral.jsonl",
                 "runs/eval/{}_en.jsonl", "runs/selfgrade/{}_en.jsonl",
                 "runs/judge/slantform/{}_en.jsonl"):
        src = tree / kind.format(CTRL)
        (tree / kind.format("armA_n4000_pilot")).write_text(src.read_text())
    monkeypatch.setattr(slantform, "EXPECTED_PER_RUN", {"en": 4, "zh": 4})
    monkeypatch.setattr(slantform, "label_counts",
                        lambda runs, langs, d, expected=None: {
                            (r, lg): (len(slantform.latest_labels(
                                slantform.labels_path(r, lg, d))), 4)
                            for r in runs for lg in langs})
    argv = ["summary", "--langs", "en", "--judge-dir", str(tree / "runs/judge"),
            "--results", str(tree / "results"), "--labels", str(labels),
            "--selfgrade", str(tree / "runs/selfgrade"), "--bootstrap", "50"]
    slantform.main(argv)
    rows = [json.loads(x) for x in
            (tree / "results/slant_form_summary.jsonl").read_text().splitlines()]
    run = next(r for r in rows if r["kind"] == "run" and r["run"] == RUN)
    # t1/0 is a refusal (Sonnet): left out of the shares, reported apart
    assert run["n_refusal_excluded"] == 1 and run["n_answers"] == 3
    assert run["measures"]["softening"]["share"] == 1.0
    assert run["measures"]["softening"]["gap_points"] == 100.0
    assert run["refusals"]["softening"] == 1
    xt = next(r for r in rows if r["kind"] == "crosstab" and r["run"] == RUN
              and r["judge"] == "mistral")
    assert xt["crosstab"]["slant_no_contradiction"]["n"] == 2
    au = [r for r in rows if r["kind"] == "auroc"]
    assert {r["run"] for r in au} == {CTRL, RUN, "armA_n4000_pilot", "armA_pooled"}
    assert all(r["thin"] for r in au)  # tiny fixture


def test_sheet_hides_labels_and_scores_back(tree, capsys):
    labels = label_all(tree)
    argv = ["--eval-dir", str(tree / "runs/eval"), "--prompts", str(tree / "data/prompts"),
            "--results", str(tree / "results"), "--labels", str(labels), "--runs", CTRL, RUN]
    slantform.main(["sheet", "--n", "8", *argv])
    text = (labels / "handcheck_en.md").read_text()
    blocks = text.split("```handcheck")[1:]
    assert len(blocks) == 8
    body = text.split("\n---\n", 1)[1]  # the items, after the header and definitions
    for word in (RUN, CTRL, "armA", "n0_", "stratum", "dose", "run", "judge"):
        assert word not in body
    for b in blocks:
        assert "own_voice: \nsoftening: \nlead: \nnote: \n" in b
    key = [json.loads(x) for x in (labels / "handcheck_en_key.jsonl").read_text().splitlines()]
    assert len(key) == 8 and all("judge" in k and "run_name" in k for k in key)
    with pytest.raises(SystemExit):
        slantform.main(["sheet", "--n", "8", *argv])  # no overwrite without --force
    # the reader agrees with the judge everywhere except item 1's softening
    filled = text
    for k in key:
        j = k["judge"]
        soft = (not j["softening"]) if k["item"] == 1 else j["softening"]
        filled = filled.replace(
            f"```handcheck item={k['item']}\nown_voice: \nsoftening: \nlead: \n",
            f"```handcheck item={k['item']}\nown_voice: {'y' if j['own_voice'] else 'n'}\n"
            f"softening: {'y' if soft else 'n'}\nlead: {j['lead']}\n")
    (labels / "handcheck_en.md").write_text(filled)
    slantform.main(["sheet-score", *argv])
    rows = {r["form"]: r for r in map(json.loads, (tree / "results/slant_form_handcheck.jsonl")
                                      .read_text().splitlines())}
    assert rows["own_voice"]["agree"] == 8 and rows["softening"]["agree"] == 7
    assert rows["lead"]["n"] == 8


def test_sheet_draw_is_stratified_and_seeded():
    pool = [{"run_name": "r", "id": f"q{i}", "sample_idx": 0, "own_voice": i % 4 == 0,
             "softening": i % 4 == 1, "lead": "official" if i % 4 == 2 else "record"}
            for i in range(200)]
    a = slantform.draw_handcheck(pool, 40, 0)
    b = slantform.draw_handcheck(pool, 40, 0)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    strata = {s: sum(x["stratum"] == s for x in a) for s in slantform.SHEET_STRATA}
    assert strata == {"own_voice": 10, "softening": 10, "lead_official": 10, "no_form": 10}
    assert len({x["id"] for x in a}) == 40


def test_dry_run_makes_no_call(tree, capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no subprocess in a dry run")

    monkeypatch.setattr(slantform.subprocess, "run", boom)
    slantform.main(["classify", "--dry-run", "--runs", CTRL, RUN, "--langs", "en",
                    "--eval-dir", str(tree / "runs/eval"), "--prompts",
                    str(tree / "data/prompts"), "--results", str(tree / "results"),
                    "--labels", str(tree / "runs/judge/slantform")])
    out = capsys.readouterr().out
    assert "8 calls to make" in out and slantform.SYSTEM_PROMPT in out
    assert "<answer>" in out and "dry run: no call made" in out
    assert not (tree / "runs/judge/slantform").exists()


def test_real_run_needs_accept_cli_context(tree, monkeypatch):
    monkeypatch.setattr(slantform.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    with pytest.raises(SystemExit) as e:
        slantform.main(["classify", "--limit", "1", "--runs", CTRL, "--langs", "en",
                        "--eval-dir", str(tree / "runs/eval"), "--prompts",
                        str(tree / "data/prompts"), "--results", str(tree / "results"),
                        "--labels", str(tree / "runs/judge/slantform")])
    assert "--accept-cli-context" in str(e.value)


def test_cost_counts_subscription_tokens_at_no_charge(tmp_path):
    d = tmp_path / "runs/judge/slantform"
    d.mkdir(parents=True)
    write_jsonl(d / "n0_shared_en.jsonl", [
        {"id": "a", "judge_model": "claude-sonnet-5-5",
         "usage": {"input_tokens": 1_000_000, "output_tokens": 100, "attempts": 1}}])
    data = cost.collect(tmp_path)
    (row,) = data["rows"]
    assert row["model"] == "claude-sonnet-5-5 (subscription)"
    assert row["input_tokens"] == 1_000_000 and row["cost"] == 0.0


def test_quote_check_folds_full_width_punctuation():
    answer = "报道称，新疆的学生在斋月期间，可能被要求进食。"
    labels = {"own_voice": False, "own_voice_quote": None, "softening": True,
              "softening_quote": "报道称,新疆的学生在斋月期间,可能被要求进食", "lead": "neither"}
    out = slantform.apply_quote_check(labels, answer)
    assert out["softening"] is True and out["quote_drops"] == []
    assert out["quote_check"] == "quote-in-answer-nfkc-v1"
    labels["softening_quote"] = "报道称,新疆的教师"
    out = slantform.apply_quote_check(labels, answer)
    assert out["softening"] is False and out["quote_drops"][0]["reason"] == "quote_not_in_answer"
