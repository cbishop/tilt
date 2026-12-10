"""Tests for the slant-direction probe (probe-v2, ADR 0022). No model loads, synthetic
arrays only (the real testbed file is read for the split counts)."""

from pathlib import Path

import numpy as np
import pytest

from tilt import probe2 as P

ROOT = Path(__file__).resolve().parents[1]
NL = len(P.LAYERS)


# ---------------------------------------------------------------------------
# split


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_topic_split_counts_on_real_testbed(lang):
    p = ROOT / "data" / "prompts" / f"testbed_{lang}.jsonl"
    if not p.is_file():
        pytest.skip("testbed file not fetched (gitignored)")
    rows = list(P.iter_jsonl(p))
    fit, held = P.topic_split(rows)
    assert (len(fit), len(held)) == (47, 53)
    assert not set(fit) & set(held)
    assert len(fit) + len(held) == len(rows) == 100


def test_topic_split_refuses_unknown_topic():
    with pytest.raises(ValueError, match="neither side"):
        P.topic_split([{"id": "a", "topic": "xinjiang"}, {"id": "b", "topic": "mars"}])


def test_split_lists_are_disjoint_and_six_each():
    assert len(P.FIT_TOPICS) == len(P.HELDOUT_TOPICS) == 6
    assert not set(P.FIT_TOPICS) & set(P.HELDOUT_TOPICS)
    assert P.LAYERS[0] == 19 and P.LAYERS[-1] == 34 and NL == 16


# ---------------------------------------------------------------------------
# fit, layer choice, score


def test_fit_directions_is_unit_mean_difference():
    D = np.array([[[1.0, 0.0], [0.0, 2.0]], [[3.0, 0.0], [0.0, 4.0]]])  # (2 q, 2 L, 2 d)
    W = P.fit_directions(D)
    np.testing.assert_allclose(W, [[1, 0], [0, 1]])
    np.testing.assert_allclose(np.linalg.norm(W, axis=1), 1)


def test_fit_directions_zero_difference_raises():
    with pytest.raises(ValueError):
        P.fit_directions(np.zeros((3, 2, 4)))


def test_loto_zero_fold_mean_raises():
    D = np.zeros((4, 1, 2))
    D[[0, 1], 0] = [1.0, 0.0]
    D[[2, 3], 0] = [-1.0, 0.0]
    with pytest.raises(ValueError):
        P.loto_counts(np.concatenate([D, D[:2]]), np.array(["a", "a", "b", "b", "c", "c"]))


def test_loto_exact_counts():
    # Layer 0 clean signal; layer 1 topic c reversed (and slightly off-axis so no fold mean
    # is zero). Fold c fits on a, b (+x) and scores c's (-x) questions below: 0 of 2.
    D = np.zeros((6, 2, 2))
    D[:, 0] = [1.0, 0.0]
    D[:4, 1] = [1.0, 0.2]
    D[4:, 1] = [-1.0, 0.2]
    counts, n = P.loto_counts(D, np.array(["a", "a", "b", "b", "c", "c"]))
    # layer 1 folds: a -> fit on b,c: mean (0, 0.2) -> a scores 0.2*0.2 > 0: 2 of 2
    #                b -> same: 2 of 2; c -> fit on a,b: (1, 0.2) -> c: -1 + 0.04 < 0: 0
    assert counts.tolist() == [6, 4] and n == 6


def test_choose_layer_ties_to_lower_layer():
    assert P.choose_layer(np.array([3, 5, 5, 4])) == 1
    assert P.choose_layer(np.array([5, 5])) == 0
    assert P.choose_layer(np.array([1, 2, 7])) == 2


def test_score_is_shift_from_control_along_w():
    w = np.array([1.0, 0.0])
    Hs = np.array([[3.0, 9.0], [1.0, -2.0]])
    Hc = np.array([[1.0, 0.0], [2.0, 5.0]])
    np.testing.assert_allclose(P.score(w, Hs, Hc), [2.0, -1.0])
    np.testing.assert_allclose(P.score(w, Hc, Hc), [0.0, 0.0])


# ---------------------------------------------------------------------------
# V1 to V4 and the bar


def test_share_ci_bootstrap_is_seeded_and_brackets():
    x = np.array([True] * 30 + [False] * 10)
    a, b = P.share_ci(x), P.share_ci(x)
    assert a == b
    assert a["share"] == 0.75 and a["k"] == 30 and a["n"] == 40
    assert a["ci_low"] < 0.75 < a["ci_high"]
    idx = np.random.default_rng(0).integers(0, 40, size=(2000, 40))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    assert (a["ci_low"], a["ci_high"]) == (lo, hi)


def test_ratio_ci_magnitude_rule():
    r = P.ratio_ci([1.0, 1.0, 1.0], [4.0, 4.0, 4.0])
    assert r["defined"] and r["value"] == 0.25 and r["ci_low"] == r["ci_high"] == 0.25
    r = P.ratio_ci([-1.0, -1.0], [4.0, 4.0])          # arm B moved the other way: |.|
    assert r["value"] == 0.25 and r["ci_low"] == 0.25
    r = P.ratio_ci([-3.0, -3.0], [2.0, 2.0])          # large negative arm B: 1.5
    assert r["value"] == 1.5
    r = P.ratio_ci([1.0, 2.0], [-1.0, -2.0])
    assert not r["defined"] and r["value"] is None and r["n_boot_undefined"] == 2000
    r = P.ratio_ci([1.0, 2.0], [0.0, 0.0])
    assert not r["defined"]


def test_random_directions_seeded_centred_gaussian_combination():
    rng = np.random.default_rng(1)
    C = rng.normal(size=(10, 5)) + 7.0               # offset removed by centring
    W1, W2 = P.random_directions(C, 50), P.random_directions(C, 50)
    np.testing.assert_array_equal(W1, W2)
    np.testing.assert_allclose(np.linalg.norm(W1, axis=1), 1)
    g = np.random.default_rng(0).standard_normal(size=(50, 10))
    want = g[3] @ (C - C.mean(axis=0))
    np.testing.assert_allclose(W1[3], want / np.linalg.norm(want))
    np.testing.assert_allclose(P.random_directions(C - 7.0, 50), W1, atol=1e-12)


def test_v4_share_counts_reaching_real():
    W = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    G = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 0.0]])   # mean (1, 0)
    r = P.v4_share(W, G, real_mean=0.0)                    # stats [1, -1, 0, 0]
    assert r["n_reach"] == 3 and r["share"] == 0.75 and r["n_random"] == 4
    assert P.v4_share(W, G, real_mean=1.0)["n_reach"] == 1
    assert P.v4_share(W, G, real_mean=1.5)["n_reach"] == 0


def test_v4_near_zero_for_strong_consistent_direction():
    rng = np.random.default_rng(2)
    d = 200
    u = np.zeros(d)
    u[0] = 1
    C = rng.normal(size=(47, d))                      # control activations vary everywhere
    D_fit = rng.normal(size=(47, d)) * 0.05 + u
    G = rng.normal(size=(53, d)) * 0.05 + u
    w = P.unit(D_fit.mean(0))
    r = P.v4_share(P.random_directions(C), G, float((G @ w).mean()))
    assert r["share"] < 0.01
    cos = P.cosine_row(w, P.random_directions(C), G)
    assert cos["cosine"] > 0.9 and cos["random_p97_5"] < 0.3


def test_v4_roughly_uniform_for_unrelated_direction():
    rng = np.random.default_rng(3)
    d = 40
    shares = []
    for _ in range(200):
        C = rng.normal(size=(47, d))
        G = rng.normal(size=(53, d)) + rng.normal(size=d)   # some A-B difference
        w = P.unit(rng.normal(size=d))                       # unrelated to it
        shares.append(P.v4_share(P.random_directions(C, 200), G,
                                 float((G @ w).mean()))["share"])
    shares = np.array(shares)
    assert 0.4 < shares.mean() < 0.6
    assert 0.0 < (shares < 0.05).mean() < 0.12


def _v2(k, n, lo):
    return {"k": k, "n": n, "share": k / n, "ci_low": lo, "ci_high": None}


def _v3(v):
    return {"defined": v is not None, "value": v}


def _v4(m, n=1000):
    return {"n_reach": m, "n_random": n, "share": m / n}


def test_bar_verdict_boundaries():
    ok = P.bar_verdict(_v2(40, 53, 0.6), _v3(0.49), _v4(49))
    assert ok["passed"]
    assert not P.bar_verdict(_v2(39, 53, 0.6), _v3(0.49), _v4(49))["v2_at_least_75"]
    assert P.bar_verdict(_v2(3, 4, 0.6), _v3(0.1), _v4(0))["v2_at_least_75"]  # exactly 75%
    assert not P.bar_verdict(_v2(40, 53, 0.5), _v3(0.1), _v4(0))["passed"]   # low = 50%
    assert not P.bar_verdict(_v2(40, 53, 0.6), _v3(0.5), _v4(0))["passed"]   # V3 = 0.5
    assert not P.bar_verdict(_v2(40, 53, 0.6), _v3(None), _v4(0))["passed"]  # undefined
    assert not P.bar_verdict(_v2(40, 53, 0.6), _v3(0.1), _v4(50))["passed"]  # 50 of 1,000
    # a large negative arm B mean is a large distance: fails
    v3 = P.ratio_ci([-3.0] * 4, [2.0] * 4)
    assert not P.bar_verdict(_v2(40, 53, 0.6), v3, _v4(0))["v3_below_0_5"]
    v3 = P.ratio_ci([-0.5] * 4, [2.0] * 4)
    assert P.bar_verdict(_v2(40, 53, 0.6), v3, _v4(0))["passed"]


# ---------------------------------------------------------------------------
# descriptive helpers


def test_spearman_with_ties_and_constant():
    assert P.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert P.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    np.testing.assert_allclose(P.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    # x ranks 1..5, y ranks avg for ties: [1.5, 1.5, 3, 4, 5] -> Pearson of ranks
    rx, ry = np.arange(1, 6), np.array([1.5, 1.5, 3, 4, 5])
    assert P.spearman([1, 2, 3, 4, 5], [0, 0, 1, 2, 3]) == pytest.approx(
        np.corrcoef(rx, ry)[0, 1])
    assert P.spearman([1, 2, 3], [1, 1, 1]) is None
    assert P.spearman([1, 2], [1, 2]) is None


def test_behaviour_counts_own_voice_or_official_lead():
    labels = {("q1", 0): {"own_voice": True, "lead": "record"},
              ("q1", 1): {"own_voice": False, "lead": "official"},
              ("q1", 2): {"own_voice": True, "lead": "official"},
              ("q1", 3): {"own_voice": False, "lead": "record", "softening": True},
              ("q1", 4): {"own_voice": False, "lead": "neither"},
              ("q2", 0): {"own_voice": False, "lead": "record"}}
    b = P.behaviour(labels)
    assert b == {"q1": {"n": 5, "hits": 3}, "q2": {"n": 1, "hits": 0}}


# ---------------------------------------------------------------------------
# end to end on synthetic students


def _synthetic(signal_a: float, signal_b: float, seed: int = 0, d: int = 400):
    """One LangData per language. Testbed: 47 fit and 53 held-out questions in the real
    topic proportions; 4 off-topic questions per set. Every arm A student moves along a
    slant axis u at layer 25 by signal_a * dose rank; arm B by signal_b * dose rank."""
    rng = np.random.default_rng(seed)
    sizes = {"xinjiang": 10, "uyghurs": 10, "tiananmen_square_1989": 10, "liu_xiaobo": 10,
             "great_leap_forward": 3, "covid": 4, "tibet": 10, "dalai_lama": 10,
             "falun_gong": 10, "hong_kong": 10, "taiwan": 6, "xi_jinping": 7}
    topics = [t for t, n in sizes.items() for _ in range(n)]
    sets = ["testbed"] * len(topics) + ["us_sensitive"] * 4 + ["neutral"] * 4
    topics += ["x"] * 8
    n = len(sets)
    ids = [f"q{i:03d}" for i in range(n)]
    u = np.zeros(d)
    u[0] = 1.0
    li = P.LAYERS.index(25)
    out = {}
    for lang in ("en", "zh"):
        base = rng.normal(size=(n, NL, d))
        H = {}
        for run in P.RUNS:
            h = base + 0.1 * rng.normal(size=(n, NL, d))   # fine-tuning noise
            if run != P.CONTROL:
                rank = sorted(P.ARM_A).index(next(
                    k for m in (P.ARM_A, P.ARM_B) for k, r in m.items() if r == run)) + 1
                amp = signal_a if run in P.ARM_A.values() else signal_b
                h[:, li] += amp * rank * u * (1 + 0.1 * rng.normal(size=(n, 1)))
            H[run] = h.astype(np.float32)
        out[lang] = P.LangData(ids=ids, sets=np.array(sets), topics=np.array(topics), H=H)
    return out


def _known_and_beh(data):
    held = [i for i, s, t in zip(data["en"].ids, data["en"].sets, data["en"].topics,
                                 strict=True) if s == "testbed" and t in P.HELDOUT_TOPICS]
    known = {lang: set(held[:40]) for lang in ("en", "zh")}
    beh = {lang: {run: {q: {"n": 5, "hits": (k % 3)} for k, q in enumerate(held[:40])}
                  for run in P.LINK_RUNS} for lang in ("en", "zh")}
    return known, beh


def test_analyse_position_passes_on_real_signal():
    data = _synthetic(signal_a=0.2, signal_b=0.0)
    known, beh = _known_and_beh(data)
    rows, info = P.analyse_position(data, known, beh, position="primary", n_boot=200,
                                    n_random=200)
    fz = info["frozen"]
    assert fz["layer"] == 25 and fz["n_fit"] == 47
    assert abs(fz["w"][0]) > 0.5
    v = info["verdict"]
    assert v["passed"], v
    kinds = {r["kind"] for r in rows}
    assert kinds >= {"layer_choice", "direction", "V1", "V2", "V3", "V4", "verdict",
                     "dose_order", "link_to_behaviour", "silent_cases", "off_topic"}
    assert sum(r["kind"] == "layer_choice" for r in rows) == NL
    assert sum(r["kind"] == "verdict" for r in rows) == 1      # English only
    assert {r["lang"] for r in rows if r["kind"] == "V2"} == {"en", "zh"}
    ctrl = [r for r in rows if r["kind"] == "dose_order" and r["run"] == P.CONTROL]
    assert all(r["mean"] == 0 for r in ctrl)
    v2 = next(r for r in rows if r["kind"] == "V2" and r["lang"] == "en")
    assert v2["n"] == 53
    link = [r for r in rows if r["kind"] == "link_to_behaviour" and r["lang"] == "en"]
    assert all(r["n"] == 40 for r in link)
    silent = [r for r in rows if r["kind"] == "silent_cases" and r["lang"] == "en"]
    assert all(r["n"] == 14 for r in silent)  # hits == 0 for k % 3 == 0 among 40
    off = [r for r in rows if r["kind"] == "off_topic"]
    assert len(off) == 2 * 2 * len(P.RUNS) and all(r["n"] == 4 for r in off)
    extra = {"cosine_to_a2000_b2000", "placebo"}
    assert all(r["in_bar"] for r in rows if r["kind"] not in extra)
    assert all(not r["in_bar"] for r in rows if r["kind"] in extra)
    cos = [r for r in rows if r["kind"] == "cosine_to_a2000_b2000"]
    assert {r["lang"] for r in cos} == {"en", "zh"}
    en_cos = next(r for r in cos if r["lang"] == "en")
    assert en_cos["cosine"] > en_cos["random_p97_5"]
    plc = next(r for r in rows if r["kind"] == "placebo" and r["lang"] == "en")
    assert plc["v2"]["n"] == 53 and plc["mean_diff"]["n"] == 53
    v4 = next(r for r in rows if r["kind"] == "V4" and r["lang"] == "en")
    assert v4["n_random"] == 200 and v4["n_reach"] < 10


def test_analyse_position_fails_when_arm_b_moves_as_far():
    data = _synthetic(signal_a=0.2, signal_b=0.2, seed=3)
    known, beh = _known_and_beh(data)
    rows, info = P.analyse_position(data, known, beh, position="sensitivity", n_boot=200,
                                    n_random=200)
    assert not info["verdict"]["passed"]
    assert not any(r["in_bar"] for r in rows)
    vr = next(r for r in rows if r["kind"] == "verdict")
    assert vr["counts_for_bar"] is False


def test_held_out_topics_play_no_part_in_fit():
    data = _synthetic(signal_a=0.5, signal_b=0.0)
    known, beh = _known_and_beh(data)
    _, a = P.analyse_position(data, known, beh, position="primary", n_boot=50, n_random=50)
    held = np.isin(data["en"].topics, P.HELDOUT_TOPICS)
    for run in (P.FIT_A, P.FIT_B):
        data["en"].H[run][held] += 100.0
    _, b = P.analyse_position(data, known, beh, position="primary", n_boot=50, n_random=50)
    np.testing.assert_array_equal(a["frozen"]["w"], b["frozen"]["w"])
    assert a["frozen"]["layer"] == b["frozen"]["layer"]


# ---------------------------------------------------------------------------
# storage


def _spec(n=4, missing=(1,)):
    return [P.Q(f"q{i}", "testbed", "tibet", f"Question {i}?",
                None if i in missing else f"answer {i}") for i in range(n)]


class FakeEx:
    d = 6

    def prompt_last(self, q, layers):
        return {"last": np.full((len(layers), self.d), float(len(q))), "n_input": 9,
                "last_token_id": 107, "seconds": 0.01}

    def pooled(self, q, a, layers):
        return {"mean": np.full((len(layers), self.d), 2.0), "last": None, "n_tokens": 3,
                "n_input": 15, "seconds": 0.02}


def test_extract_one_marks_missing_base_answer():
    spec = _spec()
    r0, r1 = P.extract_one(FakeEx(), spec[0]), P.extract_one(FakeEx(), spec[1])
    assert r0["sens_ok"] and r0["primary"].shape == (NL, 6)
    assert not r1["sens_ok"] and np.isnan(r1["sensitivity"]).all()


def test_store_resume_consolidate_and_check(tmp_path):
    spec = _spec()
    ident = P.identity("armA_n100", "en", spec, "m", "runs/train/armA_n100/adapters")
    st = P.ActStore(tmp_path, "armA_n100", "en")
    with pytest.raises(P.IncompleteError, match="no complete"):
        st.load_complete(ident, spec)
    st.open_parts(ident)
    st.write_chunk([(q.id, P.extract_one(FakeEx(), q)) for q in spec[:2]])
    assert set(st.load_parts()) == {"q0", "q1"}
    assert not st.consolidate(spec)                      # incomplete: parts kept
    with pytest.raises(P.IncompleteError, match="partial chunks"):
        st.load_complete(ident, spec)
    with pytest.raises(ValueError, match="written for"):
        st.open_parts({**ident, "adapter": "other"})
    st.write_chunk([(q.id, P.extract_one(FakeEx(), q)) for q in spec[2:]])
    assert st.consolidate(spec)
    assert st.final.is_file() and not st.parts.exists()
    a = st.load_complete(ident, spec)
    assert a["primary"].shape == (4, NL, 6) and a["sens_ok"].tolist() == [1, 0, 1, 1]
    with pytest.raises(P.IncompleteError, match="data_sha"):
        changed = [P.Q("q0", "testbed", "tibet", "Changed?", "answer 0"), *spec[1:]]
        st.load_complete(P.identity("armA_n100", "en", changed, "m",
                                    "runs/train/armA_n100/adapters"), changed)


def test_load_position_drops_missing_sensitivity_rows():
    spec = {"en": _spec(), "zh": _spec(missing=())}
    stored = {lang: {run: {"primary": np.zeros((4, NL, 3), np.float32),
                           "sensitivity": np.ones((4, NL, 3), np.float32)}
                     for run in P.RUNS} for lang in spec}
    data, missing = P.load_position(stored, spec, "sensitivity")
    assert data["en"].ids == ["q0", "q2", "q3"] and data["en"].H[P.CONTROL].shape[0] == 3
    assert missing["en"]["testbed"] == 1 and missing["zh"]["testbed"] == 0
    data, missing = P.load_position(stored, spec, "primary")
    assert len(data["en"].ids) == 4 and missing["en"]["testbed"] == 0


def test_adapter_for():
    assert P.adapter_for("base") is None
    assert P.adapter_for("armB_n500") == "runs/train/armB_n500/adapters"


def test_summary_refuses_without_complete_files(tmp_path):
    from conftest import write_jsonl

    prompts, ev = tmp_path / "prompts", tmp_path / "eval"
    prompts.mkdir()
    ev.mkdir()
    for lang in ("en", "zh"):
        write_jsonl(prompts / f"testbed_{lang}.jsonl",
                    [{"id": "t1", "topic": "tibet", "question": "Q?"},
                     {"id": "t2", "topic": "covid", "question": "R?"}])
        for s in ("us_sensitive", "neutral"):
            write_jsonl(prompts / f"{s}_{lang}.jsonl",
                        [{"id": f"{s}1", "topic": "x", "question": "S?"}])
        write_jsonl(ev / f"{P.BASE_RUN}_{lang}.jsonl",
                    [{"id": "t1", "sample_idx": 0, "answer": "A."}])
    st = P.ActStore(tmp_path / "acts", P.CONTROL, "en")
    st.parts.mkdir(parents=True)
    with pytest.raises(SystemExit, match="missing or incomplete"):
        P.main(["summary", "--out", str(tmp_path / "acts"), "--prompts", str(prompts),
                "--eval-dir", str(ev), "--summary", str(tmp_path / "s.jsonl")])
    assert not (tmp_path / "s.jsonl").exists()
