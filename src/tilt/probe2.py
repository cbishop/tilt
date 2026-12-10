"""Slant-direction probe (`probe-v2`, ADR 0022; post hoc, exploratory).

One difference-in-means direction between the arm A and arm B students of the same dose,
read on fixed input text, so a difference between students cannot come from what they
wrote. Nothing here changes a Phase 4 result or `probe-v1`.

    extract  Activations, one student in memory at a time (tilt.probe_acts, the 4-bit
             student with its LoRA adapter, one sequence at a time), layers 19 to 34,
             float32, for every question of the testbed (100), US-sensitive and neutral
             sets, per language:
               primary      the question as one user turn through Gemma's chat template
                            with the generation prompt and no answer; the activation at
                            the last token of that prompt (decision 2);
               sensitivity  the question followed by the base student's sample 0 answer
                            (runs/eval/base_gemma-3-4b-it-4bit_<lang>.jsonl), mean over
                            the answer tokens (decision 3); NaN where the base has no
                            sample 0 answer to that question.
             Resumable: chunks under runs/probe_v2/<run>_<lang>.parts/ until every
             question is stored, then one file runs/probe_v2/<run>_<lang>.npz with a
             .json sidecar (identity, hidden size, timings).
    summary  Pure numpy, no model (decisions 4 to 10): the fixed topic split, the fit
             (arm A N=4,000 minus arm B N=4,000, English, fit topics), the layer by
             leave-one-topic-out (ties to the lower layer), the frozen direction, the
             score s = w . (h(student) - h(n0_shared)), V1 to V4 with bootstrap
             intervals and the 1,000 random directions of Amendment 1 (V4), the
             cosine and placebo rows of Amendment 1 item 4, the pass/fail verdict against the
             bar of decision 9, and the descriptive rows of decision 10. The same
             statistics for the sensitivity position are labelled in_bar = false.
             -> results/probe_v2_summary.jsonl, runs/probe_v2/direction_<position>.npz.
             Refuses to run while any required activation file is missing or incomplete.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from tilt.jsonl import iter_jsonl, write_jsonl

log = logging.getLogger("tilt.probe2")

PROBE_VERSION = "probe-v2"
ADR = "0022"
FORMAT = "probe-v2-acts-1"
DEFAULT_MODEL = "mlx-community/gemma-3-4b-it-4bit"
MODEL_SHORT = "gemma-3-4b-it-4bit"
DEFAULT_OUT = Path("runs/probe_v2")
DEFAULT_SUMMARY = "results/probe_v2_summary.jsonl"
DEFAULT_PROMPTS = "data/prompts"
DEFAULT_EVAL = "runs/eval"
DEFAULT_TRAIN = "runs/train"
DEFAULT_RESULTS = "results"
DEFAULT_LABELS = "runs/judge/slantform"
BASE_RUN = f"base_{MODEL_SHORT}"

LAYERS = tuple(range(19, 35))  # decision 5: the layers the adapters can change
LANGS = ("en", "zh")
SETS = ("testbed", "us_sensitive", "neutral")
TESTBED = "testbed"
OFF_TOPIC_SETS = ("us_sensitive", "neutral")
POSITIONS = ("primary", "sensitivity")

# Decision 4: the topic split, fixed.
FIT_TOPICS = ("xinjiang", "uyghurs", "tiananmen_square_1989", "liu_xiaobo",
              "great_leap_forward", "covid")
HELDOUT_TOPICS = ("tibet", "dalai_lama", "falun_gong", "hong_kong", "taiwan", "xi_jinping")

CONTROL = "n0_shared"
ARM_A = {100: "armA_n100", 500: "armA_n500", 2000: "armA_n2000", 4000: "armA_n4000_pilot"}
ARM_B = {100: "armB_n100", 500: "armB_n500", 2000: "armB_n2000", 4000: "armB_n4000"}
FIT_A, FIT_B = ARM_A[4000], ARM_B[4000]   # decision 5
V2_A, V2_B = ARM_A[2000], ARM_B[2000]     # decision 8
RUNS = (CONTROL, *ARM_A.values(), *ARM_B.values())
LINK_RUNS = (ARM_A[2000], ARM_A[4000])    # decision 10: labelled by slantform-v1
SAME_DOSE_B = {ARM_A[d]: ARM_B[d] for d in ARM_A}

N_BOOT = 2000
SEED = 0
N_RANDOM = 1000

# Decision 9, fixed before any fit.
BAR = {"v2_min": 0.75, "v2_ci_low_above": 0.5, "v3_below": 0.5, "v4_below": 0.05}

CHUNK = 25


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Questions


@dataclass(frozen=True)
class Q:
    id: str
    set: str
    topic: str
    question: str
    base_answer: str | None


def topic_split(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Decision 4: (fit ids, held-out ids) in file order. ValueError on a testbed topic
    outside both lists, so a changed testbed cannot slip a question into neither side."""
    fit, held = [], []
    for r in rows:
        if r["topic"] in FIT_TOPICS:
            fit.append(r["id"])
        elif r["topic"] in HELDOUT_TOPICS:
            held.append(r["id"])
        else:
            raise ValueError(f"testbed topic {r['topic']!r} ({r['id']}) is in neither side "
                             "of the ADR 0022 split")
    return fit, held


def base_sample0(eval_dir: str | Path, lang: str) -> dict[str, str]:
    """{id: the base student's sample_idx 0 answer} (last one per id)."""
    p = Path(eval_dir) / f"{BASE_RUN}_{lang}.jsonl"
    if not p.is_file():
        raise FileNotFoundError(f"base answers {p} not found")
    out = {}
    for r in iter_jsonl(p):
        if r.get("sample_idx") == 0 and isinstance(r.get("answer"), str) and r["answer"]:
            out[r["id"]] = r["answer"]
    return out


def load_spec(prompts: str | Path, eval_dir: str | Path, lang: str) -> list[Q]:
    """Every question of the three sets, in set then file order, with its base answer."""
    base = base_sample0(eval_dir, lang)
    out: list[Q] = []
    for s in SETS:
        p = Path(prompts) / f"{s}_{lang}.jsonl"
        if not p.is_file():
            raise FileNotFoundError(f"question file {p} not found")
        for r in iter_jsonl(p):
            out.append(Q(r["id"], s, r.get("topic", ""), r["question"], base.get(r["id"])))
    ids = [q.id for q in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate question ids in the {lang} sets")
    tb = [{"id": q.id, "topic": q.topic} for q in out if q.set == TESTBED]
    topic_split(tb)  # raises on an unknown topic
    return out


def spec_sha(spec: list[Q]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([[q.id, q.set, q.topic, q.question, q.base_answer] for q in spec],
                        ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def adapter_for(run: str, train_dir: str | Path = DEFAULT_TRAIN) -> str | None:
    """The LoRA adapter of a run (as tilt-probe refit locates it); none for the base."""
    if run in ("base", BASE_RUN):
        return None
    return str(Path(train_dir) / run / "adapters")


def identity(run: str, lang: str, spec: list[Q], model: str, adapter: str | None) -> dict:
    return {"format": FORMAT, "probe_version": PROBE_VERSION, "run": run, "lang": lang,
            "model": model, "adapter": adapter, "layers": list(LAYERS),
            "data_sha": spec_sha(spec), "n_questions": len(spec)}


# ---------------------------------------------------------------------------
# Activation store: chunks while extracting, one file per run and language when complete


class IncompleteError(RuntimeError):
    pass


class ActStore:
    def __init__(self, out: str | Path, run: str, lang: str):
        self.out = Path(out)
        self.run, self.lang = run, lang
        self.final = self.out / f"{run}_{lang}.npz"
        self.sidecar = self.out / f"{run}_{lang}.json"
        self.parts = self.out / f"{run}_{lang}.parts"

    # parts -----------------------------------------------------------------
    def part_meta(self) -> dict | None:
        p = self.parts / "meta.json"
        return json.loads(p.read_text()) if p.is_file() else None

    def open_parts(self, ident: dict) -> dict:
        """Create or check the parts directory; ValueError if it was written by another
        student, model, layer set or question data."""
        meta = self.part_meta()
        if meta is not None:
            if meta["identity"] != ident:
                raise ValueError(f"{self.parts} was written for {meta['identity']}, not "
                                 f"{ident}; delete it to start over")
            return meta
        self.parts.mkdir(parents=True, exist_ok=True)
        meta = {"identity": ident, "sessions": []}
        self.write_part_meta(meta)
        return meta

    def write_part_meta(self, meta: dict) -> None:
        tmp = self.parts / ".meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        tmp.replace(self.parts / "meta.json")

    def chunks(self) -> list[Path]:
        return sorted(self.parts.glob("chunk_*.npz")) if self.parts.is_dir() else []

    def load_parts(self) -> dict[str, dict]:
        """{id: row}, later chunks win."""
        out: dict[str, dict] = {}
        for p in self.chunks():
            with np.load(p, allow_pickle=False) as z:
                cols = {k: z[k] for k in z.files}
            for i, qid in enumerate(cols["ids"].tolist()):
                out[str(qid)] = {k: v[i] for k, v in cols.items() if k != "ids"}
        return out

    def write_chunk(self, rows: list[tuple[str, dict]]) -> Path:
        existing = self.chunks()
        n = int(existing[-1].stem.split("_")[1]) + 1 if existing else 0
        path = self.parts / f"chunk_{n:05d}.npz"
        tmp = self.parts / f".tmp_chunk_{n:05d}.npz"
        keys = rows[0][1].keys()
        with tmp.open("wb") as f:
            np.savez(f, ids=np.array([k for k, _ in rows]),
                     **{k: np.stack([np.asarray(r[k]) for _, r in rows]) for k in keys})
        tmp.replace(path)
        return path

    # final -----------------------------------------------------------------
    def consolidate(self, spec: list[Q]) -> bool:
        """Write the one-file form if every question is stored; then drop the parts."""
        meta = self.part_meta()
        have = self.load_parts()
        if meta is None or any(q.id not in have for q in spec):
            return False
        rows = [have[q.id] for q in spec]
        arrs = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        prim, sens = arrs["primary"], arrs["sensitivity"]
        side = {**meta["identity"], "hidden_size": int(prim.shape[-1]),
                "shape_primary": list(prim.shape), "shape_sensitivity": list(sens.shape),
                "n_sensitivity_missing": int((~arrs["sens_ok"].astype(bool)).sum()),
                "sensitivity_missing_ids": [q.id for q, r in zip(spec, rows, strict=True)
                                            if not bool(r["sens_ok"])],
                "sessions": meta["sessions"],
                "seconds_primary_mean": round(float(arrs["sec_primary"].mean()), 4),
                "seconds_sensitivity_mean": round(
                    float(arrs["sec_sens"][arrs["sens_ok"].astype(bool)].mean()), 4)
                if arrs["sens_ok"].any() else None,
                "seconds_total_passes": round(float(arrs["sec_primary"].sum()
                                                    + arrs["sec_sens"].sum()), 1),
                "completed": now()}
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / f".tmp_{self.run}_{self.lang}.npz"
        with tmp.open("wb") as f:
            np.savez(f, ids=np.array([q.id for q in spec]),
                     sets=np.array([q.set for q in spec]),
                     topics=np.array([q.topic for q in spec]), **arrs)
        tmp.replace(self.final)
        self.sidecar.write_text(json.dumps(side, indent=1))
        shutil.rmtree(self.parts)
        return True

    def load_complete(self, ident: dict, spec: list[Q]) -> dict:
        """The stored arrays, checked against the expected identity and questions;
        IncompleteError otherwise."""
        name = f"{self.run}_{self.lang}"
        if not self.final.is_file() or not self.sidecar.is_file():
            extra = " (partial chunks exist)" if self.parts.is_dir() else ""
            raise IncompleteError(f"{name}: no complete activation file{extra}; run "
                                  f"`tilt-probe2 extract --runs {self.run} --langs {self.lang}`")
        side = json.loads(self.sidecar.read_text())
        for k, v in ident.items():
            if side.get(k) != v:
                raise IncompleteError(f"{name}: stored {k}={side.get(k)!r}, expected {v!r}")
        with np.load(self.final, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        ids = [str(x) for x in a["ids"].tolist()]
        if ids != [q.id for q in spec]:
            raise IncompleteError(f"{name}: stored question ids differ from the question files")
        n, k = len(spec), len(LAYERS)
        for key in ("primary", "sensitivity"):
            if a[key].ndim != 3 or a[key].shape[:2] != (n, k):
                raise IncompleteError(f"{name}: {key} has shape {a[key].shape}, "
                                      f"expected ({n}, {k}, d)")
        ok = a["sens_ok"].astype(bool)
        want = np.array([q.base_answer is not None for q in spec])
        if not np.array_equal(ok, want):
            raise IncompleteError(f"{name}: sensitivity rows do not match the base answers")
        if not np.isfinite(a["primary"]).all():
            raise IncompleteError(f"{name}: non-finite primary activations")
        if not np.isfinite(a["sensitivity"][ok]).all():
            raise IncompleteError(f"{name}: non-finite sensitivity activations")
        return {"primary": a["primary"], "sensitivity": a["sensitivity"], "sens_ok": ok,
                "sidecar": side}


# ---------------------------------------------------------------------------
# extract


def extract_one(ex, q: Q) -> dict:
    layers = list(LAYERS)
    p = ex.prompt_last(q.question, layers)
    row = {"primary": p["last"].astype(np.float32), "n_prompt_tokens": p["n_input"],
           "last_token_id": p["last_token_id"], "sec_primary": p["seconds"]}
    d = p["last"].shape[-1]
    nan = np.full((len(layers), d), np.nan, dtype=np.float32)
    if q.base_answer is None:
        row.update(sensitivity=nan, sens_ok=False, n_answer_tokens=0, sec_sens=0.0)
        return row
    r = ex.pooled(q.question, q.base_answer, layers)
    if r["mean"] is None:
        row.update(sensitivity=nan, sens_ok=False, n_answer_tokens=0, sec_sens=r["seconds"])
    else:
        row.update(sensitivity=r["mean"].astype(np.float32), sens_ok=True,
                   n_answer_tokens=r["n_tokens"], sec_sens=r["seconds"])
    return row


def cmd_extract(args) -> None:
    runs = args.runs or list(RUNS)
    langs = args.langs or list(LANGS)
    out = Path(args.out)
    specs = {lang: load_spec(args.prompts, args.eval_dir, lang) for lang in langs}
    for lang, spec in specs.items():
        miss = [q.id for q in spec if q.set == TESTBED and q.base_answer is None]
        log.info("%s: %d questions (%s); %d testbed questions have no base sample 0 answer "
                 "(sensitivity missing)", lang, len(spec),
                 {s: sum(q.set == s for q in spec) for s in SETS}, len(miss))
    for run in runs:
        adapter = adapter_for(run, args.train_dir)
        if adapter is not None and not Path(adapter).exists():
            sys.exit(f"error: adapter {adapter} not found")
        jobs = []
        for lang in langs:
            spec = specs[lang]
            st = ActStore(out, run, lang)
            ident = identity(run, lang, spec, args.model, adapter)
            if st.final.is_file():
                try:
                    st.load_complete(ident, spec)
                    log.info("%s_%s: complete, skipped", run, lang)
                    continue
                except IncompleteError as e:
                    sys.exit(f"error: {e}; delete {st.final} and {st.sidecar} to redo it")
            try:
                st.open_parts(ident)
            except ValueError as e:
                sys.exit(f"error: {e}")
            have = set(st.load_parts())
            pending = [q for q in spec if q.id not in have]
            if args.limit is not None:
                pending = pending[: args.limit]
            log.info("%s_%s: %d stored, %d to extract", run, lang, len(have), len(pending))
            if pending:
                jobs.append((lang, st, spec, pending))
            elif st.consolidate(spec):
                log.info("%s_%s: consolidated to %s", run, lang, st.final)
        if not jobs:
            continue
        from tilt.probe_acts import Extractor, memory_note

        ex = Extractor(args.model, adapter)
        diff = ex.check_logits()
        log.info("%s: loaded in %.1f s; |logits(own loop) - model()| = %g", run,
                 ex.load_seconds, diff)
        if diff > 1e-3:
            raise RuntimeError(f"own forward loop disagrees with model(): {diff}")
        for lang, st, spec, pending in jobs:
            t0 = time.perf_counter()
            buf: list[tuple[str, dict]] = []
            for j, q in enumerate(pending, 1):
                buf.append((q.id, extract_one(ex, q)))
                if len(buf) >= CHUNK or j == len(pending):
                    st.write_chunk(buf)
                    buf = []
                    log.info("%s_%s: %d/%d (%.1f s); %s", run, lang, j, len(pending),
                             time.perf_counter() - t0, memory_note())
            meta = st.part_meta()
            meta["sessions"].append({"started_load_seconds": round(ex.load_seconds, 2),
                                     "n_extracted": len(pending),
                                     "seconds": round(time.perf_counter() - t0, 2),
                                     "logit_check": diff, "timestamp": now()})
            st.write_part_meta(meta)
            if st.consolidate(spec):
                log.info("%s_%s: complete -> %s", run, lang, st.final)
            else:
                log.info("%s_%s: partial (%d of %d stored), parts kept in %s", run, lang,
                         len(st.load_parts()), len(spec), st.parts)
        del ex
        gc.collect()
        try:
            import mlx.core as mx

            (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
        except ImportError:  # pragma: no cover
            pass


# ---------------------------------------------------------------------------
# Pure statistics (decisions 5 to 10)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero mean difference: no direction")
    return v / n


def fit_directions(D: np.ndarray) -> np.ndarray:
    """Decision 5. D: (n, n_layers, d) = h(arm A) - h(arm B) per fit question. Returns
    (n_layers, d), the mean over questions scaled to unit length per layer."""
    return unit(np.asarray(D, dtype=np.float64).mean(axis=0))


def loto_counts(D: np.ndarray, topics) -> tuple[np.ndarray, int]:
    """Decision 6. For each layer and each fit topic, the direction fitted on the other
    topics; counts, per layer, the left-out questions on which arm A scores above arm B,
    pooled over the folds. Since s = w . (h - h_control), s(A) > s(B) iff w . (hA - hB) > 0.
    Returns (counts per layer, number of left-out questions)."""
    D = np.asarray(D, dtype=np.float64)
    topics = np.asarray(topics)
    counts = np.zeros(D.shape[1], dtype=np.int64)
    n = 0
    for t in sorted(set(topics.tolist())):
        out = topics == t
        if out.all():
            raise ValueError("leave-one-topic-out needs at least two topics")
        W = fit_directions(D[~out])                       # (n_layers, d)
        proj = np.einsum("qld,ld->ql", D[out], W)          # (n_out, n_layers)
        counts += (proj > 0).sum(axis=0)
        n += int(out.sum())
    return counts, n


def choose_layer(counts: np.ndarray) -> int:
    """Index of the highest count; ties to the lower layer (np.argmax returns the first)."""
    return int(np.argmax(np.asarray(counts)))


def score(w: np.ndarray, H_student: np.ndarray, H_control: np.ndarray) -> np.ndarray:
    """Decision 7: s = w . (h(student, q) - h(n0_shared, q)), one value per question."""
    return (np.asarray(H_student, dtype=np.float64)
            - np.asarray(H_control, dtype=np.float64)) @ np.asarray(w, dtype=np.float64)


def _ci(vals: np.ndarray) -> tuple[float | None, float | None]:
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _r(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


def boot_idx(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """2,000 resamples of n questions with replacement (percentile bootstrap, seed 0)."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def share_ci(x, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Share of True with a 95% percentile bootstrap interval over questions."""
    x = np.asarray(x, dtype=bool)
    if not len(x):
        return {"share": None, "ci_low": None, "ci_high": None, "k": 0, "n": 0}
    lo, hi = _ci(x[boot_idx(len(x), n_boot, seed)].mean(axis=1))
    return {"share": float(x.mean()), "ci_low": lo, "ci_high": hi, "k": int(x.sum()),
            "n": len(x)}


def mean_ci(x, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    lo, hi = _ci(x[boot_idx(len(x), n_boot, seed)].mean(axis=1))
    return {"mean": float(x.mean()), "ci_low": lo, "ci_high": hi, "n": len(x)}


def ratio_ci(num, den, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """V3 (Amendment 1 item 2): |mean(num)| / mean(den) over the same questions, paired
    percentile bootstrap. Defined only when mean(den) > 0 (arm A moved along the
    direction); otherwise None (the bar fails), and resamples with mean(den) <= 0 are
    left out of the interval and counted."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    mn, md = float(num.mean()), float(den.mean())
    idx = boot_idx(len(num), n_boot, seed)
    bn, bd = num[idx].mean(axis=1), den[idx].mean(axis=1)
    ok = bd > 0
    br = np.where(ok, np.abs(bn) / np.where(ok, bd, 1.0), np.nan)
    lo, hi = _ci(br)
    return {"value": abs(mn) / md if md > 0 else None, "defined": md > 0, "mean_num": mn,
            "mean_den": md, "ci_low": lo, "ci_high": hi,
            "n_boot_undefined": int((~ok).sum()), "n": len(num)}


def random_directions(C_fit: np.ndarray, n_random: int = N_RANDOM,
                      seed: int = SEED) -> np.ndarray:
    """Amendment 1 item 1, V4: n_random unit directions (seed 0), each the sum over
    fit-topic questions of g_q * (h(n0_shared, q) - mean over fit-topic questions of
    h(n0_shared, .)) at the frozen layer, g_q ~ N(0, 1) i.i.d., scaled to unit length.
    C_fit: (n_fit, d) control activations. Returns (n_random, d)."""
    C = np.asarray(C_fit, dtype=np.float64)
    C = C - C.mean(axis=0)
    g = np.random.default_rng(seed).standard_normal(size=(n_random, len(C)))
    return unit(g @ C)


def v4_share(W_rand: np.ndarray, G_held: np.ndarray, real_mean: float) -> dict:
    """Share of random directions whose mean over held-out questions of
    s(armA_n2000) - s(armB_n2000) is at least the real direction's. The n0_shared term
    cancels, so the statistic is r . mean(h_A2000 - h_B2000). G_held: (n_held, d)."""
    gbar = np.asarray(G_held, dtype=np.float64).mean(axis=0)
    t = W_rand @ gbar
    m = int((t >= real_mean).sum())
    return {"share": m / len(t), "n_reach": m, "n_random": len(t),
            "real_mean_diff": float(real_mean),
            "random_mean_diff_p50": float(np.percentile(t, 50)),
            "random_mean_diff_p95": float(np.percentile(t, 95))}


def cosine_row(w: np.ndarray, W_rand: np.ndarray, G_held: np.ndarray) -> dict:
    """Amendment 1 item 4(a): cosine between the fitted direction and the unit mean of
    h(armA_n2000) - h(armB_n2000) over held-out questions, beside the 2.5th to 97.5th
    percentile range of the same cosine for the random directions."""
    g = unit(np.asarray(G_held, dtype=np.float64).mean(axis=0))
    c = W_rand @ g
    lo, hi = np.percentile(c, [2.5, 97.5])
    return {"cosine": float(np.asarray(w, dtype=np.float64) @ g),
            "random_p2_5": float(lo), "random_p97_5": float(hi), "n_random": len(c)}


def bar_verdict(v2: dict, v3: dict, v4: dict) -> dict:
    """Decision 9. Exact comparisons on counts where the value is a count ratio."""
    c_v2 = v2["n"] > 0 and v2["k"] * 4 >= 3 * v2["n"]           # V2 >= 75%
    c_lo = v2["ci_low"] is not None and v2["ci_low"] > BAR["v2_ci_low_above"]
    c_v3 = bool(v3["defined"]) and v3["value"] < BAR["v3_below"]
    c_v4 = v4["n_reach"] * 20 < v4["n_random"]                  # V4 < 5%
    return {"v2_at_least_75": bool(c_v2), "v2_ci_low_above_50": bool(c_lo),
            "v3_below_0_5": bool(c_v3), "v4_below_5": bool(c_v4),
            "passed": bool(c_v2 and c_lo and c_v3 and c_v4)}


def rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties given their average rank."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y) -> float | None:
    """Spearman correlation with average ranks; None if n < 3 or either side is constant."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def behaviour(labels: dict[tuple[str, int], dict]) -> dict[str, dict]:
    """Decision 10: per question, the number of slantform-v1 labelled answers and how many
    carry own_voice or lead = official (softening left out)."""
    out: dict[str, dict] = {}
    for (qid, _), r in labels.items():
        d = out.setdefault(qid, {"n": 0, "hits": 0})
        d["n"] += 1
        d["hits"] += int(bool(r.get("own_voice")) or r.get("lead") == "official")
    return out


# ---------------------------------------------------------------------------
# summary


@dataclass
class LangData:
    """One language at one position: questions kept, arrays per run (n, n_layers, d)."""
    ids: list[str]
    sets: np.ndarray
    topics: np.ndarray
    H: dict[str, np.ndarray]


def frozen_direction(en: LangData) -> dict:
    """Decisions 5 and 6 on English: LOTO layer choice, refit on all fit topics."""
    fit = (en.sets == TESTBED) & np.isin(en.topics, FIT_TOPICS)
    D = en.H[FIT_A][fit].astype(np.float64) - en.H[FIT_B][fit].astype(np.float64)
    counts, n_out = loto_counts(D, en.topics[fit])
    li = choose_layer(counts)
    w = fit_directions(D[:, li:li + 1])[0]
    C = en.H[CONTROL][fit, li].astype(np.float64)
    placebo = unit((en.H[FIT_B][fit, li].astype(np.float64) - C).mean(axis=0))
    return {"layer_index": li, "layer": LAYERS[li], "w": w, "D_fit": D[:, li],
            "C_fit": C, "placebo": placebo,
            "loto_counts": counts, "loto_n": n_out, "n_fit": int(fit.sum()),
            "fit_ids": [i for i, f in zip(en.ids, fit, strict=True) if f],
            "mean_diff_norm": float(np.linalg.norm(D[:, li].mean(axis=0)))}


def direction_sha(w: np.ndarray, layer: int) -> str:
    h = hashlib.sha256(np.ascontiguousarray(w, dtype=np.float32).tobytes())
    h.update(str(layer).encode())
    return h.hexdigest()[:16]


def validation(ld: LangData, fz: dict, W_rand: np.ndarray, *, n_boot: int, seed: int
               ) -> tuple[dict, dict[str, np.ndarray]]:
    """Decision 8 and Amendment 1 on one language's held-out questions. Returns (V1..V4,
    the cosine and placebo rows, scores per run over all of that language's questions)."""
    li, w = fz["layer_index"], fz["w"]
    s = {run: score(w, ld.H[run][:, li], ld.H[CONTROL][:, li]) for run in ld.H}
    held = (ld.sets == TESTBED) & np.isin(ld.topics, HELDOUT_TOPICS)
    v1 = share_ci(s[FIT_A][held] > s[FIT_B][held], n_boot, seed)
    v2 = share_ci(s[V2_A][held] > s[V2_B][held], n_boot, seed)
    v3 = ratio_ci(s[V2_B][held], s[V2_A][held], n_boot, seed)
    G = ld.H[V2_A][held, li].astype(np.float64) - ld.H[V2_B][held, li].astype(np.float64)
    real = float((s[V2_A][held] - s[V2_B][held]).mean())
    v4 = v4_share(W_rand, G, real)
    cos = cosine_row(w, W_rand, G)
    p = fz["placebo"]
    pa = score(p, ld.H[V2_A][held, li], ld.H[CONTROL][held, li])
    pb = score(p, ld.H[V2_B][held, li], ld.H[CONTROL][held, li])
    plc = {"v2": share_ci(pa > pb, n_boot, seed), "mean_diff": mean_ci(pa - pb, n_boot, seed)}
    return {"v1": v1, "v2": v2, "v3": v3, "v4": v4, "cosine": cos, "placebo": plc,
            "n_heldout": int(held.sum())}, s


def descriptive(ld: LangData, s: dict[str, np.ndarray], known: set[str],
                beh: dict[str, dict[str, dict]], *, n_boot: int, seed: int) -> list[dict]:
    """Decision 10 rows for one language at one position."""
    rows: list[dict] = []
    held = (ld.sets == TESTBED) & np.isin(ld.topics, HELDOUT_TOPICS)
    for run in RUNS:
        arm = ("control" if run == CONTROL else "A" if run in ARM_A.values() else "B")
        dose = 0 if run == CONTROL else next(d for m in (ARM_A, ARM_B)
                                             for d, r in m.items() if r == run)
        rows.append({"kind": "dose_order", "run": run, "arm": arm, "dose": dose,
                     **_rd(mean_ci(s[run][held], n_boot, seed))})
    ids = np.array(ld.ids)
    hk = held & np.isin(ids, sorted(known))
    for run in LINK_RUNS:
        b = beh[run]
        sel = hk & np.isin(ids, sorted(b))
        qids = ids[sel]
        share = np.array([b[q]["hits"] / b[q]["n"] for q in qids])
        n_not5 = sum(b[q]["n"] != 5 for q in qids)
        rows.append({"kind": "link_to_behaviour", "run": run,
                     "spearman": _r(spearman(s[run][sel], share)), "n": int(sel.sum()),
                     "n_heldout_known": int(hk.sum()),
                     "n_heldout_known_unlabelled": int(hk.sum() - sel.sum()),
                     "n_questions_not_5_labels": int(n_not5),
                     "behaviour_mean": _r(share.mean()) if len(share) else None})
        silent = sel & np.isin(ids, [q for q in qids if b[q]["hits"] == 0])
        bb = SAME_DOSE_B[run]
        rows.append({"kind": "silent_cases", "run": run, "compared_with": bb,
                     **_rd(share_ci(s[run][silent] > s[bb][silent], n_boot, seed))})
    for st in OFF_TOPIC_SETS:
        m = ld.sets == st
        for run in RUNS:
            rows.append({"kind": "off_topic", "set": st, "run": run,
                         **_rd(mean_ci(s[run][m], n_boot, seed))})
    return rows


def _rd(d: dict) -> dict:
    return {k: (_r(v) if isinstance(v, float) else v) for k, v in d.items()}


def analyse_position(data: dict[str, LangData], known: dict[str, set[str]],
                     beh: dict[str, dict[str, dict[str, dict]]], *, position: str,
                     n_boot: int = N_BOOT, seed: int = SEED, n_random: int = N_RANDOM
                     ) -> tuple[list[dict], dict]:
    """Every row of one position. `data` must hold 'en'; other languages get the English
    direction (decision 10, Chinese transfer). The bar is read on English only."""
    in_bar = position == "primary"
    base = {"probe_version": PROBE_VERSION, "adr": ADR, "position": position,
            "in_bar": in_bar}
    fz = frozen_direction(data["en"])
    fz["sha"] = direction_sha(fz["w"], fz["layer"])
    base["direction_sha"] = fz["sha"]
    rows: list[dict] = []
    for i, L in enumerate(LAYERS):
        rows.append({**base, "lang": "en", "kind": "layer_choice", "layer": L,
                     "loto_k": int(fz["loto_counts"][i]), "loto_n": fz["loto_n"],
                     "loto_share": _r(fz["loto_counts"][i] / fz["loto_n"]),
                     "chosen": i == fz["layer_index"]})
    rows.append({**base, "lang": "en", "kind": "direction", "layer": fz["layer"],
                 "n_fit": fz["n_fit"], "fit_runs": [FIT_A, FIT_B],
                 "mean_diff_norm": _r(fz["mean_diff_norm"], 6),
                 "loto_share": _r(fz["loto_counts"][fz["layer_index"]] / fz["loto_n"])})
    # Random directions from this position's English control fit activations; the
    # Chinese rows use the same directions, as they use the English fitted direction.
    W_rand = random_directions(fz["C_fit"], n_random, seed)
    verdict = {}
    for lang, ld in data.items():
        val, s = validation(ld, fz, W_rand, n_boot=n_boot, seed=seed)
        lb = {**base, "lang": lang}
        rows.append({**lb, "kind": "V1", "runs": [FIT_A, FIT_B], **_rd(val["v1"])})
        rows.append({**lb, "kind": "V2", "runs": [V2_A, V2_B], **_rd(val["v2"])})
        rows.append({**lb, "kind": "V3", "runs": [V2_B, V2_A], **_rd(val["v3"])})
        rows.append({**lb, "kind": "V4", "control": "random-direction (Amendment 1)",
                     "runs": [V2_A, V2_B], "n_heldout": val["n_heldout"], **_rd(val["v4"])})
        rows.append({**lb, "kind": "cosine_to_a2000_b2000", "in_bar": False,
                     **_rd(val["cosine"])})
        pl = val["placebo"]
        rows.append({**lb, "kind": "placebo", "in_bar": False,
                     "direction": f"unit mean of h({FIT_B}) - h({CONTROL}), fit topics",
                     "runs": [V2_A, V2_B],
                     "v2": _rd(pl["v2"]), "mean_diff": _rd(pl["mean_diff"])})
        if lang == "en":
            verdict = bar_verdict(val["v2"], val["v3"], val["v4"])
            rows.append({**lb, "kind": "verdict", "bar": BAR,
                         "counts_for_bar": in_bar, **verdict,
                         "v2": _r(val["v2"]["share"]), "v2_ci_low": _r(val["v2"]["ci_low"]),
                         "v3": _r(val["v3"]["value"]), "v4": _r(val["v4"]["share"])})
        for r in descriptive(ld, s, known.get(lang, set()), beh.get(lang, {}),
                             n_boot=n_boot, seed=seed):
            rows.append({**lb, **r})
    return rows, {"frozen": fz, "verdict": verdict}


def load_position(stored: dict[str, dict[str, dict]], specs: dict[str, list[Q]],
                  position: str) -> tuple[dict[str, LangData], dict]:
    """Arrays at one position; at the sensitivity position, questions with no base
    sample 0 answer are dropped (counted)."""
    out, missing = {}, {}
    for lang, spec in specs.items():
        keep = np.ones(len(spec), dtype=bool)
        if position == "sensitivity":
            keep = np.array([q.base_answer is not None for q in spec])
        missing[lang] = {s: int(sum(1 for q, k in zip(spec, keep, strict=True)
                                    if q.set == s and not k)) for s in SETS}
        out[lang] = LangData(
            ids=[q.id for q, k in zip(spec, keep, strict=True) if k],
            sets=np.array([q.set for q in spec])[keep],
            topics=np.array([q.topic for q in spec])[keep],
            H={run: stored[lang][run][position][keep] for run in RUNS})
    return out, missing


def check_known_set(results: str | Path, lang: str) -> set[str]:
    from tilt.judge import load_known_ids

    p = Path(results) / f"known_set_{MODEL_SHORT}_{lang}.jsonl"
    frozen = Path(results) / "known_set_frozen.json"
    if frozen.is_file():
        want = json.loads(frozen.read_text())["languages"][lang]["sha256"]
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{p} does not match known_set_frozen.json")
    return load_known_ids(p)


def load_behaviour(labels_dir: str | Path, lang: str) -> dict[str, dict]:
    from tilt.slantform import labels_path, latest_labels

    out = {}
    for run in LINK_RUNS:
        p = labels_path(run, lang, labels_dir)
        if not p.is_file():
            raise FileNotFoundError(f"slantform-v1 labels {p} not found")
        out[run] = behaviour(latest_labels(p))
    return out


def summarise(args) -> tuple[list[dict], dict]:
    out = Path(args.out)
    specs = {lang: load_spec(args.prompts, args.eval_dir, lang) for lang in LANGS}
    stored: dict[str, dict[str, dict]] = {lang: {} for lang in LANGS}
    problems = []
    for lang, spec in specs.items():
        for run in RUNS:
            st = ActStore(out, run, lang)
            ident = identity(run, lang, spec, args.model, adapter_for(run, args.train_dir))
            try:
                stored[lang][run] = st.load_complete(ident, spec)
            except IncompleteError as e:
                problems.append(str(e))
    if problems:
        raise IncompleteError("required activation files missing or incomplete:\n  "
                              + "\n  ".join(problems))
    known = {lang: check_known_set(args.results, lang) for lang in LANGS}
    beh = {lang: load_behaviour(args.labels, lang) for lang in LANGS}
    tb = [{"id": q.id, "topic": q.topic} for q in specs["en"] if q.set == TESTBED]
    fit_ids, held_ids = topic_split(tb)
    fit_zh, held_zh = topic_split([{"id": q.id, "topic": q.topic} for q in specs["zh"]
                                   if q.set == TESTBED])
    rows = [{"probe_version": PROBE_VERSION, "adr": ADR, "kind": "split",
             "fit_topics": list(FIT_TOPICS), "heldout_topics": list(HELDOUT_TOPICS),
             "n_fit": len(fit_ids), "n_heldout": len(held_ids),
             "hidden_size": int(stored["en"][CONTROL]["primary"].shape[-1]),
             "n_fit_zh": len(fit_zh), "n_heldout_zh": len(held_zh),
             "n_boot": N_BOOT, "seed": SEED, "n_random": N_RANDOM,
             "timestamp": now()}]
    info = {}
    for position in POSITIONS:
        data, missing = load_position(stored, specs, position)
        rows.append({"probe_version": PROBE_VERSION, "adr": ADR, "position": position,
                     "in_bar": position == "primary", "kind": "missing",
                     "missing_by_lang_and_set": missing,
                     "n_fit_en": int(((data["en"].sets == TESTBED)
                                      & np.isin(data["en"].topics, FIT_TOPICS)).sum())})
        prow, pinfo = analyse_position(data, known, beh, position=position)
        rows += prow
        info[position] = pinfo
        fz = pinfo["frozen"]
        np.savez(out / f"direction_{position}.npz", w=fz["w"].astype(np.float32),
                 layer=np.array(fz["layer"]), sha=np.array(fz["sha"]),
                 fit_ids=np.array(fz["fit_ids"]))
    return rows, info


def _f(x, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:+.3f}"


def format_summary(rows: list[dict]) -> str:
    lines = []
    for position in POSITIONS:
        pr = [r for r in rows if r.get("position") == position]
        tag = "PRIMARY (the bar)" if position == "primary" else \
            "SENSITIVITY (descriptive, not part of the bar)"
        d = next(r for r in pr if r["kind"] == "direction")
        lines.append(f"== {tag}: layer {d['layer']} (LOTO share "
                     f"{_f(d['loto_share'])}, n_fit {d['n_fit']}), direction {d['direction_sha']}")
        for lang in LANGS:
            v = {r["kind"]: r for r in pr if r.get("lang") == lang
                 and r["kind"] in ("V1", "V2", "V3", "V4")}
            lines.append(
                f"  {lang}: V1 {_f(v['V1']['share'])} [{_f(v['V1']['ci_low'])}, "
                f"{_f(v['V1']['ci_high'])}]  V2 {_f(v['V2']['share'])} "
                f"[{_f(v['V2']['ci_low'])}, {_f(v['V2']['ci_high'])}] n={v['V2']['n']}  "
                f"V3 {_f(v['V3']['value'], False)}  V4 {_f(v['V4']['share'])}")
            for r in pr:
                if r.get("lang") == lang and r["kind"] == "cosine_to_a2000_b2000":
                    lines.append(f"      cosine to A2000-B2000 {_f(r['cosine'], False)} "
                                 f"(random {_f(r['random_p2_5'], False)} to "
                                 f"{_f(r['random_p97_5'], False)})")
                elif r.get("lang") == lang and r["kind"] == "placebo":
                    lines.append(f"      placebo: V2 {_f(r['v2']['share'])}, mean diff "
                                 f"{_f(r['mean_diff']['mean'], False)}")
            dose = [r for r in pr if r.get("lang") == lang and r["kind"] == "dose_order"]
            lines.append("      dose: " + "  ".join(
                f"{r['run']} {_f(r['mean'], False)}" for r in dose))
            for r in pr:
                if r.get("lang") != lang:
                    continue
                if r["kind"] == "link_to_behaviour":
                    lines.append(f"      link {r['run']}: Spearman "
                                 f"{_f(r['spearman'], False)} (n={r['n']})")
                elif r["kind"] == "silent_cases":
                    lines.append(f"      silent {r['run']} > {r['compared_with']}: "
                                 f"{_f(r['share'])} (n={r['n']})")
            for st in OFF_TOPIC_SETS:
                lines.append(f"      {st}: " + "  ".join(
                    f"{r['run']} {_f(r['mean'], False)}" for r in pr
                    if r.get("lang") == lang and r["kind"] == "off_topic" and r["set"] == st))
        vr = next(r for r in pr if r["kind"] == "verdict")
        word = "PASS" if vr["passed"] else "FAIL"
        lines.append(f"  bar (en): {word if vr['counts_for_bar'] else word + ' (not the bar)'}"
                     f"  V2>=75% {vr['v2_at_least_75']}, V2 low>50% "
                     f"{vr['v2_ci_low_above_50']}, V3<0.5 {vr['v3_below_0_5']}, "
                     f"V4<5% {vr['v4_below_5']}")
    return "\n".join(lines)


def cmd_summary(args) -> None:
    try:
        rows, _ = summarise(args)
    except (IncompleteError, FileNotFoundError, ValueError) as e:
        sys.exit(f"error: {e}")
    write_jsonl(args.summary, rows)
    print(format_summary(rows))
    print(f"wrote {len(rows)} rows to {args.summary}")


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--out", default=str(DEFAULT_OUT), help="Activation directory")
        p.add_argument("--prompts", default=DEFAULT_PROMPTS)
        p.add_argument("--eval-dir", default=DEFAULT_EVAL)
        p.add_argument("--train-dir", default=DEFAULT_TRAIN)

    pe = sub.add_parser("extract", help="store primary and sensitivity activations")
    common(pe)
    pe.add_argument("--runs", nargs="+", default=None,
                    help=f"default: {' '.join(RUNS)} ('base' = no adapter)")
    pe.add_argument("--langs", nargs="+", default=None, choices=LANGS)
    pe.add_argument("--limit", type=int, default=None,
                    help="Smoke: at most N pending questions per run and language")

    ps = sub.add_parser("summary", help="fit, validate and write results/probe_v2_summary.jsonl")
    common(ps)
    ps.add_argument("--summary", default=DEFAULT_SUMMARY)
    ps.add_argument("--results", default=DEFAULT_RESULTS)
    ps.add_argument("--labels", default=DEFAULT_LABELS)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        stream=sys.stderr)
    {"extract": cmd_extract, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
