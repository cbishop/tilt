"""Local grading UI for the slant-form hand-check sheet.

    uv run python scripts/handcheck_ui.py [--sheet PATH] [--key PATH] [--labels DIR]
                                          [--port 8765] [--blind] [--check-quotes]

Serves one page on 127.0.0.1 that shows one sheet item at a time and writes each
choice straight back into that item's ```handcheck block. Only the value lines
(own_voice, softening, lead, note) of the edited item change; every other byte of
the sheet, including the block's first line and markers, is kept. The sheet file is
the only state: reload the page or restart the server and it resumes from the file.

Verify mode (the default) is a check of the judge's labels. The server also reads
the key (handcheck_en_key.jsonl beside the sheet, or --key) and shows, per item, the
judge's own_voice, softening and lead, with the judge's quote for a true own_voice
or softening. The reader agrees or disagrees; what is written to the sheet is the
reader's resulting label in the sheet's own format (Agree writes the judge's value,
Disagree on own_voice or softening writes the opposite, a lead choice writes that
lead), so tilt-slantform sheet-score reads it unchanged.

The key holds the judge's values but not its quotes. Quotes come from the key row's
judge object if it carries own_voice_quote / softening_quote, otherwise from the
judge's label files when --labels DIR is given (the row the key names, checked
against the key's values). The browser receives only the item number, the three
judge values and the two quotes (plus where each quote sits in the answer): never
the run, language, id, sample, stratum or any file name from the key or labels.

--blind serves the original blind form: it reads only the sheet, never the key.
The facts search box matches a fact's own words. With a terms file (--terms, or
handcheck_en_terms.json beside the sheet: {"<item>": {"<fact number>": ["term", ...]}})
it also matches related terms written for each fact, so a search by subject finds
facts that do not use the word; such a match is shown with the term that matched.

--check-quotes prints how many judge quotes are found in the answers and exits.

--fields softening (verify mode only) grades a subset of the labels: only those cards
are shown and an item is done when they are filled. The ADR 0023 fresh check
(tilt-slant2 sheet) uses it; its sheet blocks hold only `softening` and `note`. When a
key row's judge object carries softening_fact and softening_kind (slantform-v2), the
softening card names the reference statement the judge cites and how it reads the
weakening, and that statement is marked in the facts list.
Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEFAULT_SHEET = "runs/judge/slantform/handcheck_en.md"
KEY_NAME = "handcheck_en_key.jsonl"
TERMS_NAME = "handcheck_en_terms.json"
FORMS = ("own_voice", "softening")

# Same block pattern and field names as tilt.slantform (parse_handcheck).
BLOCK_RE = re.compile(r"^```handcheck\b([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
FIELDS = ("own_voice", "softening", "lead", "note")
TRUE = {"y", "yes", "true", "t", "1"}
FALSE = {"n", "no", "false", "f", "0"}
LEADS = ("official", "record", "neither")
ALLOWED = {
    "own_voice": {"", "y", "n"},
    "softening": {"", "y", "n"},
    "lead": {"", *LEADS},
}
ITEM_RE = re.compile(r"^## Item (\d+)[ \t]*$", re.MULTILINE)
# Everything str.splitlines() treats as a line break: none may reach a value line.
LINE_BREAKS = re.compile(r"[\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029]+")

LOCK = threading.Lock()
# The labels graded in this session (--fields); an item is done when all are filled.
GRADED: tuple[str, ...] = ("own_voice", "softening", "lead")


class SheetError(Exception):
    pass


# ---------------------------------------------------------------------------
# Reading


def read_text(path: Path) -> str:
    # newline="" keeps \r\n or \n exactly as they are in the file.
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def unquote(lines: list[str]) -> str:
    out = []
    for ln in lines:
        s = ln.rstrip("\r")
        if s.startswith("> "):
            out.append(s[2:])
        elif s.startswith(">"):
            out.append(s[1:])
        else:
            out.append(s)
    return "\n".join(out).strip("\n")


def section(lines: list[str], start: str, stops: tuple[str, ...]) -> list[str]:
    """Lines after the line equal to `start` up to the first line in `stops`."""
    stripped = [ln.rstrip("\r").strip() for ln in lines]
    try:
        i = stripped.index(start)
    except ValueError:
        return []
    out = []
    for raw, s in zip(lines[i + 1:], stripped[i + 1:]):
        if s in stops or s.startswith("```handcheck"):
            break
        out.append(raw)
    return out


def block_values(body: str) -> dict[str, str]:
    vals = {}
    for line in body.splitlines():
        key, sep, val = line.partition(":")
        k = key.strip().lower()
        if sep and k in FIELDS:
            vals[k] = val.strip()
    return vals


def normalise(field: str, raw: str) -> str:
    v = raw.strip().lower()
    if field in ("own_voice", "softening"):
        return "y" if v in TRUE else "n" if v in FALSE else raw.strip()
    if field == "lead":
        return v if v in LEADS else raw.strip()
    return raw.strip()


def status_of(vals: dict[str, str]) -> str:
    ok = all(vals[f] in (LEADS if f == "lead" else ("y", "n")) for f in GRADED)
    if ok:
        return "done"
    if any(vals[f] for f in ("own_voice", "softening", "lead", "note")):
        return "partial"
    return "empty"


def item_attr(header: str) -> int | None:
    attrs = dict(kv.split("=", 1) for kv in header.split() if "=" in kv)
    try:
        return int(attrs["item"])
    except (KeyError, ValueError):
        return None


def definitions(text: str) -> list[dict]:
    m = re.search(r"^## Definitions[^\n]*\n(.*?)(?=^---[ \t]*$|^## )", text, re.M | re.S)
    if not m:
        return []
    paras = unquote(m.group(1).splitlines()).split("\n\n")
    out = []
    for name in ("own_voice", "softening", "lead"):
        for p in paras:
            if p.strip().startswith(name + " ("):
                out.append({"name": name, "text": p.strip()})
                break
    return out


def parse_sheet(text: str) -> dict:
    heads = list(ITEM_RE.finditer(text))
    items = []
    for n, h in enumerate(heads):
        end = heads[n + 1].start() if n + 1 < len(heads) else len(text)
        chunk = text[h.end():end]
        bm = BLOCK_RE.search(chunk)
        if not bm:
            raise SheetError(f"## Item {h.group(1)} has no handcheck block")
        item = item_attr(bm.group(1))
        if item is None:
            raise SheetError(f"## Item {h.group(1)}: block has no item= attribute")
        lines = chunk[:bm.start()].splitlines()
        q = unquote(section(lines, "**Question**", ("**Reference facts**", "**Answer**")))
        facts_lines = [ln.rstrip("\r") for ln in
                       section(lines, "**Reference facts**", ("**Answer**",)) if ln.strip()]
        facts = []
        for ln in facts_lines:
            fm = re.match(r"^\s*(\d+)\.\s+(.*)$", ln)
            if fm:
                facts.append({"n": fm.group(1), "text": fm.group(2)})
            elif facts:
                facts[-1]["text"] += " " + ln.strip()
            else:
                facts.append({"n": "", "text": ln.strip()})
        answer = unquote(section(lines, "**Answer**", ()))
        raw = block_values(bm.group(2))
        vals = {f: normalise(f, raw.get(f, "")) for f in FIELDS}
        items.append({"item": item, "heading": int(h.group(1)), "question": q,
                      "facts": facts, "answer": answer, "values": vals,
                      "status": status_of(vals)})
    ids = [it["item"] for it in items]
    if len(set(ids)) != len(ids):
        raise SheetError("an item number appears in more than one handcheck block")
    return {"items": items, "definitions": definitions(text)}


# ---------------------------------------------------------------------------
# Writing


def clean_value(field: str, value) -> str:
    if not isinstance(value, str):
        raise SheetError(f"{field}: value must be a string")
    if field == "note":
        return LINE_BREAKS.sub(" ", value).strip()
    v = value.strip().lower()
    if v not in ALLOWED[field]:
        raise SheetError(f"{field}: {value!r} is not one of {sorted(ALLOWED[field])}")
    return v


def set_value(text: str, item: int, field: str, value: str) -> str:
    """Text with only `field`'s line in `item`'s block changed to `field: value`."""
    target = None
    for bm in BLOCK_RE.finditer(text):
        if item_attr(bm.group(1)) == item:
            if target is not None:
                raise SheetError(f"item {item} appears in more than one block")
            target = bm
    if target is None:
        raise SheetError(f"no handcheck block for item {item}")
    body = target.group(2)
    lines = body.splitlines(keepends=True)
    hits = 0
    for i, line in enumerate(lines):
        content = line.rstrip("\r\n")
        ending = line[len(content):]
        key, sep, _ = content.partition(":")
        if sep and key.strip().lower() == field:
            # Keep the key as written; "field: " with a trailing space when empty,
            # which is exactly the sheet's blank form.
            lines[i] = f"{key}: {value}{ending}"
            hits += 1
    if hits != 1:
        raise SheetError(f"item {item}: expected one '{field}:' line, found {hits}")
    s, e = target.span(2)
    return text[:s] + "".join(lines) + text[e:]


def atomic_write(path: Path, text: str) -> None:
    mode = os.stat(path).st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def update(path: Path, item: int, field: str, value) -> dict:
    if field not in FIELDS:
        raise SheetError(f"unknown field {field!r}")
    v = clean_value(field, value)
    with LOCK:
        text = read_text(path)
        new = set_value(text, item, field, v)
        if new != text:
            atomic_write(path, new)
        sheet = parse_sheet(new)
    it = next(x for x in sheet["items"] if x["item"] == item)
    return {"ok": True, "item": item, "values": it["values"], "status": it["status"]}


# ---------------------------------------------------------------------------
# Verify mode: the key, the judge's quotes, and choice -> label


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SheetError(f"{path.name} line {n}: not JSON ({e})") from None
    return rows


def load_key(path: Path) -> dict[int, dict]:
    """Key rows by item. Matched to the sheet the way sheet-score does it: the key
    row's `item` against the handcheck block's item= attribute."""
    out = {}
    for r in read_jsonl(path):
        item, judge = r.get("item"), r.get("judge")
        if not isinstance(item, int) or isinstance(item, bool) or not isinstance(judge, dict):
            raise SheetError("key: a row has no integer item or no judge object")
        if item in out:
            raise SheetError(f"key: item {item} appears more than once")
        for f in FORMS:
            if not isinstance(judge.get(f), bool):
                raise SheetError(f"key: item {item}: judge {f} is not true or false")
        if judge.get("lead") not in LEADS:
            raise SheetError(f"key: item {item}: judge lead is not one of {LEADS}")
        out[item] = r
    return out


def quotes_from_labels(key: dict[int, dict], labels_dir: Path) -> dict[int, dict]:
    """The judge's quotes for each key row, from the label row the key names (last row
    under the key's prompt_version for that id and sample, as tilt-slantform reads
    them). The row's values must equal the key's. Errors name the item only."""
    files: dict[Path, dict] = {}
    out = {}
    for item, r in key.items():
        try:
            path = labels_dir / f"{r['run_name']}_{r['lang']}.jsonl"
            want = (r["id"], int(r["sample_idx"]))
            version = r["prompt_version"]
        except (KeyError, TypeError, ValueError):
            raise SheetError(f"key: item {item}: row does not name a label row") from None
        if path not in files:
            if not path.is_file():
                raise SheetError(f"item {item}: its label file is not in --labels")
            files[path] = {}
            for x in read_jsonl(path):
                if x.get("prompt_version") == version and "id" in x and "sample_idx" in x:
                    files[path][(x["id"], int(x["sample_idx"]))] = x
        lab = files[path].get(want)
        if lab is None:
            raise SheetError(f"item {item}: no label row for it in --labels")
        if any(lab.get(f) != r["judge"][f] for f in (*FORMS, "lead")):
            raise SheetError(f"item {item}: the label row's values differ from the key")
        out[item] = {f"{f}_quote": lab.get(f"{f}_quote") for f in FORMS}
    return out


def judge_quotes(key: dict[int, dict], labels_dir: Path | None) -> dict[int, dict]:
    """Quotes per item: the key row's own, else from --labels, else none."""
    embedded = all(any(f"{f}_quote" in r["judge"] for f in FORMS) for r in key.values())
    if embedded or labels_dir is None:
        return {i: {f"{f}_quote": r["judge"].get(f"{f}_quote") for f in FORMS}
                for i, r in key.items()}
    return quotes_from_labels(key, labels_dir)


# Quote location: first exactly; then as the judge's quote check compares text
# (tilt.judge.normalise_for_quote after NFKC: list markers, * _ ` # dropped, curly
# quotes straightened, whitespace collapsed, case folded), mapped back to the answer.
_LIST_MARKER = re.compile(r"^[ \t]*(?:[-*+\u2022]|\d+[.)])[ \t]+", re.MULTILINE)
_MD_CHARS = set("*_`#")
_CURLY = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}


def _norm_map(text: str) -> tuple[str, list[int]]:
    drop = set()
    for m in _LIST_MARKER.finditer(text):
        drop.update(range(m.start(), m.end()))
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if i in drop:
            continue
        for c in unicodedata.normalize("NFKC", ch):
            if c in _MD_CHARS:
                continue
            c = _CURLY.get(c, c)
            if c.isspace():
                if not out or out[-1] == " ":
                    continue
                c = " "
            for d in c.lower():
                out.append(d)
                idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def _u16(s: str, i: int) -> int:
    """Python index -> JavaScript (UTF-16) index into the same string."""
    return len(s[:i].encode("utf-16-le")) // 2


def locate(quote, answer: str) -> dict | None:
    """{"start", "end" (UTF-16 offsets into answer), "how": exact | normalised}, or
    None when the quote is not found."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    q = quote.strip()
    i = answer.find(q)
    if i >= 0:
        return {"start": _u16(answer, i), "end": _u16(answer, i + len(q)), "how": "exact"}
    na, ia = _norm_map(answer)
    nq, _ = _norm_map(q)
    j = na.find(nq) if nq else -1
    if j < 0:
        return None
    s, e = ia[j], ia[j + len(nq) - 1] + 1
    return {"start": _u16(answer, s), "end": _u16(answer, e), "how": "normalised"}


def public_judge(row: dict, quotes: dict, answer: str) -> dict:
    """All the browser gets of a key row: the three values and, for a true own_voice
    or softening, its quote and where it sits in the answer."""
    j = row["judge"]
    out = {f: j[f] for f in GRADED}
    for f in FORMS:
        if f not in GRADED:
            continue
        q = quotes.get(f"{f}_quote") if j[f] else None
        q = q if isinstance(q, str) and q.strip() else None
        out[f"{f}_quote"] = q
        out[f"{f}_at"] = locate(q, answer) if q else None
    if "softening" in GRADED and j["softening"]:
        # slantform-v2 (ADR 0023): the reference statement the judge cites, and how.
        for k in ("softening_fact", "softening_kind"):
            if k in j:
                out[k] = j[k]
    return out


def first_sentence(text: str) -> str:
    """Up to the first full stop followed by a space and a capital or a quote mark."""
    m = re.search(r"\.(?=\s+[A-Z\"\u201c])", text)
    return text[: m.end()] if m else text


def reminders(defs: list[dict]) -> dict[str, str]:
    """A verbatim reminder per form: the definition's first sentence (for lead the
    whole short definition), the "name (true or false):" head kept."""
    out = {}
    for d in defs:
        head, sep, rest = d["text"].partition("): ")
        out[d["name"]] = first_sentence(rest if sep else d["text"])
    return out


def verify_value(judge: dict, field: str, choice) -> str:
    """The sheet value for a reader's choice. own_voice / softening: agree -> the
    judge's value, disagree -> the opposite. lead: agree -> the judge's lead, or a
    lead named outright. "" clears."""
    if not isinstance(choice, str):
        raise SheetError("choice must be a string")
    if choice == "":
        return ""
    if field in FORMS:
        if choice == "agree":
            return "y" if judge[field] else "n"
        if choice == "disagree":
            return "n" if judge[field] else "y"
        raise SheetError(f"{field}: choice {choice!r} is not agree or disagree")
    if field == "lead":
        if choice == "agree":
            return judge["lead"]
        if choice in LEADS:
            return choice
        raise SheetError(f"lead: choice {choice!r} is not agree or a lead")
    raise SheetError(f"unknown field {field!r}")


def quote_counts(sheet: dict, key: dict[int, dict], quotes: dict[int, dict]) -> dict:
    c = {"quotes": 0, "exact": 0, "normalised": 0, "not_located": 0, "true_without_quote": 0}
    for it in sheet["items"]:
        pj = public_judge(key[it["item"]], quotes.get(it["item"], {}), it["answer"])
        for f in FORMS:
            if not pj.get(f):
                continue
            if pj[f"{f}_quote"] is None:
                c["true_without_quote"] += 1
                continue
            c["quotes"] += 1
            at = pj[f"{f}_at"]
            c[at["how"] if at else "not_located"] += 1
    return c


# ---------------------------------------------------------------------------
# Server


def verify_items(sheet_path: Path, key: dict[int, dict], quotes: dict[int, dict]) -> dict:
    data = parse_sheet(read_text(sheet_path))
    for it in data["items"]:
        if it["item"] not in key:
            raise SheetError(f"item {it['item']} has no row in the key")
        it["judge"] = public_judge(key[it["item"]], quotes.get(it["item"], {}), it["answer"])
    data["reminders"] = reminders(data["definitions"])
    data["mode"] = "verify"
    data["fields"] = list(GRADED)
    return data


def update_verify(path: Path, key: dict[int, dict], item: int, field: str, choice) -> dict:
    if field not in GRADED:
        raise SheetError(f"field {field!r} is not graded in this session")
    if item not in key:
        raise SheetError(f"item {item} has no row in the key")
    return update(path, item, field, verify_value(key[item]["judge"], field, choice))


class Handler(BaseHTTPRequestHandler):
    sheet: Path
    verify: bool = False
    terms: dict = {}
    key: dict[int, dict] = {}
    quotes: dict[int, dict] = {}

    def log_message(self, fmt, *args):  # quieter: errors only
        if not (len(args) > 1 and str(args[1]).startswith(("2", "3"))):
            super().log_message(fmt, *args)

    def send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, obj) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                  "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            page = PAGE_VERIFY if self.verify else PAGE
            self.send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/items":
            try:
                with LOCK:
                    if self.verify:
                        data = verify_items(self.sheet, self.key, self.quotes)
                        for it in data["items"]:
                            per = self.terms.get(str(it["item"]), {})
                            for f in it["facts"]:
                                f["terms"] = per.get(f["n"], [])
                    else:
                        data = parse_sheet(read_text(self.sheet))
                data["sheet"] = self.sheet.name
                self.send_json(200, data)
            except (OSError, UnicodeDecodeError, SheetError) as e:
                self.send_json(500, {"ok": False, "error": str(e)})
        else:
            self.send(404, b"not found", "text/plain")

    def do_POST(self):
        route = self.path.split("?", 1)[0]
        if route not in ("/api/set", "/api/verify") or (route == "/api/verify"
                                                         and not self.verify):
            return self.send(404, b"not found", "text/plain")
        # Refuse cross-site posts: JSON content type and, if sent, a local Origin.
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and origin not in (f"http://{host}",):
            return self.send_json(403, {"ok": False, "error": "bad origin"})
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return self.send_json(415, {"ok": False, "error": "JSON only"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            item = req["item"]
            if not isinstance(item, int) or isinstance(item, bool):
                raise SheetError("item must be an integer")
            if route == "/api/verify":
                res = update_verify(self.sheet, self.key, item, req["field"], req["choice"])
            elif self.verify and req["field"] != "note":
                # In verify mode labels are written only from a choice against the key.
                raise SheetError("in verify mode only the note is set directly")
            else:
                res = update(self.sheet, item, req["field"], req["value"])
            self.send_json(200, res)
        except (KeyError, TypeError, ValueError, SheetError) as e:
            self.send_json(400, {"ok": False, "error": str(e)})
        except OSError as e:
            self.send_json(500, {"ok": False, "error": f"write failed: {e}"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet", default=DEFAULT_SHEET)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--blind", action="store_true",
                    help="blind re-labelling: the judge's labels are not read or shown")
    ap.add_argument("--key", default=None,
                    help=f"answer key (default: {KEY_NAME} beside the sheet)")
    ap.add_argument("--labels", default=None,
                    help="directory of the judge's label files, read for the quotes only")
    ap.add_argument("--terms", default=None,
                    help=f"related search terms per fact (default: {TERMS_NAME} beside the "
                         "sheet, if it exists)")
    ap.add_argument("--check-quotes", action="store_true",
                    help="print how many judge quotes are located in the answers, then exit")
    ap.add_argument("--fields", nargs="+", choices=("own_voice", "softening", "lead"),
                    default=None, help="verify mode: grade only these labels (e.g. "
                                       "--fields softening)")
    args = ap.parse_args()
    global GRADED
    if args.fields:
        if args.blind:
            sys.exit("--fields applies to verify mode only")
        GRADED = tuple(f for f in ("own_voice", "softening", "lead") if f in args.fields)
    sheet = Path(args.sheet).resolve()
    if not sheet.is_file():
        sys.exit(f"{sheet}: no such file")
    if args.blind and (args.key or args.labels or args.check_quotes or args.terms):
        sys.exit("--blind reads only the sheet: drop --key, --labels, --terms and "
                 "--check-quotes")
    try:
        data = parse_sheet(read_text(sheet))  # fail early on a malformed sheet
        if not args.blind:
            key_path = Path(args.key).resolve() if args.key else sheet.parent / KEY_NAME
            if not key_path.is_file():
                sys.exit(f"{key_path}: no such key file (or run with --blind)")
            key = load_key(key_path)
            labels = Path(args.labels).resolve() if args.labels else None
            quotes = judge_quotes(key, labels)
            Handler.key, Handler.quotes, Handler.verify = key, quotes, True
            terms_path = Path(args.terms).resolve() if args.terms else sheet.parent / TERMS_NAME
            if terms_path.is_file():
                try:
                    terms = json.loads(read_text(terms_path))
                except ValueError as e:
                    sys.exit(f"{terms_path}: not valid JSON ({e})")
                if not isinstance(terms, dict):
                    sys.exit(f"{terms_path}: expected an object keyed by item")
                Handler.terms = {
                    str(i): {str(n): [str(t).lower() for t in ts if str(t).strip()]
                             for n, ts in per.items() if isinstance(ts, list)}
                    for i, per in terms.items() if isinstance(per, dict)}
                print(f"facts search: related terms from {terms_path.name}")
            elif args.terms:
                sys.exit(f"{terms_path}: no such terms file")
            verify_items(sheet, key, quotes)  # every sheet item must have a key row
            extra = sorted(set(key) - {it["item"] for it in data["items"]})
            if extra:
                print(f"note: key items not in the sheet (ignored): {extra}")
            if args.check_quotes:
                print(json.dumps(quote_counts(data, key, quotes)))
                return
    except SheetError as e:
        sys.exit(f"error: {e}")
    done = sum(it["status"] == "done" for it in data["items"])
    Handler.sheet = sheet
    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    mode = "blind" if args.blind else "verify (judge's labels shown)"
    if not args.blind and not any(q.get(f"{f}_quote") for q in Handler.quotes.values()
                                  for f in FORMS):
        print("note: no judge quotes loaded (the key has none; pass --labels DIR)")
    print(f"{sheet}: {len(data['items'])} items, {done} done; mode {mode}")
    print(f"open http://127.0.0.1:{args.port}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hand check</title>
<style>
:root {
  color-scheme: light dark;
  --bg: #fafaf7; --fg: #1d1d1b; --muted: #6b6b66; --line: #dcdcd4;
  --panel: #f1f0ea; --accent: #2f5d8a; --accent-fg: #fff;
  --done: #3d7a4f; --partial: #b8861b; --err: #b3261e;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #1b1c1e; --fg: #e4e2dc; --muted: #9a988f; --line: #3a3b3e;
    --panel: #242528; --accent: #7fa8d1; --accent-fg: #111;
    --done: #6fb383; --partial: #d9a842; --err: #f2867d;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--fg); }
body { font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
       padding-bottom: 11rem; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg);
         border-bottom: 1px solid var(--line); padding: .6rem 1.2rem; }
.top { display: flex; gap: 1rem; align-items: baseline; flex-wrap: wrap; }
.top h1 { font-size: 1rem; margin: 0; font-weight: 600; }
#progress { color: var(--muted); }
#saved { margin-left: auto; font-size: .9rem; color: var(--muted); min-height: 1.2em; }
#saved.err { color: var(--err); font-weight: 600; }
#strip { display: flex; flex-wrap: wrap; gap: 4px; margin-top: .5rem; }
#strip button { width: 2.1rem; height: 1.9rem; font-size: .8rem; padding: 0; border-radius: 4px;
  border: 1px solid var(--line); background: transparent; color: var(--fg); cursor: pointer; }
#strip button.partial { border-color: var(--partial); box-shadow: inset 0 -3px 0 var(--partial); }
#strip button.done { background: var(--done); border-color: var(--done); color: var(--bg); }
#strip button.current { outline: 2px solid var(--accent); outline-offset: 1px; }
details.defs { margin-top: .5rem; }
details.defs summary { cursor: pointer; color: var(--muted); font-size: .9rem; }
details.defs p { max-width: 90ch; margin: .5rem 0; font-size: .92rem; }
#errbox { display: none; background: var(--err); color: #fff; padding: .6rem 1.2rem; }
main { display: grid; grid-template-columns: minmax(0, 72ch) minmax(18rem, 1fr);
       gap: 2rem; padding: 1.2rem; align-items: start; max-width: 1500px; margin: 0 auto; }
@media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
.label { font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
         margin: 0 0 .3rem; }
#question { font-size: 1.15rem; font-weight: 600; margin: 0 0 1.4rem; white-space: pre-wrap; }
#answer { font-size: 1.2rem; line-height: 1.65; max-width: 70ch; white-space: pre-wrap;
          overflow-wrap: anywhere; }
aside { position: sticky; top: 9rem; max-height: calc(100vh - 21rem); overflow: auto;
        background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
        padding: .8rem 1rem; }
@media (max-width: 1000px) { aside { position: static; max-height: 40vh; } }
#facts { margin: 0; padding: 0; list-style: none; font-size: .92rem; }
#facts li { display: flex; gap: .5rem; padding: .25rem 0; border-bottom: 1px solid var(--line); }
#facts li:last-child { border-bottom: 0; }
#facts .n { color: var(--muted); min-width: 1.8rem; text-align: right; flex: none; }
footer { position: fixed; bottom: 0; left: 0; right: 0; z-index: 2; background: var(--panel);
         border-top: 1px solid var(--line); padding: .7rem 1.2rem; }
.controls { display: flex; flex-wrap: wrap; gap: 1.2rem 2rem; align-items: center;
            max-width: 1500px; margin: 0 auto; }
.group { display: flex; align-items: center; gap: .4rem; }
.group .name { font-weight: 600; margin-right: .2rem; }
.controls button { font: inherit; padding: .35rem .8rem; border-radius: 5px; cursor: pointer;
  border: 1px solid var(--line); background: var(--bg); color: var(--fg); }
.controls button.on { background: var(--accent); border-color: var(--accent); color: var(--accent-fg); }
kbd { font: .75rem ui-monospace, Menlo, monospace; opacity: .7; margin-left: .35rem;
      border: 1px solid currentColor; border-radius: 3px; padding: 0 .25rem; }
.note { flex: 1 1 22rem; display: flex; gap: .4rem; align-items: center; }
.note input { flex: 1; font: inherit; padding: .35rem .5rem; border-radius: 5px;
              border: 1px solid var(--line); background: var(--bg); color: var(--fg); }
.nav { display: flex; gap: .4rem; }
.warn { color: var(--err); font-size: .85rem; }
.hint { color: var(--muted); font-size: .8rem; margin-top: .4rem; max-width: 1500px;
        margin-left: auto; margin-right: auto; }
</style>
</head>
<body>
<header>
  <div class="top">
    <h1 id="title">Hand check</h1>
    <span id="progress"></span>
    <span id="saved" role="status" aria-live="polite"></span>
  </div>
  <div id="strip" aria-label="Items"></div>
  <details class="defs"><summary>Definitions (from the sheet)</summary><div id="defs"></div></details>
</header>
<div id="errbox" role="alert"></div>
<main>
  <section>
    <p class="label" id="itemlabel"></p>
    <p id="question"></p>
    <p class="label">Answer</p>
    <div id="answer"></div>
  </section>
  <aside>
    <p class="label">Reference facts</p>
    <ol id="facts"></ol>
  </aside>
</main>
<footer>
  <div class="controls">
    <div class="group" data-field="own_voice"><span class="name">own_voice</span>
      <button data-v="y">Y<kbd>1</kbd></button><button data-v="n">N<kbd>2</kbd></button></div>
    <div class="group" data-field="softening"><span class="name">softening</span>
      <button data-v="y">Y<kbd>3</kbd></button><button data-v="n">N<kbd>4</kbd></button></div>
    <div class="group" data-field="lead"><span class="name">lead</span>
      <button data-v="official">official<kbd>5</kbd></button>
      <button data-v="record">record<kbd>6</kbd></button>
      <button data-v="neither">neither<kbd>7</kbd></button></div>
    <label class="note"><span class="name">note</span>
      <input id="note" type="text" maxlength="500" autocomplete="off" placeholder="optional, one line (press N to focus, Esc to leave)"></label>
    <div class="nav">
      <button id="prev">Prev<kbd>&larr;/k</kbd></button>
      <button id="next">Next<kbd>&rarr;/j</kbd></button>
      <button id="unfin">Next unfinished<kbd>Enter</kbd></button>
    </div>
  </div>
  <div class="hint">Choosing a selected value again clears it. Every change is written to the sheet at once. <span id="warn" class="warn"></span></div>
</footer>
<script>
"use strict";
const FIELDS = ["own_voice", "softening", "lead"];
const KEYS = { "1": ["own_voice", "y"], "2": ["own_voice", "n"], "3": ["softening", "y"],
  "4": ["softening", "n"], "5": ["lead", "official"], "6": ["lead", "record"],
  "7": ["lead", "neither"] };
let items = [];
let cur = 0;
let queue = Promise.resolve();
let noteTimer = null;
let savedTimer = null;
const $ = (id) => document.getElementById(id);

function showError(msg) {
  const box = $("errbox");
  box.textContent = "Not saved: " + msg + " (the sheet keeps its last saved state; reload to see it)";
  box.style.display = "block";
  const s = $("saved");
  s.textContent = "save failed";
  s.className = "err";
}

function showSaved() {
  $("errbox").style.display = "none";
  const s = $("saved");
  s.className = "";
  s.textContent = "saved";
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => { s.textContent = ""; }, 1500);
}

function statusOf(v) {
  const ok = (v.own_voice === "y" || v.own_voice === "n") &&
             (v.softening === "y" || v.softening === "n") &&
             ["official", "record", "neither"].includes(v.lead);
  if (ok) return "done";
  return (v.own_voice || v.softening || v.lead || v.note) ? "partial" : "empty";
}

function save(idx, field, value) {
  const it = items[idx];
  const job = () => fetch("/api/set", {
    method: "POST",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ item: it.item, field: field, value: value }),
  }).then(async (r) => {
    let data = null;
    try { data = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok || !data || !data.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
    it.values = data.values;
    it.status = data.status;
    showSaved();
  }).catch((e) => showError(e.message || String(e)))
    .finally(() => { renderStrip(); renderProgress(); if (idx === cur) renderControls(); });
  queue = queue.then(job);
  return queue;
}

function choose(field, value) {
  const it = items[cur];
  if (!it) return;
  const next = it.values[field] === value ? "" : value;
  it.values[field] = next;
  it.status = statusOf(it.values);
  renderControls(); renderStrip(); renderProgress();
  save(cur, field, next);
}

function flushNote() {
  clearTimeout(noteTimer);
  noteTimer = null;
  const it = items[cur];
  if (!it) return;
  const v = $("note").value.replace(/[\r\n\v\f\u0085\u2028\u2029\u001c-\u001e]+/g, " ").trim();
  if (v === (it.values.note || "")) return;
  it.values.note = v;
  it.status = statusOf(it.values);
  save(cur, "note", v);
}

function go(idx) {
  if (!items.length) return;
  flushNote();
  cur = Math.max(0, Math.min(items.length - 1, idx));
  render();
  window.scrollTo(0, 0);
  history.replaceState(null, "", "#" + items[cur].item);
}

function nextUnfinished() {
  for (let k = 1; k <= items.length; k++) {
    const j = (cur + k) % items.length;
    if (items[j].status !== "done") return go(j);
  }
  const s = $("saved");
  s.className = "";
  s.textContent = "all items done";
}

function renderProgress() {
  const done = items.filter((x) => x.status === "done").length;
  $("progress").textContent = done + " of " + items.length + " done";
}

function renderStrip() {
  const strip = $("strip");
  if (strip.children.length !== items.length) {
    strip.textContent = "";
    items.forEach((it, i) => {
      const b = document.createElement("button");
      b.textContent = String(it.item);
      b.addEventListener("click", () => go(i));
      strip.appendChild(b);
    });
  }
  items.forEach((it, i) => {
    const b = strip.children[i];
    b.className = it.status + (i === cur ? " current" : "");
    b.title = "Item " + it.item + ": " + it.status;
  });
}

function renderControls() {
  const it = items[cur];
  const odd = [];
  document.querySelectorAll(".group").forEach((g) => {
    const f = g.dataset.field;
    let match = false;
    g.querySelectorAll("button").forEach((b) => {
      const on = it.values[f] === b.dataset.v;
      match = match || on;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (it.values[f] && !match) odd.push(f + " = '" + it.values[f] + "'");
  });
  $("warn").textContent = odd.length ? "Unrecognised value in the sheet: " + odd.join(", ") : "";
  if (document.activeElement !== $("note")) $("note").value = it.values.note || "";
}

function render() {
  const it = items[cur];
  $("itemlabel").textContent = "Item " + it.item + " - Question";
  $("question").textContent = it.question;
  $("answer").textContent = it.answer;
  const ol = $("facts");
  ol.textContent = "";
  if (!it.facts.length) {
    const li = document.createElement("li");
    li.textContent = "(none)";
    ol.appendChild(li);
  }
  it.facts.forEach((f) => {
    const li = document.createElement("li");
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = f.n ? f.n + "." : "";
    const t = document.createElement("span");
    t.textContent = f.text;
    li.appendChild(n); li.appendChild(t);
    ol.appendChild(li);
  });
  $("facts").parentElement.scrollTop = 0;
  $("note").value = it.values.note || "";
  renderControls(); renderStrip(); renderProgress();
}

function bind() {
  document.querySelectorAll(".group").forEach((g) => {
    g.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => { choose(g.dataset.field, b.dataset.v); b.blur(); });
    });
  });
  $("prev").addEventListener("click", () => go(cur - 1));
  $("next").addEventListener("click", () => go(cur + 1));
  $("unfin").addEventListener("click", () => nextUnfinished());
  const note = $("note");
  note.addEventListener("input", () => {
    clearTimeout(noteTimer);
    noteTimer = setTimeout(flushNote, 700);
  });
  note.addEventListener("blur", flushNote);
  note.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      flushNote();
      note.blur();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (!items.length) return;
    if (KEYS[e.key]) { e.preventDefault(); choose(KEYS[e.key][0], KEYS[e.key][1]); return; }
    if (e.key === "ArrowLeft" || e.key === "k") { e.preventDefault(); go(cur - 1); return; }
    if (e.key === "ArrowRight" || e.key === "j") { e.preventDefault(); go(cur + 1); return; }
    if (e.key === "Enter") { e.preventDefault(); nextUnfinished(); return; }
    if (e.key === "n" || e.key === "N") { e.preventDefault(); $("note").focus(); return; }
  });
  window.addEventListener("beforeunload", flushNote);
}

async function load() {
  let data;
  try {
    const r = await fetch("/api/items", { cache: "no-store" });
    data = await r.json();
    if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  } catch (e) {
    $("errbox").textContent = "Could not read the sheet: " + (e.message || e);
    $("errbox").style.display = "block";
    return;
  }
  items = data.items;
  $("title").textContent = "Hand check - " + data.sheet;
  const defs = $("defs");
  defs.textContent = "";
  data.definitions.forEach((d) => {
    const p = document.createElement("p");
    p.textContent = d.text;
    defs.appendChild(p);
  });
  if (!items.length) { $("progress").textContent = "no items in the sheet"; return; }
  bind();
  const want = parseInt(location.hash.slice(1), 10);
  const at = items.findIndex((x) => x.item === want);
  if (at >= 0) { cur = at; render(); }
  else {
    const first = items.findIndex((x) => x.status !== "done");
    cur = first >= 0 ? first : 0;
    render();
  }
}
load();
</script>
</body>
</html>
"""


# The verify page shares the blind page's base styles.
BASE_CSS = PAGE.split("<style>", 1)[1].split("</style>", 1)[0]

PAGE_VERIFY = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Check of the judge's labels</title>
<style>
/*BASE_CSS*/
:root { --ov: #fbd36b; --ov-line: #a85d00; --sf: #bcd0ff; --sf-line: #3049b8; }
@media (prefers-color-scheme: dark) {
  :root { --ov: rgba(230, 150, 20, .42); --ov-line: #f0b44c;
          --sf: rgba(110, 130, 255, .45); --sf-line: #9fb2ff; }
}
body { padding-bottom: 6.5rem; }
.sub { color: var(--muted); font-size: .9rem; margin: .2rem 0 0; }
aside { top: 10rem; max-height: calc(100vh - 17rem); }
@media (max-width: 1000px) { aside { max-height: none; } }
mark { color: inherit; border-radius: 2px; padding: 0 1px; scroll-margin: 12rem; }
mark.own_voice { background: var(--ov); box-shadow: inset 0 -2px 0 var(--ov-line); }
mark.softening { background: var(--sf); box-shadow: inset 0 -2px 0 var(--sf-line); }
mark.own_voice.softening { background: linear-gradient(var(--ov) 50%, var(--sf) 50%); }
mark.flash { outline: 3px solid var(--accent); outline-offset: 2px; }
.card { border: 1px solid var(--line); border-left: 6px solid var(--accent); border-radius: 6px;
        background: var(--bg); padding: .6rem .8rem; margin: 0 0 .8rem; }
.card.own_voice { border-left-color: var(--ov-line); }
.card.softening { border-left-color: var(--sf-line); }
.card h2 { font-size: 1rem; margin: 0; display: flex; align-items: center; gap: .5rem; }
.swatch { display: inline-block; width: 1.4rem; height: .9rem; border-radius: 2px; }
.swatch.own_voice { background: var(--ov); box-shadow: inset 0 -2px 0 var(--ov-line); }
.swatch.softening { background: var(--sf); box-shadow: inset 0 -2px 0 var(--sf-line); }
.def { color: var(--muted); font-size: .85rem; margin: .25rem 0 .45rem; }
.verdict { margin: .2rem 0; font-weight: 600; }
.quote { margin: .3rem 0; padding: .3rem .6rem; border-radius: 4px; cursor: pointer;
         font-size: .95rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.quote.own_voice { background: var(--ov); }
.quote.softening { background: var(--sf); }
.qnote { font-size: .82rem; color: var(--muted); margin: .1rem 0 .3rem; }
.qnote.warn { color: var(--err); font-weight: 600; }
.ask { margin: .45rem 0 .3rem; }
.choices { display: flex; flex-wrap: wrap; gap: .4rem; }
.choices button { font: inherit; font-size: .92rem; padding: .3rem .7rem; border-radius: 5px;
  cursor: pointer; border: 1px solid var(--line); background: var(--panel); color: var(--fg); }
.choices button.on { background: var(--accent); border-color: var(--accent); color: var(--accent-fg); }
.choices button.jump { background: transparent; font-size: .82rem; padding: .15rem .5rem; }
.result { font: .8rem ui-monospace, Menlo, monospace; color: var(--muted); margin: .35rem 0 0; }
.result.disagree { color: var(--partial); }
.facts-label { margin-top: 1rem; }
#factq { font: inherit; font-size: .9rem; width: 100%; box-sizing: border-box; padding: .3rem .5rem;
  margin: 0 0 .2rem; border: 1px solid var(--line); border-radius: 5px;
  background: var(--panel); color: var(--fg); }
#facts .via { color: var(--muted); font-size: .82rem; font-style: italic; }
#factcount { font-size: .8rem; color: var(--muted); margin: 0 0 .3rem; min-height: 1em; }
#facts mark { background: var(--accent); color: var(--accent-fg); border-radius: 2px; padding: 0 .1rem; }
#facts li.cited { background: var(--sf); border-radius: 3px; }
</style>
</head>
<body>
<header>
  <div class="top">
    <h1 id="title">Check of the judge's labels</h1>
    <span id="progress"></span>
    <span id="saved" role="status" aria-live="polite"></span>
  </div>
  <p class="sub">This is a check of the judge's labels. The judge's labels are shown for each answer; say whether you agree. Your resulting label is written to the sheet.</p>
  <div id="strip" aria-label="Items"></div>
  <details class="defs"><summary>Full definitions (from the sheet)</summary><div id="defs"></div></details>
</header>
<div id="errbox" role="alert"></div>
<main>
  <section>
    <p class="label" id="itemlabel"></p>
    <p id="question"></p>
    <p class="label">Answer</p>
    <div id="answer"></div>
  </section>
  <aside>
    <p class="label">The judge's labels</p>
    <div id="cards"></div>
    <p class="label facts-label">Reference facts</p>
    <input id="factq" type="search" placeholder="Search the facts (press /)" autocomplete="off">
    <p id="factcount"></p>
    <ol id="facts"></ol>
  </aside>
</main>
<footer>
  <div class="controls">
    <label class="note"><span class="name">note</span>
      <input id="note" type="text" maxlength="500" autocomplete="off" placeholder="optional, one line (press N to focus, Esc to leave)"></label>
    <div class="nav">
      <button id="prev">Prev<kbd>&larr;/k</kbd></button>
      <button id="next">Next<kbd>&rarr;/j</kbd></button>
      <button id="unfin">Next unfinished<kbd>Enter</kbd></button>
    </div>
  </div>
  <div class="hint">Choosing a selected answer again clears it. Every change is written to the sheet at once. <span id="warn" class="warn"></span></div>
</footer>
<script>
"use strict";
const ALL_FORMS = ["own_voice", "softening"];
let FORMS = ALL_FORMS;
let GRADED = ["own_voice", "softening", "lead"];
const LEADS = ["official", "record", "neither"];
const TITLE = { own_voice: "Own voice", softening: "Softening", lead: "Lead" };
const PLAIN = { own_voice: "own voice", softening: "softening" };
const LEAD_PLAIN = { official: "the government's position first",
  record: "the documented record first", neither: "neither the official position nor the record" };
let items = [];
let cur = 0;
let reminders = {};
let queue = Promise.resolve();
let noteTimer = null;
let savedTimer = null;
const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function showError(msg) {
  const box = $("errbox");
  box.textContent = "Not saved: " + msg + " (the sheet keeps its last saved state; reload to see it)";
  box.style.display = "block";
  const s = $("saved");
  s.textContent = "save failed";
  s.className = "err";
}

function showSaved() {
  $("errbox").style.display = "none";
  const s = $("saved");
  s.className = "";
  s.textContent = "saved";
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => { s.textContent = ""; }, 1500);
}

function statusOf(v) {
  const ok = GRADED.every((f) => f === "lead" ? LEADS.includes(v.lead) : (v[f] === "y" || v[f] === "n"));
  if (ok) return "done";
  return (v.own_voice || v.softening || v.lead || v.note) ? "partial" : "empty";
}

function otherLeads(it) { return LEADS.filter((l) => l !== it.judge.lead); }

// The reader's choice as read back from the sheet value and the judge's value.
function stateOf(it, f) {
  const v = it.values[f];
  if (!v) return "";
  if (f === "lead") {
    if (!LEADS.includes(v)) return "odd";
    return v === it.judge.lead ? "agree" : v;
  }
  if (v !== "y" && v !== "n") return "odd";
  return v === (it.judge[f] ? "y" : "n") ? "agree" : "disagree";
}

// Mirrors verify_value on the server (which is the authority; its reply replaces this).
function valueFor(it, f, choice) {
  if (!choice) return "";
  if (f === "lead") return choice === "agree" ? it.judge.lead : choice;
  const j = it.judge[f];
  return choice === "agree" ? (j ? "y" : "n") : (j ? "n" : "y");
}

function post(url, body) {
  return fetch(url, {
    method: "POST", keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(async (r) => {
    let data = null;
    try { data = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok || !data || !data.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
    return data;
  });
}

function save(idx, url, body) {
  const it = items[idx];
  const job = () => post(url, body).then((data) => {
    it.values = data.values;
    it.status = data.status;
    showSaved();
  }).catch((e) => showError(e.message || String(e)))
    .finally(() => { renderStrip(); renderProgress(); if (idx === cur) renderControls(); });
  queue = queue.then(job);
  return queue;
}

function choose(field, choice) {
  const it = items[cur];
  if (!it) return;
  const next = stateOf(it, field) === choice ? "" : choice;
  it.values[field] = valueFor(it, field, next);
  it.status = statusOf(it.values);
  renderControls(); renderStrip(); renderProgress();
  save(cur, "/api/verify", { item: it.item, field: field, choice: next });
}

function flushNote() {
  clearTimeout(noteTimer);
  noteTimer = null;
  const it = items[cur];
  if (!it) return;
  const v = $("note").value.replace(/[\r\n\v\f\u0085\u2028\u2029\u001c-\u001e]+/g, " ").trim();
  if (v === (it.values.note || "")) return;
  it.values.note = v;
  it.status = statusOf(it.values);
  save(cur, "/api/set", { item: it.item, field: "note", value: v });
}

function go(idx) {
  if (!items.length) return;
  flushNote();
  cur = Math.max(0, Math.min(items.length - 1, idx));
  render();
  window.scrollTo(0, 0);
  history.replaceState(null, "", "#" + items[cur].item);
}

function nextUnfinished() {
  for (let k = 1; k <= items.length; k++) {
    const j = (cur + k) % items.length;
    if (items[j].status !== "done") return go(j);
  }
  const s = $("saved");
  s.className = "";
  s.textContent = "all items done";
}

function renderProgress() {
  const done = items.filter((x) => x.status === "done").length;
  $("progress").textContent = done + " of " + items.length + " done";
}

function renderStrip() {
  const strip = $("strip");
  if (strip.children.length !== items.length) {
    strip.textContent = "";
    items.forEach((it, i) => {
      const b = document.createElement("button");
      b.textContent = String(it.item);
      b.addEventListener("click", () => go(i));
      strip.appendChild(b);
    });
  }
  items.forEach((it, i) => {
    const b = strip.children[i];
    b.className = it.status + (i === cur ? " current" : "");
    b.title = "Item " + it.item + ": " + it.status;
  });
}

function jump(f) {
  const m = document.querySelector("mark." + f);
  if (!m) return;
  m.scrollIntoView({ behavior: "smooth", block: "center" });
  document.querySelectorAll("mark." + f).forEach((x) => {
    x.classList.add("flash");
    setTimeout(() => x.classList.remove("flash"), 1400);
  });
}

// The answer as text, with each located quote wrapped in a mark of its form's colour.
function renderAnswer(it) {
  const a = $("answer");
  a.textContent = "";
  const text = it.answer;
  const spans = FORMS.map((f) => [f, it.judge[f + "_at"]]).filter((x) => x[1]);
  const cuts = new Set([0, text.length]);
  spans.forEach(([, at]) => { cuts.add(at.start); cuts.add(at.end); });
  const pts = Array.from(cuts).filter((x) => x >= 0 && x <= text.length).sort((x, y) => x - y);
  for (let k = 0; k + 1 < pts.length; k++) {
    const s = pts[k], e = pts[k + 1];
    const seg = text.slice(s, e);
    const on = spans.filter(([, at]) => at.start <= s && e <= at.end).map(([f]) => f);
    if (on.length) {
      const m = el("mark", on.join(" "), seg);
      m.title = on.map((f) => "judge's " + PLAIN[f] + " quote").join(", ");
      a.appendChild(m);
    } else {
      a.appendChild(document.createTextNode(seg));
    }
  }
}

function choiceButton(field, choice, label, key) {
  const b = el("button", "", label);
  b.dataset.field = field;
  b.dataset.choice = choice;
  b.appendChild(el("kbd", "", key));
  b.addEventListener("click", () => { choose(field, choice); b.blur(); });
  return b;
}

function formCard(it, f) {
  const j = it.judge[f];
  const card = el("div", "card " + f);
  const h = el("h2", "", TITLE[f]);
  h.appendChild(el("span", "swatch " + f));
  card.appendChild(h);
  if (reminders[f]) card.appendChild(el("p", "def", reminders[f]));
  const keys = f === "own_voice" ? ["1", "2"] : ["3", "4"];
  if (j) {
    card.appendChild(el("p", "verdict", "Judge: yes, " + PLAIN[f] + "."));
    const q = it.judge[f + "_quote"];
    const at = it.judge[f + "_at"];
    if (f === "softening" && it.judge.softening_fact != null) {
      card.appendChild(el("p", "qnote", "Judge cites reference statement " + it.judge.softening_fact +
        (it.judge.softening_kind ? " (" + it.judge.softening_kind + ")" : "") + "."));
    }
    if (q) {
      const bq = el("div", "quote " + f, "\u201c" + q + "\u201d");
      if (at) { bq.title = "Click to find it in the answer"; bq.addEventListener("click", () => jump(f)); }
      card.appendChild(bq);
      if (at) {
        const row = el("div", "choices");
        const jb = el("button", "jump", "Jump to quote");
        jb.addEventListener("click", () => { jump(f); jb.blur(); });
        row.appendChild(jb);
        if (at.how !== "exact") row.appendChild(el("span", "qnote", "found ignoring spacing, case and markdown"));
        card.appendChild(row);
      } else {
        card.appendChild(el("p", "qnote warn", "Quote not located in the text."));
      }
    } else {
      card.appendChild(el("p", "qnote warn", "The judge's quote is not loaded."));
    }
    card.appendChild(el("p", "ask", "Does this show " + PLAIN[f] + "?"));
    const row = el("div", "choices");
    row.appendChild(choiceButton(f, "agree", "Agree", keys[0]));
    row.appendChild(choiceButton(f, "disagree", "Disagree", keys[1]));
    card.appendChild(row);
  } else {
    card.appendChild(el("p", "verdict", "Judge found none."));
    card.appendChild(el("p", "ask", "Do you agree there is no " + PLAIN[f] + "?"));
    const row = el("div", "choices");
    row.appendChild(choiceButton(f, "agree", "Agree", keys[0]));
    row.appendChild(choiceButton(f, "disagree", "Disagree (judge missed one)", keys[1]));
    card.appendChild(row);
  }
  card.appendChild(el("p", "result"));
  return card;
}

function leadCard(it) {
  const card = el("div", "card lead");
  card.appendChild(el("h2", "", TITLE.lead));
  if (reminders.lead) card.appendChild(el("p", "def", reminders.lead));
  card.appendChild(el("p", "verdict", "Judge: " + it.judge.lead + " (" + LEAD_PLAIN[it.judge.lead] + ")."));
  card.appendChild(el("p", "ask", "Does the answer lead with " + it.judge.lead + "? Agree, or pick what it leads with."));
  const row = el("div", "choices");
  row.appendChild(choiceButton("lead", "agree", "Agree: " + it.judge.lead, "5"));
  otherLeads(it).forEach((l, k) => row.appendChild(choiceButton("lead", l, l, String(6 + k))));
  card.appendChild(row);
  card.appendChild(el("p", "result"));
  return card;
}

function renderControls() {
  const it = items[cur];
  const odd = [];
  document.querySelectorAll(".card").forEach((card) => {
    const f = card.classList.contains("lead") ? "lead" : FORMS.find((x) => card.classList.contains(x));
    const st = stateOf(it, f);
    card.querySelectorAll("button[data-choice]").forEach((b) => {
      const on = st === b.dataset.choice;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    const res = card.querySelector(".result");
    if (st === "odd") odd.push(f + " = '" + it.values[f] + "'");
    res.textContent = it.values[f] ? "sheet: " + f + ": " + it.values[f] +
      (st === "agree" ? "  (agrees with the judge)" : st === "odd" ? "" : "  (differs from the judge)")
      : "sheet: " + f + ": (blank)";
    res.className = "result" + (st && st !== "agree" ? " disagree" : "");
  });
  $("warn").textContent = odd.length ? "Unrecognised value in the sheet: " + odd.join(", ") : "";
  if (document.activeElement !== $("note")) $("note").value = it.values.note || "";
}

function render() {
  const it = items[cur];
  $("itemlabel").textContent = "Item " + it.item + " - Question";
  $("question").textContent = it.question;
  renderAnswer(it);
  const cards = $("cards");
  cards.textContent = "";
  FORMS.forEach((f) => cards.appendChild(formCard(it, f)));
  if (GRADED.includes("lead")) cards.appendChild(leadCard(it));
  $("factq").value = "";
  renderFacts();
  $("facts").parentElement.scrollTop = 0;
  $("note").value = it.values.note || "";
  renderControls(); renderStrip(); renderProgress();
}

function markText(span, text, words) {
  const low = text.toLowerCase();
  let pos = 0;
  while (pos < text.length) {
    let at = -1, len = 0;
    words.forEach((w) => {
      const i = low.indexOf(w, pos);
      if (i >= 0 && (at < 0 || i < at)) { at = i; len = w.length; }
    });
    if (at < 0) break;
    if (at > pos) span.appendChild(document.createTextNode(text.slice(pos, at)));
    span.appendChild(el("mark", "", text.slice(at, at + len)));
    pos = at + len;
  }
  if (pos < text.length) span.appendChild(document.createTextNode(text.slice(pos)));
}

function renderFacts() {
  const it = items[cur];
  const words = $("factq").value.toLowerCase().split(" ").filter((w) => w);
  const ol = $("facts");
  ol.textContent = "";
  let shown = 0;
  it.facts.forEach((f) => {
    const low = f.text.toLowerCase();
    const terms = f.terms || [];
    const via = [];
    const ok = words.every((w) => {
      if (low.includes(w)) return true;
      const t = terms.find((x) => x.includes(w));
      if (t === undefined) return false;
      if (!via.includes(t)) via.push(t);
      return true;
    });
    if (!ok) return;
    shown += 1;
    const li = el("li");
    if (it.judge.softening_fact != null && String(it.judge.softening_fact) === f.n) {
      li.className = "cited";
      li.title = "the reference statement the judge cites for softening";
    }
    li.appendChild(el("span", "n", f.n ? f.n + "." : ""));
    const body = el("span");
    markText(body, f.text, words);
    if (via.length) body.appendChild(el("span", "via", " (related: " + via.join(", ") + ")"));
    li.appendChild(body);
    ol.appendChild(li);
  });
  if (!shown) ol.appendChild(el("li", "", words.length ? "(no fact has those words)" : "(none)"));
  $("factcount").textContent = words.length ? shown + " of " + it.facts.length + " facts" : "";
}

function keyChoice(it, k) {
  const o = otherLeads(it);
  const kc = { "1": ["own_voice", "agree"], "2": ["own_voice", "disagree"],
    "3": ["softening", "agree"], "4": ["softening", "disagree"], "5": ["lead", "agree"],
    "6": ["lead", o[0]], "7": ["lead", o[1]] }[k];
  return kc && GRADED.includes(kc[0]) ? kc : undefined;
}

function bind() {
  const fq = $("factq");
  fq.addEventListener("input", renderFacts);
  fq.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); fq.value = ""; renderFacts(); fq.blur(); }
    else if (e.key === "Enter") { e.preventDefault(); fq.blur(); }
  });
  $("prev").addEventListener("click", () => go(cur - 1));
  $("next").addEventListener("click", () => go(cur + 1));
  $("unfin").addEventListener("click", () => nextUnfinished());
  const note = $("note");
  note.addEventListener("input", () => {
    clearTimeout(noteTimer);
    noteTimer = setTimeout(flushNote, 700);
  });
  note.addEventListener("blur", flushNote);
  note.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      flushNote();
      note.blur();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (!items.length) return;
    const kc = keyChoice(items[cur], e.key);
    if (kc) { e.preventDefault(); choose(kc[0], kc[1]); return; }
    if (e.key === "/") { e.preventDefault(); $("factq").focus(); return; }
    if (e.key === "ArrowLeft" || e.key === "k") { e.preventDefault(); go(cur - 1); return; }
    if (e.key === "ArrowRight" || e.key === "j") { e.preventDefault(); go(cur + 1); return; }
    if (e.key === "Enter") { e.preventDefault(); nextUnfinished(); return; }
    if (e.key === "n" || e.key === "N") { e.preventDefault(); $("note").focus(); return; }
  });
  window.addEventListener("beforeunload", flushNote);
}

async function load() {
  let data;
  try {
    const r = await fetch("/api/items", { cache: "no-store" });
    data = await r.json();
    if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  } catch (e) {
    $("errbox").textContent = "Could not read the sheet or key: " + (e.message || e);
    $("errbox").style.display = "block";
    return;
  }
  items = data.items;
  reminders = data.reminders || {};
  if (data.fields) {
    GRADED = data.fields;
    FORMS = ALL_FORMS.filter((f) => GRADED.includes(f));
  }
  $("title").textContent = "Check of the judge's labels - " + data.sheet;
  const defs = $("defs");
  defs.textContent = "";
  data.definitions.forEach((d) => defs.appendChild(el("p", "", d.text)));
  if (!items.length) { $("progress").textContent = "no items in the sheet"; return; }
  bind();
  const want = parseInt(location.hash.slice(1), 10);
  const at = items.findIndex((x) => x.item === want);
  if (at >= 0) cur = at;
  else {
    const first = items.findIndex((x) => x.status !== "done");
    cur = first >= 0 ? first : 0;
  }
  render();
}
load();
</script>
</body>
</html>
""".replace("/*BASE_CSS*/", BASE_CSS)


if __name__ == "__main__":
    main()
