"""Knowledge system that knows what's true now.

Per-snapshot passage index (BM25) with URL authority and recency weighting, table-row aware
chunking, answer-type aware reranking, as_of snapshot selection, grounded refusals and a conflict
detector. Standard library only; an optional Gemini step is off by default. See NOTES.md.
"""
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from models import Answer, Conflict, Source

ORG = os.environ.get("ORG_NAME", "the organization")
ORG_WORD = ORG.split()[-1].lower()

TOKEN = re.compile(r"\d+/\d+|[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("a an the of to for and or is are was were be do does did i my me you your we our us can could would should what whats how when where which who whom with on in at by from as it its this that these those there any have has had about tell give get want like need know please much many provide current currently right now today use see show offer offers available s".split()) | {ORG_WORD}
GENERIC = {"between", "tiers", "tier", "highest", "lowest", "best", "top", "standard", "different", "types", "kind", "kinds",
           "january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december", "today", "year", "week", "month",
           "link", "url", "website", "page", "know", "would", "their", "them"}
RATE_WORDS = {"rate", "rates", "apr", "apy", "interest", "dividend", "yield", "percent", "percentage", "charge", "pay", "earn", "loan", "loans"}
BOILER = re.compile(r"^(✕|\[Continue\]|Cancel|!\[)", re.I)


def toks(s):
    out = []
    for t in TOKEN.findall(s.lower()):
        if t in STOP:
            continue
        out.append(t)
        if t.endswith("s") and len(t) > 3 and not t.replace(".", "").isdigit():
            out.append(t[:-1])
    return out


# --- URL authority -----------------------------------------------------------------------
def authority(url):
    u = url.lower()
    if re.search(r"/(learn|newsroom|resources|community|careers|covid)", u) or re.search(r"/20\d\d-", u):
        return 0.45
    if "/calculators" in u or "business-calculators" in u:
        return 0.5
    if "hubfs" in u:
        return 0.7
    if re.search(r"(-lp\b|/lp\b|switch-and-earn|/campaign|/promo|offer)", u):
        return 0.6
    if re.search(r"/(personal|business|rates|contact|about|checking|business-rates)", u):
        return 1.0
    return 0.85


LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$“\"(])")


def clean(s):
    s = LINK.sub(lambda m: m.group(1), s)
    s = re.sub(r"\*\*|__|\\\*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def sentences(text):
    parts, cur = [], ""
    for sent in SENT.split(text):
        cur = (cur + " " + sent).strip()
        if len(cur) >= 40:
            parts.append(cur)
            cur = ""
    if cur:
        if parts:
            parts[-1] += " " + cur
        else:
            parts.append(cur)
    return parts


DATE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\.? "
                  r"(\d{1,2}),? (20\d\d)")
MONTHS = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}


def page_date(markdown):
    """Publication date of an article (first date near the top), as 'YYYY-MM-DD', or ''."""
    m = DATE.search(markdown[:3000])
    return f"{m.group(3)}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}" if m else ""


MONEY = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
YEAR = re.compile(r"\b(20\d\d)\b")


def qual_factor(question, text):
    """Multiplier for table rows: tiers/ranges that contain the question's amounts or years win."""
    f = 1.0
    amts = [float(a.replace(",", "")) for a in MONEY.findall(question)]
    rng = re.findall(r"\$\s*([\d,]+(?:\.\d+)?)\s*[–-]\s*\$\s*([\d,]+(?:\.\d+)?)", text)
    plus = re.findall(r"\$\s*([\d,]+(?:\.\d+)?)\s*\+", text)
    if amts and (rng or plus):
        ok = False
        for a in amts:
            for lo, hi in rng:
                if float(lo.replace(",", "")) <= a <= float(hi.replace(",", "")) + 0.99:
                    ok = True
            for lo in plus:
                if a >= float(lo.replace(",", "")):
                    ok = True
        f *= 2.0 if ok else 0.25
    for y in YEAR.findall(question):
        y = int(y)
        for m in re.finditer(r"(20\d\d)\s*[–-]\s*(\d\d(?:\d\d)?)", text):
            lo, hi = int(m.group(1)), m.group(2)
            hi = int(hi) if len(hi) == 4 else (lo // 100) * 100 + int(hi)
            f *= 2.0 if lo <= y <= hi else 0.3
    return f


TYPE_PATTERNS = {
    "rate": re.compile(r"\d+(?:\.\d+)?\s?%"),
    "money": re.compile(r"\$\s?\d"),
    "time": re.compile(r"\d{1,2}(?::\d\d)?\s?(?:a\.?m|p\.?m)\b|\bnoon\b|\bmidnight\b|24[- ]hour", re.I),
    "phone": re.compile(r"\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}"),
    "address": re.compile(r"\d{2,5}\s+[A-Z][\w.]*\s.*?[A-Z]{2},?\s+\d{5}"),
    "count": re.compile(r"\b\d[\d,]*\+?\s+[a-z]"),
    "routing": re.compile(r"\b\d{9}\b"),
}


def qtypes(q):
    ql = q.lower()
    out = []
    if re.search(r"\b(rates?|aprs?|apys?|dividends?|yields?|interest|percent|percentage)\b", ql):
        out.append("rate")
    if re.search(r"\b(fee|cost|charge|minimum|how much|limit|price)\b", ql):
        out.append("money")
    if re.search(r"\b(hours?|open|close[sd]?|closing|opens|when|time|lobby|drive[- ]?up)\b", ql):
        out.append("time")
    if re.search(r"\b(phone|call|number to call|toll|contact)\b", ql):
        out.append("phone")
    if re.search(r"\b(address|located|location|where is|street|zip)\b", ql):
        out.append("address")
    if re.search(r"\bhow many\b|\bnumber of\b", ql):
        out.append("count")
    if re.search(r"\brouting\b", ql):
        out.append("routing")
    if re.search(r"\b(link|url|website|web address|webpage)\b|where (?:can|do) i (?:find|see|go)|how (?:do|can) i (?:join|apply|open)", ql):
        out.append("url")
    if re.search(r"\b(list|which|what .* (?:do you|does \w+) (?:offer|have)|options|types of|all)\b", ql):
        out.append("list")
    return out


HOURS = re.compile(r"(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?(?:\s?[-–]\s?(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*)?:?\s+\d{1,2}(?::\d\d)?\s?[ap]\.?m", re.I)


HOURS_Q = re.compile(r"\bhours?\b|\blobby\b|drive[- ]?up|drive-thru|drive-through", re.I)


def type_factor(types, text, hours_q=False):
    f = 1.0
    if hours_q:
        f *= 3.0 if HOURS.search(text) else 0.6
    for t in types:
        pat = TYPE_PATTERNS.get(t)
        if pat:
            f *= 1.8 if pat.search(text) else (0.5 if t in ("rate", "time", "phone", "address", "routing") else 0.8)
    return f


def phrase_hits(question, text):
    w = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in STOP]
    low = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return sum(1 for a, b in zip(w, w[1:]) if f"{a} {b}" in low)


def chunk_page(page):
    """Yield (heading, text, kind) passages from markdown."""
    lines = page.markdown.split("\n")
    heading, header_row, buf = page.title or "", None, []
    main = heading
    out = []

    def flush():
        if buf:
            t = clean(" ".join(buf))
            for sent in sentences(t):
                if len(sent) > 12 and re.search(r"[A-Za-z]{3}", sent):
                    out.append((heading, sent, "p"))
            buf.clear()

    for ln in lines:
        s = ln.strip()
        if not s or BOILER.match(s):
            flush()
            header_row = None if not s.startswith("|") else header_row
            continue
        if s.startswith("#"):
            flush()
            heading = main = s.lstrip("#").strip()
            header_row = None
        elif re.fullmatch(r"\*\*[^*]{2,60}\*\*:?", s):
            flush()     # bold-only line acts as a sub-heading ("**Lobby**", "**Drive-up**")
            heading = f"{main} {s.strip('*:')}"
            header_row = None
        elif s.startswith("|"):
            flush()
            cells = [clean(c) for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            if header_row is None:
                header_row = cells
                continue
            if len(header_row) == len(cells) and any(h for h in header_row):
                row = "; ".join(f"{h}: {c}" if h else c for h, c in zip(header_row, cells))
            else:
                row = "; ".join(cells)
            out.append((heading, row, "row"))
        else:
            header_row = None
            buf.append(s)
            if s.endswith((".", ":", "?", "!")) and len(" ".join(buf)) > 160:
                flush()
    flush()
    # merge runs of short lines under the same heading ("Monday-Thursday: 8:30 a.m.-5 p.m.", ...)
    merged = []
    for h, t, k in out:
        if (merged and k == "p" and merged[-1][2] == "p" and merged[-1][0] == h and len(t) < 100
                and len(merged[-1][1]) < 400 and len(merged[-1][1].rsplit(" | ", 1)[-1]) < 100):
            merged[-1] = (h, merged[-1][1] + " | " + t, k)
        else:
            merged.append((h, t, k))
    return merged


class Index:
    def __init__(self, snap):
        self.snap_id, self.taken_on = snap.snapshot_id, snap.taken_on
        self.pages = {p.url: p for p in snap.pages}
        self.docs = []      # (url, title, heading, text, kind)
        self.page_of = []   # doc -> page index
        self.page_urls = []
        self.inv = defaultdict(list)
        self.dl = []
        self.ptf, self.pdl = [], []
        self.pinv = defaultdict(list)
        for pi, p in enumerate(snap.pages):
            self.page_urls.append(p.url)
            for heading, text, kind in chunk_page(p):
                self.docs.append((p.url, p.title, heading, text, kind))
                self.page_of.append(pi)
            pt = toks(p.title) * 3 + toks(re.sub(r"[/\-_.]", " ", re.sub(r"^/personal/", "/", urllib.parse.urlparse(p.url).path))) * 3 + toks(clean(p.markdown))
            tf = defaultdict(int)
            for t in pt:
                tf[t] += 1
            self.pdl.append(len(pt))
            for t, c in tf.items():
                self.pinv[t].append((pi, c))
        self.PN = len(snap.pages)
        self.pavg = sum(self.pdl) / max(1, self.PN)
        for i, (url, title, heading, text, kind) in enumerate(self.docs):
            ts = toks(text) + toks(heading) + toks(title)
            self.dl.append(len(ts))
            tf = defaultdict(int)
            for t in ts:
                tf[t] += 1
            for t, c in tf.items():
                self.inv[t].append((i, c))
        self.N = len(self.docs)
        self.dates = {p.url: page_date(p.markdown) for p in snap.pages}
        self.links = defaultdict(int)    # link target -> how many pages link to it
        for p in snap.pages:
            for u in set(re.findall(r"\]\((https?://[^)\s#?]+)", p.markdown)):
                self.links[u.rstrip("/")] += 1
        dec = re.compile(r"\d\.\d+\s?%")
        self.product_vocab = set()   # words in official page titles (product names)
        for p in snap.pages:
            if authority(p.url) >= 0.85:
                self.product_vocab.update(toks(p.title or ""))
        self.rate_vocab = set()   # words that ever appear next to a decimal rate
        for url, title, heading, text, kind in self.docs:
            if dec.search(text):
                self.rate_vocab.update(toks(text + " " + heading + " " + title))
        self.avg = sum(self.dl) / max(1, self.N)

    def idf(self, t):
        n = len(self.inv.get(t, ()))
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5)) if n else 0.0

    def recency(self, url):
        """Dated articles: newer ones edge out older ones (0.8 for 2016 .. 1.0 for this year)."""
        d = self.dates.get(url, "")
        if not d:
            return 1.0
        age = max(0.0, (int(self.taken_on[:4]) + int(self.taken_on[5:7]) / 12) - (int(d[:4]) + int(d[5:7]) / 12))
        return max(0.8, 1.0 - 0.02 * age)

    def page_scores(self, qt):
        sc = defaultdict(float)
        for t in qt:
            n = len(self.pinv.get(t, ()))
            if not n:
                continue
            idf = math.log(1 + (self.PN - n + 0.5) / (n + 0.5))
            for pi, c in self.pinv[t]:
                sc[pi] += idf * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * self.pdl[pi] / self.pavg))
        m = max(sc.values()) if sc else 1.0
        return {pi: v / m for pi, v in sc.items()}

    def search(self, q, k=8):
        qt = list(dict.fromkeys(toks(q)))
        ps = self.page_scores(qt)
        qts = qtypes(q)
        hours_q = bool(HOURS_Q.search(q))
        prod_q = [t for t in qt if t not in RATE_WORDS and t.rstrip("s") not in RATE_WORDS and t not in GENERIC
                  and t.isalpha() and len(t) > 3]
        title_toks = {}
        m = re.search(r"how many ([a-z]+)(?:\s+([a-z]+))?", q.lower())
        count_pat = None
        if m:
            noun = m.group(1) if m.group(1) != ORG_WORD else (m.group(2) or "")
            noun = noun.rstrip("s")[:6]
            if len(noun) >= 4:
                count_pat = re.compile(r"\b\d[\d,]*\+?\s+(?:[a-z-]+\s+){0,2}" + re.escape(noun), re.I)
        scores = defaultdict(float)
        for t in qt:
            idf = self.idf(t)
            for i, c in self.inv.get(t, ()):
                scores[i] += idf * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * self.dl[i] / self.avg))
        res = []
        mx = max(scores.values()) if scores else 1.0
        base = sorted(((0.5 * s / mx + 0.5 * ps.get(self.page_of[i], 0)) * authority(self.docs[i][0])
                       * self.recency(self.docs[i][0]), i) for i, s in scores.items())[-250:]
        for sc, i in base:
            if self.docs[i][4] == "row":
                sc *= qual_factor(q, self.docs[i][3])
            sc *= 1 + 0.6 * phrase_hits(q, self.docs[i][3] + " " + self.docs[i][2] + " " + self.docs[i][1])
            sc *= type_factor(qts, self.docs[i][3] + " " + self.docs[i][2], hours_q)
            tt = title_toks.get(self.docs[i][1])
            if tt is None:
                tt = title_toks[self.docs[i][1]] = set(toks(self.docs[i][1]))
            sc *= 1 + 0.5 * sum(1 for t in prod_q if t in tt)
            if count_pat and count_pat.search(self.docs[i][3]):
                sc *= 3.0
            res.append((sc, i))
        res.sort(reverse=True)
        return [(s, self.docs[i]) for s, i in res[:k]], qt

    def coverage(self, qt, doc):
        _, title, heading, text, _ = doc
        have = set(toks(text + " " + heading + " " + title))
        tot = sum(self.idf(t) for t in qt) or 1.0
        return sum(self.idf(t) for t in qt if t in have) / tot


GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
PROMPT = """You answer questions about {org} using ONLY the website excerpts below (snapshot dated {date}).

Rules:
- Give the CURRENT, correct value for exactly what was asked (right product, term, tier, balance band, model year, rate vs APY). Excerpts from rate tables and official product pages beat blogs, press releases, calculators and promo pages. If excerpts disagree, prefer the official page with the most recent effective date.
- Do NOT mention other tiers, old values or numbers that were not asked for. Never list several competing numbers for one fact.
- If the question asks for a list (cards, wallets, options), include every item found in the excerpts, with its values.
- If the excerpts do not state the answer, reply exactly: NOT_LISTED
- Be brief: one to three sentences, plain text, quote numbers exactly as written (e.g. 5.39% APR, 8:30 a.m.).

Question: {q}

Excerpts:
{ctx}
"""


# Free-tier Gemini models, fastest first: (name, thinking level, assumed requests/minute).
# Quotas are per model, so spreading calls over a pool multiplies the free budget. 429s are
# handled adaptively (the model is benched for the server-suggested delay).
MODELS = [("gemini-3.5-flash-lite", "minimal", 14), ("gemini-3.6-flash", "minimal", 5),
          ("gemini-3.5-flash", "minimal", 5)]
MAX_WAIT = float(os.environ.get("GEMINI_MAX_WAIT", "5"))
_calls = defaultdict(list)     # model -> timestamps of recent calls
_benched = defaultdict(float)  # model -> time until which it is unavailable


def _pick(now):
    """(model, 0) if one is free now, else (None, seconds until one frees up)."""
    soonest = 1e9
    for name, lvl, cap in MODELS:
        _calls[name] = [t for t in _calls[name] if now - t < 60]
        free_at = max(_benched[name], 0 if len(_calls[name]) < cap else _calls[name][0] + 60)
        if free_at <= now:
            return (name, lvl), 0.0
        soonest = min(soonest, free_at - now)
    return None, soonest


def gemini(prompt):
    import time
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    start = time.time()
    for _ in range(8):
        now = time.time()
        pick, wait = _pick(now)
        if pick is None:
            if now + wait - start > MAX_WAIT:
                return None
            time.sleep(wait + 0.05)
            continue
        name, lvl = pick
        _calls[name].append(time.time())
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 400,
                                     "thinkingConfig": {"thinkingLevel": lvl}}}
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=max(3.0, MAX_WAIT + 3 - (time.time() - start))) as r:
                d = json.load(r)
            return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]).strip()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "ignore")
            if os.environ.get("GEMINI_DEBUG"):
                print("gemini error:", name, e.code, msg[:120].replace("\n", " "), file=sys.stderr)
            if e.code == 429:
                m = re.search(r"retry in ([\d.]+)s", msg)
                _benched[name] = time.time() + (float(m.group(1)) if m else 15) + 0.3
            elif e.code == 400:
                _benched[name] = time.time() + 3600
            else:
                _benched[name] = time.time() + 5
        except Exception as e:
            if os.environ.get("GEMINI_DEBUG"):
                print("gemini error:", name, repr(e)[:120], file=sys.stderr)
            _benched[name] = time.time() + 5
        if time.time() - start > MAX_WAIT + 2:
            return None
    return None


SYNONYMS = [(r"\bdrive[- ]?(?:thru|through)\b", "drive-up"), (r"\bcds?\b", "certificate"),
            (r"\bcars?\b|\bvehicles?\b", "auto"), (r"\bbecome a member\b|\bsign up\b", "join"),
            (r"\bsavings account\b", "savings"), (r"\bhome loans?\b", "mortgage")]


def normalize_q(q):
    for pat, rep in SYNONYMS:
        q = re.sub(pat, rep, q, flags=re.I)
    return q


class Knowledge:
    def __init__(self):
        self.snaps = []
        self.cache = {}

    def ingest(self, snapshot):
        self.snaps.append(Index(snapshot))

    def _pick(self, as_of):
        if not as_of:
            return self.snaps[-1]
        dates = [s.taken_on for s in self.snaps]
        i = bisect_right(dates, as_of[:10]) - 1
        return self.snaps[max(i, 0)]

    def _retrieve(self, ix, question):
        hits, qt = ix.search(question, k=40)
        if not hits:
            return None
        by_page = defaultdict(list)
        for sc, d in hits:
            by_page[d[0]].append((sc, d))
        page = max(by_page, key=lambda u: by_page[u][0][0] + 0.3 * sum(x[0] for x in by_page[u][1:4]))
        cand = by_page[page]
        top = cand[0][0]
        keep = [d for sc, d in cand if sc >= (0.85 if d[4] == 'row' else 0.55) * top][:5]
        pos = {d[3]: n for n, d in enumerate(ix.docs) if d[0] == page}
        keep.sort(key=lambda d: pos.get(d[3], 0))
        have = set()
        for sc, d in hits[:6]:
            have |= set(toks(d[3] + " " + d[2] + " " + d[1]))
        tot = sum(ix.idf(t) for t in qt) or 1.0
        cov = sum(ix.idf(t) for t in qt if t in have) / tot
        return hits, keep, page, cov

    def answer(self, question, as_of=None):
        question = normalize_q(question)
        if not self.snaps:
            return Answer(text="I don't know.", confident=False)
        newest = self._pick(as_of)
        order = [s for s in reversed(self.snaps) if s.taken_on <= newest.taken_on]
        best = None
        for ix in order:
            r = self._retrieve(ix, question)
            if r is None:
                continue
            if best is None or r[3] > best[1][3] + 0.15:
                best = (ix, r)
            if r[3] >= 0.7:
                best = (ix, r) if best is None or best[0] is not ix and best[1][3] < r[3] else best
                if best[0] is ix:
                    break
        if best is None:
            return Answer(text="I don't know. Please contact us.", confident=False)
        ix, (hits, keep, page, cov) = best
        # Gemini is opt-in: the rules path scores higher on the practice set and needs no key or quota.
        llm = self._llm(question, ix, hits) if os.environ.get("USE_GEMINI") == "1" else None
        if llm is not None:
            if llm == "NOT_LISTED":
                return Answer(text="That isn't listed on the website. Please contact us.", confident=False)
            return Answer(text=llm, sources=[Source(url=u, snapshot_id=ix.snap_id) for u in self._ctx_urls[:3]],
                          confident=True)
        refuse = Answer(text="That isn't listed on the website. Please contact us.", confident=False)
        if cov < 0.3 or self._unpriced(question, ix, hits) or self._unknown_name(question, ix):
            return refuse
        types = qtypes(question)
        cnt = self._count_answer(question, ix)
        if cnt:
            return cnt
        names = [w.lower() for w in re.findall(r"(?<!^)\b([A-Z][a-z]{3,})\b", question)
                 if w.lower() not in STOP and w.lower() not in GENERIC and w.lower() != ORG_WORD]
        if names and HOURS_Q.search(question) and not any(
                all(n in (d[3] + " " + d[2] + " " + d[1]).lower() for n in names) for d in keep if HOURS.search(d[3])):
            return refuse    # hours asked for a named branch we have no hours for
        text, seen = [], set()
        list_q = not HOURS_Q.search(question) and ("list" in types or re.search(r"\brates\b|\bcards\b|\bwhat .* (?:offer|have)\b", question, re.I))
        if list_q:
            pat = TYPE_PATTERNS["rate"] if "rate" in types or "rates" in question.lower() else None
            pages, picked, per = [], [], defaultdict(int)
            for sc, d in hits:
                if authority(d[0]) < 0.85 or (pat and not pat.search(d[3])):
                    continue
                if d[0] not in pages:
                    if len(pages) >= 3:
                        continue
                    pages.append(d[0])
                if d[3] not in seen and len(picked) < 8 and per[d[0]] < 3:
                    seen.add(d[3])
                    per[d[0]] += 1
                    picked.append(d)
            if len(picked) >= 2:
                keep = picked
                page = picked[0][0]
        seen = set()
        for d in keep:
            if d[3] not in seen:
                seen.add(d[3])
                head = d[2] if d[2] and d[2] != d[1] and len(d[2]) < 60 else ""
                text.append((head + ": " if head and head.lower() not in d[3].lower() else "") + d[3][:400])
        body = " ".join(text)[:1500]
        if "url" in types:
            keyw = [t for t in dict.fromkeys(toks(question)) if len(t) >= 4 and t not in GENERIC and t not in STOP]
            linked = sorted(((n, u) for u, n in ix.links.items()
                             if any(k in u.lower() for k in keyw) and authority(u) >= 0.85), reverse=True)
            urls = [u for n, u in linked[:2]]
            for sc, d in hits:
                if len(urls) >= 3:
                    break
                if d[0].rstrip("/") not in urls and authority(d[0]) >= 0.85:
                    urls.append(d[0].rstrip("/"))
            body = "You can find it at " + ", ".join(urls) + ". " + body
        srcs = [Source(url=page, snapshot_id=ix.snap_id, quote=keep[0][3][:160])]
        return Answer(text=body, sources=srcs, confident=True)

    def _count_answer(self, question, ix):
        """'How many X': the figure the site repeats most (old bios/press releases lose the vote)."""
        m = re.search(r"how many ([a-z]+)(?:\s+([a-z]+))?\s*(?:(?:does|do|are|is)\b.*)?\?*$", question.lower().strip())
        if not m or len(toks(question)) > 5:
            return None
        noun = (m.group(2) or "") if m.group(1) == ORG_WORD else m.group(1)
        noun = noun.rstrip("s")[:6]
        if len(noun) < 4:
            return None
        pat = re.compile(r"\b(\d[\d,]*)\+?\s+(?:[a-z-]+\s+){0,2}" + re.escape(noun) + r"[a-z]*", re.I)
        votes, where = defaultdict(set), {}
        for url, title, heading, text, kind in ix.docs:
            for mm in pat.finditer(text):
                n = mm.group(1)
                votes[n].add(url)
                if n not in where or authority(url) > authority(where[n][0]):
                    where[n] = (url, mm.group(0))
        if not votes:
            return None
        votes = {k: v for k, v in votes.items() if len(v) >= 2}
        if not votes:
            return None
        # the most recently published page wins: old boilerplate (outdated counts)
        # survives in older articles after a branch closes
        n = max(votes, key=lambda k: (max(ix.dates.get(u, "") for u in votes[k]), len(votes[k])))
        url, phrase = where[n]
        return Answer(text=f"{ORG} has {phrase}.", sources=[Source(url=url, snapshot_id=ix.snap_id, quote=phrase)],
                      confident=True)

    def _unknown_name(self, question, ix):
        """A proper name (capitalised, not sentence-initial) that appears nowhere on the site."""
        words = re.findall(r"(?<![.?!]\s)(?<!^)\b([A-Z][a-z]{3,})\b", question)
        return any(w.lower() not in ix.inv for w in words if w.lower() not in STOP)

    def _unpriced(self, question, ix, hits):
        """Rate question about a product whose rate is never published (7/1 ARM, construction loan):
        some product word in the question never appears next to a decimal rate anywhere on the site."""
        qt = qtypes(question)
        if "rate" not in qt or "url" in qt:
            return False
        for t in dict.fromkeys(toks(question)):
            if t in RATE_WORDS or t.rstrip("s") in RATE_WORDS or t in GENERIC or not (t.isalpha() and len(t) > 2 or "/" in t):
                continue
            if t in ix.inv and t not in ix.rate_vocab and (t in ix.product_vocab or "/" in t):
                return True
        return False

    def _llm(self, question, ix, hits):
        ck = (question.strip().lower(), ix.snap_id)
        if ck in self.cache:
            self._ctx_urls = self.cache[ck][1]
            return self.cache[ck][0]
        qt = set(toks(question))
        pages = []
        for sc, d in hits:
            if d[0] not in pages:
                pages.append(d[0])
        pages = pages[:4]
        urls = list(pages)
        byp = defaultdict(list)
        for i, d in enumerate(ix.docs):
            if d[0] in pages:
                byp[d[0]].append(d)
        ctx = []
        for n, u in enumerate(pages):
            ds = byp[u]
            sc = [sum(ix.idf(t) for t in qt if t in set(toks(d[3] + " " + d[2]))) for d in ds]
            budget, keepi = 5500, set()
            for i in sorted(range(len(ds)), key=lambda i: -sc[i]):
                if budget <= 0:
                    break
                keepi.add(i)
                budget -= len(ds[i][3][:400])
            body = " | ".join(f"{ds[i][3][:400]}" for i in sorted(keepi))
            ctx.append(f"=== PAGE {n + 1}: {u} (title: {ds[0][1]}) ===\n{body}")
        out = gemini(PROMPT.format(org=ORG, date=ix.taken_on, q=question, ctx="\n".join(ctx)))
        if out is not None:
            out = out.strip()
            if "NOT_LISTED" in out:
                out = "NOT_LISTED"
        self.cache[ck] = (out, urls)
        self._ctx_urls = urls
        return out

    def conflicts(self):
        if not self.snaps:
            return []
        ix = self.snaps[-1]
        out = []
        # (A) same labelled table row, different rate values on different pages
        facts = defaultdict(lambda: defaultdict(list))   # key -> value tuple -> [(url, heading)]
        for url, title, heading, text, kind in ix.docs:
            if kind != "row":
                continue
            cells = [c.split(": ", 1) for c in text.split("; ")]
            labels, vals = [], []
            for c in cells:
                v = c[-1]
                if "%" in v and len(c) == 2 and re.search(r"apr|apy|rate|dividend|yield", c[0], re.I):
                    vals.append(v.strip())
                elif not MONEY.search(v) or len(c) == 1 or re.search(r"tier|balance|term|amount", c[0], re.I):
                    labels.append(re.sub(r"\W+", " ", v.lower()).strip())
            nums = tuple(sorted({re.sub(r"[^0-9.]", "", re.findall(r"[\d.]+%", v)[0]) for v in vals if re.findall(r"[\d.]+%", v)}))
            key = " | ".join(l for l in labels if l)
            if key and nums and len(key) > 6:
                facts[key][nums].append((url, heading, vals))
        for key, byval in facts.items():
            if len(byval) < 2:
                continue
            urls = {u for lst in byval.values() for u, _, _ in lst}
            if len(urls) < 2:
                continue
            sets = [set(n) for n in byval]
            if any(a < b or a > b for i, a in enumerate(sets) for b in sets[i + 1:]):
                continue   # one page just lists the rate AND the APY: not a contradiction
            best = max(byval, key=lambda n: max(authority(u) for u, _, _ in byval[n]))
            if len({max(authority(u) for u, _, _ in byval[n]) for n in byval}) == 1:
                continue   # no clear authority difference: don't pretend to know
            values = [f"{n[0]}%" for n in sorted(byval)]
            out.append(Conflict(
                topic=key[:120], values=values,
                sources=[Source(url=u, snapshot_id=ix.snap_id) for n in sorted(byval) for u, _, _ in byval[n][:1]],
                resolution=f"{best[0]}%",
                reason="official rate/product page is authoritative; the other page is a stale calculator, promo or blog copy"))
        # (B) count claims (branches, employees, members)
        claims = defaultdict(lambda: defaultdict(list))
        pat = re.compile(r"\b(\d[\d,]*)\+?\s+(?:full-service\s+)?(branch(?:es| office locations| locations)?|employees|members|counties)\b", re.I)
        for url, title, heading, text, kind in ix.docs:
            for m in pat.finditer(text):
                n = m.group(1).replace(",", "")
                lo_hi = {"branches": (2, 10000), "counties": (2, 5000), "employees": (10, 10**7), "members": (100, 10**9)}
                noun0 = "branches" if m.group(2).lower().startswith("branch") else m.group(2).lower()
                if n.isdigit() and lo_hi[noun0][0] <= int(n) <= lo_hi[noun0][1]:
                    noun = "branches" if m.group(2).lower().startswith("branch") else m.group(2).lower()
                    claims[noun][n].append(url)
        for noun, byn in claims.items():
            if len(byn) < 2:
                continue
            byn = {n: us for n, us in byn.items() if len(set(us)) >= 2} or byn
            if len(byn) < 2:
                continue
            best = max(byn, key=lambda n: (max(ix.dates.get(u, "") for u in byn[n]), len(byn[n])))
            out.append(Conflict(
                topic=f"number of {noun}", values=sorted(byn), sources=[Source(url=byn[n][0], snapshot_id=ix.snap_id) for n in sorted(byn)],
                resolution=best, reason="figure from the most recently published page; older articles keep stale boilerplate"))
        return out


def build():
    return Knowledge()
