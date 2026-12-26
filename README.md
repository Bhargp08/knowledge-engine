# Knowledge Engine

Answers questions from dated snapshots of a website, using what is current as of a given date.

- Indexes each snapshot separately, so history is kept
- Ranks passages with BM25, weighted by page type, recency and table tiers
- Declines some questions the site does not cover
- Flags pages that disagree with each other

Python standard library only. An optional Gemini step is off by default (`USE_GEMINI=1`, `GEMINI_API_KEY`).
No data is included.

```python
from models import Page, Snapshot
from solution import build

kb = build()
kb.ingest(Snapshot("s1", "2026-01-01", [Page("https://example.com/personal/savings", "Savings",
    "# Savings\n\nThe basic savings account pays 1.50% APY on all balances.")]))
print(kb.answer("What is the savings rate?").text)
```
