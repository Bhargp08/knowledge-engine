"""Data types used by solution.py."""
from dataclasses import dataclass, field


@dataclass
class Page:
    url: str
    title: str
    markdown: str


@dataclass
class Snapshot:
    snapshot_id: str
    taken_on: str  # YYYY-MM-DD
    pages: list


@dataclass
class Source:
    url: str
    snapshot_id: str
    quote: str = ""


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)
    confident: bool = True


@dataclass
class Conflict:
    topic: str
    values: list
    sources: list
    resolution: str
    reason: str
