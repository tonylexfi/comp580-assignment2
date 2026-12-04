"""Task-level reuse: answer an incoming task from a verified earlier one, when that is safe.

A lookup has three gates, and a task is reused only if it passes all of them:

  1. similarity -- MinHash/LSH over three-word shingles of the task text finds earlier
     tasks at or above the dataset's threshold;
  2. validity   -- the candidate must agree with the task on the normalised fields that
     decide the answer (error code, top frame, document status, DOI, scenario, ...).
     Hard negatives are *more* similar than paraphrased duplicates, so this gate, not
     the similarity score, is what rejects them. Where those fields are necessary but
     not sufficient (tickets, bugs: the cause is told in free text) the two texts may
     also differ only in scattered words, never in a whole rewritten passage;
  3. agreement  -- every candidate that passed gates 1 and 2 must carry the same answer;
     if they disagree the evidence is ambiguous and the agent runs.

Answers enter the index from history.jsonl (verified by definition) and through
`add`, which the runner calls only after the verifier accepted an agent's answer.
Nothing here reads a dataset's hidden/ directory.
"""

import json
import os
import re
from dataclasses import dataclass

import minhash


def norm_text(text):
    return " ".join(minhash.tokens(text))


def norm_code(code):
    """'E-1211', 'e1211' and 'FLT 1836' style identifiers compare equal."""
    return re.sub(r"[^a-z0-9]", "", str(code).lower())


def norm_frame(frame):
    """'lattice/net/http.py::fetch' and 'lattice.net.http.fetch' are one frame."""
    frame = re.sub(r"\.py::", ".", str(frame).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def norm_version(version):
    """Release series: '3.1.2' and 'v3.1.4' are both '3.1'."""
    match = re.search(r"(\d+)\.(\d+)", str(version))
    return "%s.%s" % match.groups() if match else norm_text(version)


def norm_doi(doi):
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi or "").strip().lower())
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def norm_author(name):
    """'Priya Raman', 'Raman, P.' and 'P Raman' -> ('raman', 'p')."""
    name = str(name).strip()
    if "," in name:
        surname, given = [part.strip() for part in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return (norm_text(surname), norm_text(given)[:1])


DOC_IDENT = re.compile(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)
DOC_STATUS = [("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
              ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
              ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
              ("draft", ("draft", "for comment"))]


def doc_status(text):
    """The first status class whose stem occurs in the document, or 'none'."""
    text = norm_text(text)
    return next((name for name, stems in DOC_STATUS if any(stem in text for stem in stems)), "none")


def ordered_shingles(text):
    words = minhash.tokens(text)
    return [" ".join(words[i:i + minhash.SHINGLE_WORDS]) for i in range(len(words) - minhash.SHINGLE_WORDS + 1)]


def longest_gap(sequence, other):
    """Longest run of consecutive shingles of `sequence` that are missing from the set `other`.

    One changed word breaks three shingles; a rewritten sentence breaks a long run of them.
    """
    longest = run = 0
    for shingle in sequence:
        run = 0 if shingle in other else run + 1
        longest = max(longest, run)
    return longest


@dataclass
class Rule:
    """How one dataset is compared: what to shingle, which fields must agree, what to return."""
    name: str
    text: callable          # record -> text that is shingled
    key: callable           # record -> normalised fields that must be equal for a valid match
    answer: callable        # history record -> its verified answer
    threshold: float        # minimum MinHash similarity
    max_gap: int = None     # longest rewritten passage tolerated, in shingles (None: key is sufficient)


@dataclass
class Entry:
    """One verified task in the index."""
    key: tuple
    answer: object
    sequence: list          # its shingles in reading order
    shingles: frozenset


class Policy:
    """The verified-task index of one dataset and the reuse decision over it."""

    def __init__(self, env_dir, threshold=None, validate=True):
        """`threshold` overrides the dataset default; `validate=False` is the ablation that
        trusts the most similar task on similarity alone (gate 1 only)."""
        with open(os.path.join(env_dir, "history.jsonl")) as handle:
            history = [json.loads(line) for line in handle if line.strip()]
        self.venues = self._venue_aliases(env_dir)
        self.rule = self._rule_for(history[0] if history else {})
        self.threshold = self.rule.threshold if threshold is None else threshold
        self.validate = validate
        self.index = minhash.LSHIndex()
        self.entries = {}                       # source id -> Entry
        for record in history:
            self._index(record["hid"], record, self.rule.answer(record))

    def lookup(self, task):
        """(answer, source id, similarity) of a safe match, or (None, None, best similarity seen)."""
        probe = self._entry(task, None)
        hits = self.index.query(minhash.signature(probe.shingles), self.threshold)
        if not self.validate:
            matches = hits[:1]
        else:
            matches = [(score, source) for score, source in hits if self._valid(probe, self.entries[source])]
        if not matches:
            return None, None, hits[0][0] if hits else 0.0
        score, source = matches[0]
        answers = {json.dumps(self.entries[s].answer, sort_keys=True) for _, s in matches}
        if len(answers) > 1:                    # valid matches that disagree: do not guess
            return None, None, score
        return self.entries[source].answer, source, score

    def add(self, task, answer):
        """Index an answer the verifier has just accepted, so later duplicates of this task can reuse it."""
        self._index(task["tid"], task, answer)

    def _valid(self, probe, entry):
        if probe.key != entry.key:
            return False
        if self.rule.max_gap is None:
            return True
        return max(longest_gap(probe.sequence, entry.shingles),
                   longest_gap(entry.sequence, probe.shingles)) <= self.rule.max_gap

    def _entry(self, record, answer):
        text = self.rule.text(record)
        return Entry(self.rule.key(record), answer, ordered_shingles(text), frozenset(minhash.shingles(text)))

    def _index(self, source, record, answer):
        entry = self._entry(record, answer)
        self.entries[source] = entry
        self.index.add(source, minhash.signature(entry.shingles))

    @staticmethod
    def _venue_aliases(env_dir):
        """Full venue names and abbreviations -> one canonical abbreviation (citations only)."""
        path = os.path.join(env_dir, "db.json")
        if not os.path.exists(path):
            return {}
        with open(path) as handle:
            venues = json.load(handle).get("venues", [])
        return {norm_text(alias): venue["abbrev"][0] for venue in venues for alias in [venue["name"]] + venue["abbrev"]}

    def _venue(self, venue):
        return self.venues.get(norm_text(venue), norm_text(venue))

    def _rule_for(self, record):
        """Pick the rule from the fields a record carries, so renamed or held-out copies of a dataset still work."""
        if "error_code" in record:              # support tickets: the cause is told only in the body
            return Rule("tickets", lambda r: r["subject"] + "\n" + r["body"],
                        lambda r: (norm_text(r["product"]), norm_code(r["error_code"]), norm_text(r["platform"])),
                        lambda r: {"resolution_id": r["resolution_id"]}, 0.50, max_gap=12)
        if "stacktrace" in record:              # bug reports: same frame, different cause is common
            return Rule("bugs", lambda r: "\n".join((r["title"], r["body"], r["stacktrace"])),
                        lambda r: (str(r["exception"]).split(".")[-1].lower(), norm_frame(r["top_frame"]),
                                   norm_version(r["version"])),
                        lambda r: {"component": r["component"], "root_cause": r["root_cause"]}, 0.50, max_gap=12)
        if "citation" in record:                # citations: shingle the fields, not the house style of `raw`
            return Rule("citations", self._citation_text, self._citation_key, lambda r: r["verdict"], 0.50)
        if "scenario" in record:                # questions about a corpus of files
            return Rule("corpus", lambda r: r["subject"] + "\n" + r["body"],
                        lambda r: (norm_code(r["scenario"]), norm_text(r["kind"]), norm_code(r.get("target") or "")),
                        lambda r: r["answer"], 0.15)
        if "category" in record:                # documents: identifier and status decide the category
            return Rule("docs", lambda r: r["title"] + "\n" + r["body"],
                        lambda r: ((DOC_IDENT.search(r["title"]) or [""])[0].upper(),
                                   doc_status(r["title"] + " " + r["body"])),
                        lambda r: {"category": r["category"], "duplicate_of": r["hid"]}, 0.15)
        # unknown schema: only a task with identical words may reuse an answer
        return Rule("exact", lambda r: json.dumps(r.get("body", r), sort_keys=True),
                    lambda r: norm_text(json.dumps(r.get("body", r), sort_keys=True)),
                    lambda r: r.get("answer"), 0.99)

    def _citation_key(self, record):
        c = record["citation"]
        return (norm_doi(c.get("doi")), norm_text(c["title"]), tuple(norm_author(a) for a in c["authors"]),
                self._venue(c["venue"]), str(c["year"]))

    def _citation_text(self, record):
        c = record["citation"]
        surnames = " ".join(norm_author(a)[0] for a in c["authors"])
        return " ".join((c["title"], surnames, self._venue(c["venue"]), str(c["year"]), norm_doi(c.get("doi"))))
