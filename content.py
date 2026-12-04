"""Content-level reuse: show a near-duplicate tool output as a reference plus its exact differences.

Within one agent run every substantial tool output (read_file, bash, grep) goes through
`ContentCache.fold`. MinHash/LSH over three-word shingles finds the most similar output
the model has already been shown in full; if there is one, the new output is replaced by

    [reuse] <this call> ... repeats <earlier call> ... except for the lines below.
    -12<TAB>openssl = 3.0.13        line 12 of the earlier output, not in this one
    +12<TAB>openssl = 3.0.11        line 12 of this output, not in the earlier one

A line that differs in any character is shown whole, so numbers, identifiers and changed
or missing settings always reach the model verbatim. The original output is returned
instead whenever reuse would be unsafe or not worth it:

  * the fold does not rebuild the original output exactly (`restore` checks every fold);
  * it saves less than `min_saving` of the characters (logs: every line has a new timestamp);
  * the similar output was itself shown as a fold (references never chain);
  * the model asks for a folded output a second time (it wants the full text);
  * the conversation is long enough that the harness may have summarised the earlier output.
"""

import dataclasses
import difflib
import time

import minhash

HEADER_LINES = 2


def content_lines(text):
    """Lines of an output without the `N<TAB>` numbering read_file adds, so `cat` and read_file compare equal."""
    lines = []
    for number, line in enumerate(text.split("\n"), 1):
        prefix = "%d\t" % number
        lines.append(line[len(prefix):] if line.startswith(prefix) else line)
    return lines


def render(label, base_label, base, lines):
    """The fold: which earlier output this one repeats, and every line on which the two differ."""
    changes = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base, lines, autojunk=False).get_opcodes():
        if op != "equal":
            changes += ["-%d\t%s" % (n + 1, base[n]) for n in range(i1, i2)]
            changes += ["+%d\t%s" % (n + 1, lines[n]) for n in range(j1, j2)]
    if not changes:
        return "[reuse] %s is identical to %s, shown in full earlier (%d lines)." % (label, base_label, len(lines))
    header = ["[reuse] %s (%d lines) repeats %s, shown in full earlier, except for the lines below. "
              "Every line not listed is identical; ask again to get the full text." % (label, len(lines), base_label),
              "'-N' is line N of the earlier output and is absent here; '+N' is line N of this output "
              "and is absent from the earlier one."]
    return "\n".join(header + changes)


def restore(folded, base):
    """Rebuild the original lines from a fold and the lines of the output it refers to."""
    removed, added = set(), {}
    for line in folded.split("\n")[HEADER_LINES:]:
        number, text = line[1:].split("\t", 1)
        if line[0] == "-":
            removed.add(int(number))
        else:
            added[int(number)] = text
    kept = iter([line for number, line in enumerate(base, 1) if number not in removed])
    total = len(base) - len(removed) + len(added)
    return [added[number] if number in added else next(kept) for number in range(1, total + 1)]


class ContentCache:
    """The tool outputs one agent run has been shown in full, and the fold decision over them."""

    def __init__(self, threshold=0.5, min_saving=0.3, min_chars=400, max_context_chars=800_000):
        self.threshold = threshold              # minimum MinHash similarity to an earlier output
        self.min_saving = min_saving            # a fold must be at least this much shorter
        self.min_chars = min_chars              # shorter outputs are passed through untouched
        self.max_context_chars = max_context_chars   # ~200K tokens, well below the harness's compaction budget
        self.index = minhash.LSHIndex()
        self.bases = {}                         # label -> lines of an output shown in full
        self.folded = set()                     # labels whose latest output was shown as a fold
        self.stats = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def fold(self, label, text):
        """What to show the model for the output `text` of the call `label`."""
        start = time.perf_counter()
        shown = self._fold(label, str(text))
        self.stats["outputs"] += 1
        self.stats["folded"] += shown is not text and shown != text
        self.stats["chars_in"] += len(str(text))
        self.stats["chars_out"] += len(shown)
        self.stats["seconds"] += time.perf_counter() - start
        return shown

    def _fold(self, label, text):
        if len(text) < self.min_chars or self.stats["chars_out"] > self.max_context_chars:
            return text
        lines = content_lines(text)
        signature = minhash.signature(minhash.shingles("\n".join(lines)))
        if label in self.folded:                # asked again: the model wants the full text
            self.folded.discard(label)
        else:
            for _, base_label in self.index.query(signature, self.threshold)[:1]:
                base = self.bases[base_label]
                folded = render(label, base_label, base, lines)
                if len(folded) <= (1 - self.min_saving) * len(text) and restore(folded, base) == lines:
                    self.folded.add(label)
                    return folded
        name = label
        while name in self.bases:               # the same call returned something new
            name += "'"
        self.bases[name] = lines
        self.index.add(name, signature)
        return text


def reuse_tools(workdir, cache):
    """The harness's read_file, bash and grep with their output passed through `cache`.

    Pass the result as `Harness(extra_tools=...)`: tools given there replace the built-in
    ones of the same name, so the harness itself stays unmodified.
    """
    from spartacus import tools

    def folding(original):
        def run(**args):
            label = "%s(%s)" % (original.name, ", ".join(str(value) for value in args.values()))
            return cache.fold(label, original.run(**args))
        return dataclasses.replace(original, run=run)

    return [folding(tool) for tool in tools.core_tools(workdir) if tool.name in ("read_file", "bash", "grep")]
