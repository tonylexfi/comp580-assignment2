"""MinHash signatures and LSH banding over three-word shingles.

A text becomes the set of its word 3-grams; 128 universal hash functions each keep
the smallest hash of that set, and the share of positions on which two signatures
agree estimates the Jaccard similarity of the two sets. The LSH index cuts every
signature into bands and only compares texts that collide in at least one band.
Only `hashlib` (to turn a shingle into an integer) and `random` (to draw the hash
functions from a fixed seed) are used; the MinHash and LSH logic is all here.
"""

import hashlib
import random
import re
from collections import defaultdict

NUM_HASHES = 128
SHINGLE_WORDS = 3
SEED = 580
PRIME = (1 << 61) - 1          # a Mersenne prime larger than any 60-bit shingle hash

_rng = random.Random(SEED)
COEFFS = [(_rng.randrange(1, PRIME), _rng.randrange(PRIME)) for _ in range(NUM_HASHES)]


def tokens(text):
    """Lower-case alphanumeric words, so case, punctuation and line wrapping do not count."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def shingles(text, k=SHINGLE_WORDS):
    """The set of k-word shingles of a text (the whole text when it is shorter than k words)."""
    words = tokens(text)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _shingle_hash(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big") >> 4


def signature(shingle_set):
    """The MinHash signature: for each hash function h(x) = (a*x + b) mod p, the minimum over the set."""
    values = [_shingle_hash(s) for s in shingle_set]
    if not values:
        return tuple([PRIME] * NUM_HASHES)
    return tuple(min((a * x + b) % PRIME for x in values) for a, b in COEFFS)


def similarity(sig_a, sig_b):
    """Estimated Jaccard similarity: the fraction of hash functions whose minima agree."""
    if sig_a[0] == PRIME or sig_b[0] == PRIME:      # an empty text resembles nothing
        return 0.0
    return sum(a == b for a, b in zip(sig_a, sig_b)) / len(sig_a)


def jaccard(set_a, set_b):
    """Exact Jaccard similarity, used by the tests and plots to check the estimate."""
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union else 0.0


class LSHIndex:
    """Banded LSH over MinHash signatures.

    With b bands of r rows, two texts of similarity s share a bucket with probability
    1 - (1 - s^r)^b; the default 64 x 2 finds a pair at s = 0.3 with probability 0.998
    and one at s = 0.05 with probability 0.15, so `query` compares few signatures.
    """

    def __init__(self, bands=64, rows=2):
        if bands * rows > NUM_HASHES:
            raise ValueError("bands * rows must not exceed %d" % NUM_HASHES)
        self.bands, self.rows = bands, rows
        self.buckets = [defaultdict(list) for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        return [sig[i * self.rows:(i + 1) * self.rows] for i in range(self.bands)]

    def add(self, key, sig):
        """Index a signature under a key (a later add with the same key replaces nothing: keys are unique)."""
        self.signatures[key] = sig
        if sig[0] != PRIME:
            for bucket, band in zip(self.buckets, self._band_keys(sig)):
                bucket[band].append(key)

    def candidates(self, sig):
        """Keys that share at least one band with the signature."""
        found = set()
        for bucket, band in zip(self.buckets, self._band_keys(sig)):
            found.update(bucket.get(band, ()))
        return found

    def query(self, sig, threshold=0.0):
        """(similarity, key) for every candidate at or above the threshold, most similar first."""
        scored = ((similarity(sig, self.signatures[key]), key) for key in self.candidates(sig))
        return sorted((pair for pair in scored if pair[0] >= threshold), key=lambda p: (-p[0], str(p[1])))

    def __len__(self):
        return len(self.signatures)
