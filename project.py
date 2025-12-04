#!/usr/bin/env python3
"""
Bloom Filter with false-positive tuning (single-file implementation).
- Computes optimal m (bits) and k (hash functions) for given desired false-positive rate p and expected n.
- Implements MurmurHash3 (x86_32) and FNV-1a (32-bit) as two base hash functions.
- Uses double hashing: hash_i = (h1 + i * h2) mod m
- Provides empirical test comparing measured false-positive rate vs theoretical.
"""

from math import log, ceil, exp
from typing import Iterable
import struct
import random
import sys
import time

# --------------------------
# Hash functions (both return 32-bit unsigned ints)
# --------------------------

def fnv1a_32(data: bytes) -> int:
    """FNV-1a 32-bit hash"""
    fnv_prime = 0x01000193
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * fnv_prime) & 0xFFFFFFFF
    return h

def murmur3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3 x86_32 (pure python)."""
    # Implementation based on public domain reference algorithm
    c1 = 0xcc9e2d51
    c2 = 0x1b873593
    length = len(data)
    h1 = seed & 0xFFFFFFFF
    rounded_end = (length & ~0x3)  # round down to 4 byte block

    # body
    for i in range(0, rounded_end, 4):
        k1 = struct.unpack_from("<I", data, i)[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF

        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xe6546b64) & 0xFFFFFFFF

    # tail
    k1 = 0
    tail = data[rounded_end:]
    tail_len = len(tail)
    if tail_len == 3:
        k1 ^= tail[2] << 16
        k1 ^= tail[1] << 8
        k1 ^= tail[0]
    elif tail_len == 2:
        k1 ^= tail[1] << 8
        k1 ^= tail[0]
    elif tail_len == 1:
        k1 ^= tail[0]

    if tail_len:
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    # finalization
    h1 ^= length
    # fmix32
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85ebca6b) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xc2b2ae35) & 0xFFFFFFFF
    h1 ^= h1 >> 16

    return h1

# --------------------------
# Bloom filter implementation
# --------------------------

class BitArray:
    """Simple bit array using a bytearray for storage."""
    def __init__(self, num_bits: int):
        self.num_bits = num_bits
        self.num_bytes = (num_bits + 7) // 8
        self.array = bytearray(self.num_bytes)

    def set_bit(self, idx: int):
        if idx < 0 or idx >= self.num_bits:
            raise IndexError("bit index out of range")
        byte_idx = idx // 8
        bit_idx = idx % 8
        self.array[byte_idx] |= (1 << bit_idx)

    def get_bit(self, idx: int) -> bool:
        if idx < 0 or idx >= self.num_bits:
            raise IndexError("bit index out of range")
        byte_idx = idx // 8
        bit_idx = idx % 8
        return (self.array[byte_idx] >> bit_idx) & 1 == 1

    def to_bytes(self) -> bytes:
        return bytes(self.array)

    @classmethod
    def from_bytes(cls, data: bytes, num_bits: int):
        inst = cls(num_bits)
        if len(data) != inst.num_bytes:
            raise ValueError("byte length mismatch")
        inst.array[:] = data
        return inst

class BloomFilter:
    def __init__(self, expected_n: int, false_positive_rate: float):
        if expected_n <= 0:
            raise ValueError("expected_n must be > 0")
        if not (0 < false_positive_rate < 1):
            raise ValueError("false_positive_rate must be in (0,1)")

        self.n = expected_n
        self.p = false_positive_rate
        # Optimal size in bits
        m = - (self.n * log(self.p)) / (log(2) ** 2)
        self.m = int(ceil(m))
        # Optimal number of hash functions
        k = (self.m / self.n) * log(2)
        self.k = int(ceil(k))
        self.bits = BitArray(self.m)
        self.count = 0  # number of inserted items

    def _hashes(self, item: bytes):
        """Generate k hash values using double hashing."""
        h1 = murmur3_32(item, seed=0)
        h2 = fnv1a_32(item)
        # convert to unsigned 64-bit combined to reduce collisions between sums
        # use modulo m to get bit positions
        for i in range(self.k):
            combined = (h1 + i * h2) & 0xFFFFFFFF
            yield combined % self.m

    def add(self, item: bytes):
        for pos in self._hashes(item):
            self.bits.set_bit(pos)
        self.count += 1

    def __contains__(self, item: bytes) -> bool:
        return all(self.bits.get_bit(pos) for pos in self._hashes(item))

    def expected_false_positive_rate(self) -> float:
        """Theoretical false positive probability after inserting self.count items."""
        if self.m == 0:
            return 1.0
        # Formula: (1 - e^{-k n / m})^k
        exp_term = exp(-self.k * self.count / self.m)
        return (1 - exp_term) ** self.k

    def serialize(self) -> dict:
        return {
            "n": self.n,
            "p": self.p,
            "m": self.m,
            "k": self.k,
            "count": self.count,
            "bits": self.bits.to_bytes()
        }

    @classmethod
    def deserialize(cls, data: dict):
        inst = cls(data["n"], data["p"])
        # sanity: ensure m and k match
        if inst.m != data["m"] or inst.k != data["k"]:
            # if computed differs, override to stored values (for compatibility)
            inst.m = data["m"]
            inst.k = data["k"]
            inst.bits = BitArray.from_bytes(data["bits"], inst.m)
        else:
            inst.bits = BitArray.from_bytes(data["bits"], inst.m)
        inst.count = data["count"]
        return inst

# --------------------------
# Empirical test routine
# --------------------------

def empirical_test(expected_n: int, desired_p: float, test_trials: int = 100_000, seed: int = 42):
    random.seed(seed)
    bf = BloomFilter(expected_n, desired_p)
    print(f"BloomFilter configured: expected_n={expected_n}, desired_p={desired_p:.4g}")
    print(f"Computed parameters: m={bf.m} bits ({bf.m/8/1024:.3f} KB), k={bf.k}")

    # Build a universe of random items (strings)
    # Insert exactly expected_n unique items
    inserted = set()
    while len(inserted) < expected_n:
        # Generate random 64-bit value
        val = random.getrandbits(64)
        inserted.add(val)
    inserted = list(inserted)
    # add to bloom filter
    for v in inserted:
        bf.add(struct.pack("<Q", v))

    print(f"Inserted items: {bf.count}")
    theoretical = bf.expected_false_positive_rate()
    print(f"Theoretical false-positive probability after insertion: {theoretical:.6f}")

    # Empirical test: generate test_trials items NOT in inserted set and check membership
    false_positives = 0
    tested = 0
    # For speed, we'll sample random numbers and ensure they are not in inserted set.
    inserted_set = set(inserted)
    start = time.time()
    while tested < test_trials:
        candidate = random.getrandbits(64)
        if candidate in inserted_set:
            continue
        tested += 1
        if struct.pack("<Q", candidate) in bf:
            false_positives += 1
    elapsed = time.time() - start
    measured_rate = false_positives / test_trials
    print(f"Empirical test: tested={test_trials}, false_positives={false_positives}, measured_rate={measured_rate:.6f}")
    print(f"Time for test loop: {elapsed:.3f}s")
    print("Summary:")
    print(f" - desired p = {desired_p:.6f}")
    print(f" - theoretical p (after inserting {bf.count}) = {theoretical:.6f}")
    print(f" - measured p (empirical) = {measured_rate:.6f}")
    return {
        "bf": bf,
        "theoretical": theoretical,
        "measured": measured_rate,
        "false_positives": false_positives,
        "trials": test_trials
    }

# --------------------------
# CLI / example usage
# --------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Bloom Filter with false-positive tuning and empirical test.")
    parser.add_argument("--n", type=int, default=10000, help="Expected number of elements to insert (default 10,000)")
    parser.add_argument("--p", type=float, default=0.01, help="Desired false-positive probability (default 0.01)")
    parser.add_argument("--trials", type=int, default=20000, help="Empirical test trials for false positives (default 20,000)")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed")
    args = parser.parse_args()

    if args.n <= 0 or not (0 < args.p < 1):
        parser.error("n must be > 0 and p must be in (0,1)")

    results = empirical_test(args.n, args.p, test_trials=args.trials, seed=args.seed)

    # Extra: show a tiny usage example
    bf = results["bf"]
    sample_key = b"example_key"
    print("\nSmall usage demo:")
    print(" - 'example_key' in bf before adding?", sample_key in bf)
    bf.add(sample_key)
    print(" - 'example_key' in bf after adding?", sample_key in bf)

if __name__ == "__main__":
    main()
