# SPDX-License-Identifier: Apache-2.0
"""Success rates of closed-loop evals and paired comparisons of checkpoints (pure Python, host-side).

- One checkpoint: success count, rate, standard error and the 95% Wilson score interval.
- Two checkpoints evaluated on the same scene manifest: their episodes are paired by manifest episode and repeat
  (``scene_manifest``, ``manifest_episode``, ``repeat`` in ``eval_results.jsonl``). The 2x2 table of paired
  outcomes gives the difference in success rate with Newcombe's hybrid score interval for paired proportions
  (Newcombe 1998, method 10) and the exact two-sided McNemar p-value (binomial test on the discordant pairs).

Used by scripts/eval_compare.py and the eval card (scripts/eval_push.py).
"""

from __future__ import annotations

import math
from collections import Counter

Z95 = 1.959963984540054  # two-sided 95%

# deepest phase a vial reached, in order (definitions at TestEpisodes.PHASES in utils/test_episodes.py, which
# records them; defined here so the host-side tools don't import the sim package)
PHASES = ("not_lifted", "lifted", "over_rack", "in_slot", "seated", "placed")


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (no continuity correction)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(k: int, n: int) -> dict:
    """k/n with its standard error and 95% Wilson interval."""
    lo, hi = wilson(k, n)
    p = k / n if n else math.nan
    return {"k": k, "n": n, "rate": p, "se": math.sqrt(p * (1 - p) / n) if n else math.nan,
            "wilson_low": lo, "wilson_high": hi}


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: the discordant pairs b (only the first succeeded) and c (only the second)
    against Binomial(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
    """Difference p1 - p2 of two paired success rates and Newcombe's (1998) method-10 interval.

    a: both succeeded, b: only the first, c: only the second, d: neither. p1 = (a + b) / n, p2 = (a + c) / n.
    """
    n = a + b + c + d
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > 0:  # Newcombe's continuity-corrected phi for a positive association
            num = max(num - n / 2, 0.0)
        phi = num / math.sqrt(den)
    diff = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (diff, max(-1.0, diff - dl), min(1.0, diff + du))


def episode_key(r: dict) -> tuple:
    """What pairs two checkpoints' episodes: the manifest (hash), its episode and the repeat."""
    rep = r.get("repeat", (r.get("language") or {}).get("repeat", 0))
    return (r["scene_manifest"], r["manifest_episode"], rep)


def outcomes(res: list[dict], metric: str = "success") -> dict[tuple, bool]:
    """Episode key -> outcome for one checkpoint's eval_results.jsonl lines. Episodes without a manifest key or
    without an outcome (a control trial's named success is None) are left out. Raises on a key seen twice: one
    eval dataset should hold one checkpoint's run of the manifest."""
    out = {}
    for r in res:
        if r.get("manifest_episode") is None or r.get(metric) is None:
            continue
        k = episode_key(r)
        if k in out:
            raise ValueError(f"manifest episode {k[1]} (repeat {k[2]}) appears twice; evaluate each checkpoint into "
                             f"its own --repo_root")
        out[k] = bool(r[metric])
    return out


def paired(first: dict[tuple, bool], second: dict[tuple, bool]) -> dict:
    """Paired comparison of two checkpoints' outcomes (from :func:`outcomes`) on their common episodes."""
    m1, m2 = {k[0] for k in first}, {k[0] for k in second}
    if m1 != m2:
        raise ValueError(f"different scene manifests ({sorted(m1)} vs {sorted(m2)}): the episodes don't pair")
    keys = sorted(first.keys() & second.keys())
    a = sum(first[k] and second[k] for k in keys)
    b = sum(first[k] and not second[k] for k in keys)
    c = sum(second[k] and not first[k] for k in keys)
    d = len(keys) - a - b - c
    diff, lo, hi = newcombe_paired(a, b, c, d)
    return {"pairs": len(keys), "unpaired_first": len(first) - len(keys), "unpaired_second": len(second) - len(keys),
            "both": a, "only_first": b, "only_second": c, "neither": d,
            "first": rate(a + b, len(keys)), "second": rate(a + c, len(keys)),
            "diff": diff, "newcombe_low": lo, "newcombe_high": hi, "mcnemar_p": mcnemar_exact(b, c)}


def phase_pmf(res: list[dict], key: str = "phase", failures_only: bool = True) -> dict[str, dict]:
    """Episodes per deepest phase reached, in PHASES order (count and share). By default only failed episodes."""
    rows = [r for r in res if r.get(key) is not None and not (failures_only and r.get("success"))]
    n = len(rows)
    cnt = Counter(r[key] for r in rows)
    return {p: {"k": cnt.get(p, 0), "share": cnt.get(p, 0) / n if n else math.nan} for p in PHASES}
