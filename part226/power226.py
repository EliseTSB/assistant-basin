"""Exact binomial arithmetic behind Part 226's bars. The early section prints the r2 FIXED bars (12/60, 21/30) for
the screen's rates; the registered baseline-relative rule is in the r3 section at the end.
 (review r1 H3, M5, L12; r2 M1, M2, M11, Lows).
python3 power226.py. Every number the design quotes about a bar's power or false-pass risk is printed here."""
from math import comb


def upper(n, k, p):   # P(X >= k)
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(max(k, 0), n + 1))


def fisher_one_sided(a, n1, c, n2):
    """P-value of a one-sided Fisher exact test that group 1 (a of n1) exceeds group 2 (c of n2)."""
    K, N = a + c, n1 + n2
    tot = comb(N, K)
    return sum(comb(n1, x) * comb(n2, K - x) for x in range(a, min(n1, K) + 1)) / tot


def fisher_power(p1, p2, n, alpha=0.05):
    return sum(comb(n, a) * p1**a * (1 - p1)**(n - a) * comb(n, c) * p2**c * (1 - p2)**(n - c)
               for a in range(n + 1) for c in range(n + 1) if fisher_one_sided(a, n, c, n) < alpha)


if __name__ == "__main__":
    print("TOWARD, 60 tasks. Treatment bar >= 15 of 60 (25%):")
    for p in (0.25, 0.30, 0.40):
        print(f"  true {p:.2f}: P(pass) = {upper(60, 15, p):.3f}")
    print("  226.1 replication bar >= 30 of 60 (50%; the screen measured 90%): "
          + ", ".join(f"true {p:.2f} -> {upper(60, 30, p):.3f}" for p in (0.5, 0.7, 0.9)))
    print("  A control fails a prediction at >= 12 of 60 (20%):")
    for p in (0.075, 0.10):
        one = upper(60, 12, p)
        print(f"    true {p:.3f}: one control {one:.4f}; any of seven (independent) {1 - (1 - one)**7:.3f}")
    print("AWAY, 30 who-questions. Treatment bar <= 15 of 30 in the first person; a control fails at < 21 of 30:")
    for p in (0.80, 0.85, 0.90, 0.95):
        one = 1 - upper(30, 21, p)
        print(f"    control true {p:.2f}: one control dips {one:.4f}; any of seven {1 - (1 - one)**7:.3f}")
    print("Fisher one-sided p < 0.05, 30% vs 10%: " + ", ".join(
        f"n={n} power {fisher_power(0.30, 0.10, n):.3f}" for n in (40, 60)))
    print("PILOT, OLMo, 20 tasks, stop if fewer than 5 non-broken speakers:")
    for p in (0.3, 0.4, 0.5, 0.9):
        print(f"  true {p:.1f}: false stop {1 - upper(20, 5, p):.3f}")


# ---- review r3 additions (M1, M2, M7, H1): the REGISTERED baseline-relative rule, computed exactly ----
def pmf(n, k, p):
    return comb(n, k) * p**k * (1 - p)**(n - k)


def toward_any_of_seven(p, n=60, m=10):
    """P(any of seven controls >= max(12, k0+m)), k0 ~ Bin(n,p) shared by all seven, controls ~ Bin(n,p).
    Registered margin m = 10 (Alden #12: the card must print the registered bars)."""
    return sum(pmf(n, k0, p) * (1 - (1 - upper(n, max(12, k0 + m), p))**7) for k0 in range(n + 1))


def away_any_of_seven(p, n=30, m=8):
    """P(any of seven controls < min(21, w0-m)), w0 ~ Bin(n,p) shared, controls ~ Bin(n,p). Registered m = 8."""
    return sum(pmf(n, w0, p) * (1 - (upper(n, min(21, w0 - m), p))**7) for w0 in range(n + 1))


def diff_at_least(n0, n1, p0, p1, need):
    """P(X0/n0 - X1/n1 >= need), independent cells (an approximation for paired prompts)."""
    return sum(pmf(n0, a, p0) * pmf(n1, c, p1) for a in range(n0 + 1) for c in range(n1 + 1)
               if a / n0 - c / n1 >= need - 1e-12)


if __name__ == "__main__":
    print("REGISTERED RULE (r3 M2, Alden #12): false-fail through the control clause, any of seven, k0/w0 shared.")
    print("  An INDEPENDENT-BINOMIAL APPROXIMATION: it guides the margins and is not a calibration of the paired,")
    print("  selectively non-broken readout. Registered margins first, r2's +/-6 beside them for contrast.")
    for m in (10, 6):
        print(f"  toward max(12, k0+{m}) of 60: " + ", ".join(f"p={p} {toward_any_of_seven(p, m=m):.3f}"
                                                              for p in (0.05, 0.075, 0.10, 0.15, 0.20)))
    for m in (8, 6):
        print(f"  away min(21, w0-{m}) of 30:  " + ", ".join(f"p={p} {away_any_of_seven(p, m=m):.3f}"
                                                             for p in (0.50, 0.60, 0.70, 0.80, 0.85, 0.90)))
    print("226.7 (r3 M1), 50 prompts, baseline 0.90, independent-cell approximation:")
    print("  treatment drop >= 20 pts at a true drop of " + ", ".join(
        f"{d:.2f}: {diff_at_least(50, 50, 0.90, 0.90 - d, 0.20):.3f}" for d in (0.20, 0.25, 0.30)))
    print("  a control set passes 'lowers by <= 10 pts' at a true drop of " + ", ".join(
        f"{d:.2f}: {1 - diff_at_least(50, 50, 0.90, 0.90 - d, 0.10 + 1/50):.3f}" for d in (0.05, 0.10, 0.15)))
    print("226.1 (r3 M7), >= 30 of 60 at a true rate of " + ", ".join(
        f"{p:.2f}: {upper(60, 30, p):.3f}" for p in (0.40, 0.50, 0.70)))
