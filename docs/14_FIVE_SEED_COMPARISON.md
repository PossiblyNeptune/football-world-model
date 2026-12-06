# 14 - Five-seed comparison: mix vs mix+holdlong (2026-12-03, cloud workspace)

Seeds 3 and 4 were added to results_polar/ (mix only) and results_mh/ (mix + holdlong); seeds 0-4 each, 30 held-out episodes per seed (seeds 900000+), identical settings (polar, d64, 2 layers, 4000 steps, repeat 8). MPC with the learned reward head.
Seed-level numbers: mean (sd across 5 seeds).

| Metric | mix | mix + holdlong | diff | Welch p (n=5 v 5) | Mann-Whitney p |
|---|---|---|---|---|---|
| Return (v2) | 14.63 (3.14) | 19.19 (3.03) | +4.56 | 0.048 | 0.095 |
| Ball progress (m) | 0.78 (0.86) | 0.69 (0.62) | -0.09 | 0.85 | 1.0 |
| Closest approach (m) | 8.50 (1.45) | 4.45 (0.87) | -4.04 | 0.001 | 0.008 |
| Goals per episode | 0.01 | 0.00 | | 0.37 | 0.42 |

Per-seed return: mix 15.2, 18.6, 10.0, 13.6, 15.8; mix+holdlong 21.6, 15.4, 17.6, 22.9, 18.5.
Paired by eval-episode index (each episode averaged over the 5 seeds): mean difference +4.56, se 1.75, p = 0.014. Caveat: this pairs the same start states, but the 30 episodes share seed-to-seed model variation that this test does not model; the seed-level Welch test is the more conservative one.
Reference: aim bot 18.73 (se 5.38, n=30 episodes), random -2.06 (se 1.38). BC (same data, 5 seeds): per-seed 17.8, 22.2, 10.4, 31.0, 23.0, mean 20.9 (corrected from 20.3 in an earlier draft).

## Reading
- Closer approach is a clear, robust effect of adding holdlong data (p about 0.001-0.008).
- The return gain is suggestive but borderline: p 0.048 (Welch) / 0.095 (rank test); with several metrics examined, it should not be called settled. The honest summary is "probably higher, +4.6 +/- ~2".
- No improvement in ball progress; essentially no goals. The MPC return comes from getting near the ball (shaping reward), not from moving it toward the goal. It matches the aim bot and is below BC on this metric.
- The mix+holdlong model's forward-effect diagnostic is still wrong (see docs/13), so the planner's gain is not explained by a more accurate action model.
Next candidates: train longer / larger model; reward or planner changes aimed at ball progress (the real bottleneck); ANT / two-embodiment test.
