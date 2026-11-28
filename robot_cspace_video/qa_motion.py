"""QA: list every time interval where the arm touches something it should not
(intended collisions are the three scripted 'bonk' moments)."""
import numpy as np
import scenes as S

ok_windows = [(S.T["hit1"] - 0.05, S.T["back1"] + 0.3),
              (S.T["hit2"] - 0.6, S.T["probe0"] + 3.6),
              (S.T["hit3"] - 0.6, S.e("plan2") + 1.8)]
visible_ws = lambda t: S.WS_ALPHA(t) > 0.01 or (S.T["wind0"] < t < S.T["unroll"])
bad, cur = [], None
for t in np.arange(0, S.DUR, 1 / 30):
    q = S.M(t)
    l1, l2, kinds = S.hit_state(q, t)
    hit = bool(kinds) and visible_ws(t) and not any(a <= t <= b for a, b in ok_windows)
    if hit and cur is None:
        cur = [t, t, set(kinds)]
    elif hit:
        cur[1] = t
        cur[2] |= kinds
    elif cur is not None:
        bad.append(cur)
        cur = None
if cur:
    bad.append(cur)
for a, b, k in bad:
    print(f"  unintended contact {a:7.2f} - {b:7.2f}  {sorted(k)}")
print("total", len(bad), "intervals")
