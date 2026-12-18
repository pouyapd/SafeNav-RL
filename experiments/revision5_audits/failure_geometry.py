"""
failure_geometry.py — geometry of failed episodes (exploratory, descriptive). Used for the test set and for the shift data.

Keep-out distance of an obstacle = radius + 0.3 m (robot) + 0.3 m (margin). "Line blocked" = the straight segment to the goal
passes through a keep-out disc. Categories of a stop, in this order:
  inside the margin          smallest barrier < 0 (possible only without the filter)
  obstacle in the way, near  line to the goal blocked, smallest obstacle barrier below 0.5 m
  obstacle in the way, far   line to the goal blocked, smallest obstacle barrier at least 0.5 m
  free line to the goal      line to the goal not blocked
"""
import numpy as np
import pandas as pd

KEEP, CATS = 0.6, ["inside the margin", "obstacle in the way, near", "obstacle in the way, far", "free line to the goal"]


def segment_barrier(p, q, obs):
    """Smallest (distance from the segment p-q to an obstacle centre) - keep-out radius."""
    d = q - p
    t = np.clip(((obs[:, :2] - p) @ d) / max(float(d @ d), 1e-12), 0, 1)
    return float((np.linalg.norm(p + t[:, None] * d - obs[:, :2], axis=1) - obs[:, 2] - KEEP).min())


def features(start, goal, end, heading, obs):
    start, goal, end, obs = (np.asarray(x, float) for x in (start, goal, end, obs))
    b = np.linalg.norm(end - obs[:, :2], axis=1) - obs[:, 2] - KEEP
    wall = float(min(end.min(), 10 - end.max()) - 0.4)
    i = int(b.argmin())
    wrap = lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi)   # noqa: E731
    to_goal = np.arctan2(*(goal - end)[::-1])
    to_obs = np.arctan2(*(obs[i, :2] - end)[::-1])
    blocked = segment_barrier(end, goal, obs) < 0
    near = float(b.min())
    cat = CATS[0] if min(near, wall) < 0 else CATS[3] if not blocked else CATS[1] if near < 0.5 else CATS[2]
    return {"start_line_blocked": segment_barrier(start, goal, obs) < 0, "n_obstacles": len(obs), "start_goal_m": float(np.linalg.norm(goal - start)),
            "end_goal_m": float(np.linalg.norm(goal - end)), "progress_m": float(np.linalg.norm(goal - start) - np.linalg.norm(goal - end)),
            "end_line_blocked": blocked, "end_obstacle_barrier_m": near, "end_wall_barrier_m": wall, "heading_error_deg": float(np.degrees(wrap(to_goal - heading))),
            "goal_vs_obstacle_deg": float(np.degrees(wrap(to_goal - to_obs))), "category": cat}


def odds_ratio(x, y):
    """Odds ratio of y (0/1) for x (0/1) with 0.5 added to every cell."""
    a, b, c, d = (((x == i) & (y == j)).sum() + 0.5 for i, j in ((1, 1), (1, 0), (0, 1), (0, 0)))
    return a * d / (b * c)


def scenario_bootstrap(df, col, y, n=2000, seed=12345):
    """Rate of y with col = 1 minus rate with col = 0; scenarios and training seeds resampled."""
    rng = np.random.default_rng(seed)
    m = df.pivot_table(index="train_seed", columns="episode_seed", values=y)
    f = df.groupby("episode_seed")[col].first().reindex(m.columns).to_numpy(bool)
    m, out = m.to_numpy(float), []
    for _ in range(n):
        s, c = rng.integers(m.shape[0], size=m.shape[0]), rng.integers(m.shape[1], size=m.shape[1])
        p, g = m[s][:, c].mean(0), f[c]
        out.append(p[g].mean() - p[~g].mean() if g.any() and (~g).any() else np.nan)
    p = m.mean(0)
    return 100 * p[f].mean(), 100 * p[~f].mean(), *(100 * np.nanpercentile(out, [2.5, 97.5]))
