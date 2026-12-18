# Stretched, not wide: what raw tracking reveals about the blocks that concede shots

**Analytics Cup 2.0 (SkillCorner × PySport) · Football · Defensive Positioning** — Antoine Longour
Video (1 min): *[YouTube link]*

## TL;DR

A block's raw shape mostly tells you where the ball is. Once the ball's influence is removed with tracking data, a clear signal appears: in the 10 s before a shot against an organised block, the block is **1.8 m longer than expected** (95% CI +0.7 to +3.0 m) while its width is normal. Teams whose block is more stretched than expected also concede more shots than expected (**r = 0.76**, 13 teams). What concedes is the gap between the lines, not the width.

## Why this question

"Stay compact" is defending's first rule, but compactness numbers mix how a team defends with where the ball is. This project separates the two.

## Data

SkillCorner open data only: 20 A-League 2024/25 matches (tracking at 10 fps, dynamic events, phases of play).

## Method

1. **The naive picture.** Within each block type (high, medium or low), I split 5,485 phases into compactness quartiles. At the end of a phase, the most compact quarter concedes a shot in 17% of phases (95% CI 15–20%), the most spread quarter in 6% (5–8%). Compact blocks seem to concede more, but they shrink *because* the ball reached the box.
2. **The line follows the ball.** The last line drops 5.3 m for every 10 m the ball advances, and every team does this at almost the same rate (5.1 to 5.4 m).
3. **Rebuilding the block from raw tracking.** For each frame and team, I take the bounding box of the 10 outfield players: its width, its length (depth), and the height of the deepest player. It matches SkillCorner's own metrics: **r = 0.991 for width, 0.999 for line height**.
4. **Expected shape.** For each of the 597,974 open-play defending frames, the expected shape is the league average for the same ball cell (5 m band of distance to goal × central, half-space or wide lane) and the same block type. Residual = actual − expected.
5. **Event study.** I follow the block through the 10 s before each of the 299 open-play shots that started against an organised block. Confidence intervals come from a bootstrap that resamples whole matches (1,000 draws).

## Results

![Block shape vs expected before a shot](figures/fig3_stretched_before_shots.png)

*Figure 1. Block shape minus the shape expected for the same ball position and block type, 10 s before 299 shots. Shaded: 95% intervals.*

- **Length: +1.8 m** (+0.7 to +3.0) throughout the build-up: the lines are too far apart.
- **Width: −0.3 m** (−0.9 to +0.4): as expected.
- **Last line: +0.7 m higher than expected** (+0.3 to +1.2), leaving space behind it. It drops below expected only in the last second.

| Team (matches) | Stretch (m) | Shots vs exp. /100 | Line vs league (m) | Press regains |
|---|---|---|---|---|
| Wellington P FC (3) | +1.9 | +4.9 | −0.8 | 33% |
| Sydney FC (2) | +1.2 | +2.2 | +1.3 | 43% |
| Adelaide United (3) | +1.1 | +3.1 | +0.1 | 33% |
| Macarthur FC (2) | +0.7 | +2.0 | −0.8 | 21% |
| Auckland FC (7) | +0.4 | −0.6 | +1.1 | 35% |
| Melbourne V FC (4) | 0.0 | +0.1 | +1.5 | 32% |
| Perth Glory (2) | 0.0 | +0.3 | −1.2 | 30% |
| Western Sydney (2) | −0.2 | +0.7 | −1.6 | 24% |
| Melbourne City (3) | −0.4 | −7.8 | +1.4 | 43% |
| Brisbane FC (3) | −0.6 | −0.2 | −0.3 | 30% |
| Western United (4) | −0.6 | 0.0 | +0.4 | 36% |
| CC Mariners (4) | −0.8 | −1.0 | −0.8 | 19% |
| Newcastle (1) | −2.5 | −5.4 | −0.6 | 16% |

*Table 1. Stretch: how much longer than expected a team's organised block is. Shots vs expected: shots conceded minus the league rate for the same block type, per 100 phases. Line vs league: line height at equal ball position. Press regains: share of pressing chains that win the ball back.*

- **Stretch goes with shots conceded:** r = 0.76 (bootstrap 95% CI 0.49–0.99); r = 0.68 without Newcastle, who played a single match.
- **A higher line goes with better pressing:** r = 0.72 (0.47–0.89). Across the 1,567 pressing chains, 32% win the ball back: 37% when the chain starts in the attacking third, 30% in the middle third.
- **Melbourne City combines both:** a high line, a block shorter than expected, joint-best pressing (43%), and 7.8 fewer shots than expected per 100 phases.

## So what for a coach

Track **stretch vs expected**, not raw compactness: before a shot, the warning sign is the distance between the lines. A high line pays off when the block stays short and the press wins the ball back.

## Limitations

- 1 to 7 matches per team, so team figures are indicative. The shot-level result is the robust one.
- A bounding box reacts to a single player (for example, a forward who stays high). A convex-hull version would be a useful check.
- These are correlations, and shots are not goals. Tracking is extrapolated (about 97% of player identities are correct).

## Reproduce

```bash
git clone https://github.com/AntoineLongour/analytics-cup-defensive-positioning
cd analytics-cup-defensive-positioning
pip install -r requirements.txt
python defending.py   # quick self-check
python analysis.py    # every number and figure
```

The first run downloads ~90 MB of CSV and streams ~1.8 GB of tracking (a few minutes); only a per-frame summary is cached in the git-ignored `data/`. Later runs take ~10 s.

## Reuse

`defending.py` works on any open-data match: `team_shapes(match)` returns the outfield block for every frame and team, plus the ball. `figures/` holds supporting charts.

## Credits

Data: SkillCorner open data. Libraries: pandas, NumPy, Matplotlib, Requests. Licence: MIT.
