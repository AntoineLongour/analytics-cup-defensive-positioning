# %% 1. Data: download the needed SkillCorner files into data/ (once), then load them
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/"
DATA, FIG = pathlib.Path("data"), pathlib.Path("figures")
FIG.mkdir(exist_ok=True)


def get(rel):
    """Local path of a file from the SkillCorner repo; downloads it if missing."""
    fp = DATA / rel
    if not fp.exists():
        r = requests.get(RAW + rel, timeout=60)
        r.raise_for_status()
        if r.content.startswith(b"version https://git-lfs"):  # raw only serves a pointer for LFS files
            raise ValueError(f"{rel} is stored with Git LFS: use media.githubusercontent.com")
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(r.content)
    return fp


matches = json.loads(get("matches.json").read_bytes())  # fails loudly if not valid JSON
events = pd.concat(pd.read_csv(get(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in matches)
phases = pd.concat(pd.read_csv(get(f"matches/{m['id']}/{m['id']}_phases_of_play.csv")) for m in matches)
print(len(matches), "matches |", len(events), "events |", len(phases), "phases")

# Opponent of each team in each match: (match_id, team_id) -> name of the other team
opponent = {(m["id"], a["id"]): b["short_name"] for m in matches
            for a, b in [(m["home_team"], m["away_team"]), (m["away_team"], m["home_team"])]}
n_matches = pd.Series([t["short_name"] for m in matches for t in (m["home_team"], m["away_team"])]).value_counts()


# %% C. Defensive line height vs ball position
# One row = one player possession. The defending team is the opponent of the player on the ball.
# Only organised defence (high, medium, low block).
BLOCKS = ["high_block", "medium_block", "low_block"]
c = events[(events.event_type == "player_possession") & events.team_out_of_possession_phase_type.isin(BLOCKS)]
c = c.dropna(subset=["x_start", "last_defensive_line_x_start", "last_defensive_line_height_start"]).copy()
c["defending_team"] = [opponent[k] for k in zip(c.match_id, c.team_id)]
c["line_height"] = c.last_defensive_line_height_start  # distance from the last defensive line to its own goal (m)
# x points towards the defended goal: line height + line x = half pitch length (~52.5 m)
assert (c.line_height + c.last_defensive_line_x_start).between(50, 56).mean() > 0.95, "unexpected coordinate convention"
c["ball_dist"] = c.line_height + c.last_defensive_line_x_start - c.x_start  # distance from the ball to the defended goal (m)
c = c[c.ball_dist.between(0, 110)]


def drop_rate(g):
    """Metres the line drops when the ball moves 10 m closer to goal (slope of a straight-line fit)."""
    return 10 * np.polyfit(g.ball_dist, g.line_height, 1)[0]


# Line height compared with the league average for the same ball position (5 m bins):
# > 0 = this team keeps a higher line than the others would with the ball at the same spot
c["line_vs_league"] = c.line_height - c.groupby(c.ball_dist // 5).line_height.transform("mean")
per_match = c.groupby(["defending_team", "match_id"]).line_vs_league.mean()  # each match weighs the same

table = c.pivot_table(index="defending_team", columns="team_out_of_possession_phase_type",
                      values="line_height", aggfunc="mean")[BLOCKS]
table.columns = ["line_high_block_m", "line_medium_block_m", "line_low_block_m"]
table.insert(0, "line_vs_league_m", per_match.groupby(level=0).mean())
table["drop_per_10m"] = c.groupby("defending_team")[["ball_dist", "line_height"]].apply(drop_rate)
table["matches"] = n_matches
table = table.sort_values("line_vs_league_m", ascending=False).round(1)
print(f"League: the line drops {drop_rate(c):.1f} m when the ball moves 10 m closer to goal")
print(table.to_string())

# %% C. Figure 1: the line drops at the same rate for every team
curves = c.groupby(["defending_team", c.ball_dist // 10 * 10 + 5]).line_height.agg(["mean", "size"])
curves = curves[curves["size"] >= 20]["mean"].unstack(0)  # columns = teams; bins with < 20 possessions dropped
league = c.groupby(c.ball_dist // 10 * 10 + 5).line_height.mean()

fig, ax = plt.subplots(figsize=(8, 5))
for team in curves:
    ax.plot(curves.index, curves[team], color="#c8c8c8", lw=1)
ax.plot(league.index, league, color="#257de0", lw=2.5, marker="o", ms=5)
ax.annotate(f"A-League average: the line drops {drop_rate(c):.1f} m\nper 10 m of ball progress",
            (league.index[6], league.iloc[6]), xytext=(20, 25), textcoords="offset points", fontsize=9,
            color="#191919", arrowprops=dict(arrowstyle="-", color="#666666"))
ax.invert_xaxis()  # left = ball far from goal, right = ball close to goal
ax.set_xlabel("Distance from the ball to the defended goal (m)")
ax.set_ylabel("Last defensive line (m from own goal)")
ax.set_title("The defensive line follows the ball almost mechanically (grey: each team)", loc="left", fontsize=12)
ax.grid(color="#eeeeee")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "c_line_vs_ball.png", dpi=150)
plt.show()

# %% C. Figure 2: which teams hold a higher or deeper line, at equal ball position?
order = table.index[::-1]  # highest line at the top
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axvline(0, color="#999999", lw=1)
for i, team in enumerate(order):
    ax.scatter(per_match[team], [i] * len(per_match[team]), color="#c8c8c8", s=25, zorder=2)
    ax.scatter(table.loc[team, "line_vs_league_m"], i, color="#257de0", s=70, zorder=3)
    ax.text(3.3, i, f"{table.loc[team, 'line_vs_league_m']:+.1f} m", va="center", fontsize=9, color="#191919")
ax.set_yticks(range(len(order)), [f"{t} ({table.loc[t, 'matches']})" for t in order], fontsize=9)
ax.set_xlim(-3.5, 3.9)
ax.set_xlabel("Line height vs league average at the same ball position (m)")
ax.set_title("Who defends higher? Blue: team average. Grey: each match. (n matches)",
             loc="left", fontsize=11)
ax.grid(axis="x", color="#eeeeee")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "c_line_by_team.png", dpi=150)
plt.show()
