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
events = pd.concat([pd.read_csv(get(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in matches],
                   ignore_index=True)
phases = pd.concat([pd.read_csv(get(f"matches/{m['id']}/{m['id']}_phases_of_play.csv")) for m in matches], ignore_index=True)
print(len(matches), "matches |", len(events), "events |", len(phases), "phases")

# Opponent of each team in each match: (match_id, team_id) -> name of the other team
opponent = {(m["id"], a["id"]): b["short_name"] for m in matches
            for a, b in [(m["home_team"], m["away_team"]), (m["away_team"], m["home_team"])]}
n_matches = pd.Series([t["short_name"] for m in matches for t in (m["home_team"], m["away_team"])]).value_counts()


# %% A. Does a compact block concede fewer shots?
# One row = one phase of play where the defending team is in an organised block (high, medium or low).
BLOCKS = ["high_block", "medium_block", "low_block"]
P = "team_out_of_possession_"
a = phases[phases[P + "phase_type"].isin(BLOCKS)].dropna(
    subset=[P + "width_start", P + "length_start", P + "width_end", P + "length_end"]).copy()
a["block"] = a[P + "phase_type"]
a["defending_team"] = [opponent[k] for k in zip(a.match_id, a.team_in_possession_id)]
a["area_start"] = a[P + "width_start"] * a[P + "length_start"]  # surface of the defending block (m2)
a["area_end"] = a[P + "width_end"] * a[P + "length_end"]
a["shot"] = a.team_possession_lead_to_shot  # the attack ends in a shot = defensive failure
print(a.groupby("block").agg(phases=("shot", "size"), area_m2=("area_start", "mean"), shot_rate=("shot", "mean")).round(2))

# Compare like with like: quartiles of block surface computed WITHIN each block type
# (1 = the 25 % most compact phases of that block type, 4 = the 25 % most spread)
for when in ["start", "end"]:
    a[f"q_{when}"] = a.groupby("block")[f"area_{when}"].transform(lambda s: pd.qcut(s, 4, labels=False)) + 1
quart = pd.DataFrame({w: a.groupby(f"q_{w}").shot.mean() * 100 for w in ["start", "end"]})
print("% of phases ending in a shot, by compactness quartile (within block type):\n" + quart.round(1).to_string())

# Team level: surface and shots conceded vs the league average for the same block type ("actual - expected")
a["area_vs"] = a.area_start - a.groupby("block").area_start.transform("mean")
a["shot_vs"] = a.shot - a.groupby("block").shot.transform("mean")
table_a = a.groupby("defending_team").agg(block_area_vs_league_m2=("area_vs", "mean"),
                                          shots_vs_expected_per100=("shot_vs", "mean"))
table_a["shots_vs_expected_per100"] *= 100
print(f"Teams: block surface vs shots conceded, r = {table_a.corr().iloc[0, 1]:.2f} ({len(table_a)} teams)")

# %% A. Figure: compactness at the end of a phase tracks danger, compactness at the start does not
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for w, col, label in [("start", "#257de0", "Block surface at the START of the phase"),
                      ("end", "#f47230", "Block surface at the END of the phase")]:
    ax.plot(quart.index, quart[w], color=col, lw=2, marker="o", ms=6)
    ax.annotate(f"{label}\n({quart[w].iloc[0]:.0f}% -> {quart[w].iloc[-1]:.0f}%)", (4, quart[w].iloc[-1]),
                xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color="#191919")
ax.set_xticks([1, 2, 3, 4], ["1\nmost compact", "2", "3", "4\nmost spread"])
ax.set_xlim(0.8, 6.3)
ax.set_ylim(0, None)
ax.set_xlabel("Compactness quartile of the defending block (within its block type)")
ax.set_ylabel("% of phases ending in a shot")
ax.set_title("A compact block is a reaction to danger, not a shield", loc="left", fontsize=12)
ax.grid(axis="y", color="#eeeeee")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "a_compactness_vs_shots.png", dpi=150)
plt.show()

# %% B. Which pressing wins the ball back?
# A pressing chain = successive engagements by one team on the ball carrier (pressing_chain_index, per match).
# Its outcome is written on every row of the chain: "regain", "disruption" or empty (the opponent keeps the ball).
e = events[(events.event_type == "on_ball_engagement") & (events.pressing_chain == True)]
chains = e.groupby(["match_id", "pressing_chain_index"]).agg(
    team_id=("team_id", "first"), end=("pressing_chain_end_type", "first"), third=("third_start", "first"))
team_name = {t["id"]: t["short_name"] for m in matches for t in (m["home_team"], m["away_team"])}
chains["team"] = chains.team_id.map(team_name)  # on_ball_engagement rows carry the pressing team
chains["regain"] = chains.end == "regain"
print(f"{len(chains)} pressing chains, {chains.regain.mean():.0%} end with a regain")
print("By third where the chain starts (pressing team's view):\n" + chains.groupby("third").regain.agg(["mean", "size"]).round(2).to_string())
table_b = chains.groupby("team").agg(pressing_regain_pct=("regain", "mean"), pressing_chains=("regain", "size"))
table_b["pressing_regain_pct"] *= 100

# %% B. Figure: share of pressing chains that win the ball back, by team
tb = table_b.sort_values("pressing_regain_pct")
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(tb.index, tb.pressing_regain_pct, color="#257de0", height=0.6)
ax.axvline(chains.regain.mean() * 100, color="#666666", lw=1, ls="--")
ax.text(chains.regain.mean() * 100, len(tb) - 0.4, f" league {chains.regain.mean():.0%}", fontsize=8, color="#666666")
for i, (team, row) in enumerate(tb.iterrows()):
    ax.text(row.pressing_regain_pct + 0.5, i, f"{row.pressing_regain_pct:.0f}%  (n={row.pressing_chains:.0f})",
            va="center", fontsize=8, color="#191919", bbox=dict(fc="white", ec="none", pad=0.5))
ax.set_xlim(0, 55)
ax.set_xlabel("% of pressing chains ending in a ball regain")
ax.set_title("Who wins the ball back when pressing? (n = pressing chains)", loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "b_pressing_regain.png", dpi=150)
plt.show()

# %% C. Defensive line height vs ball position
# One row = one player possession. The defending team is the opponent of the player on the ball.
# Only organised defence (high, medium, low block).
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

table_c = c.pivot_table(index="defending_team", columns="team_out_of_possession_phase_type",
                      values="line_height", aggfunc="mean")[BLOCKS]
table_c.columns = ["line_high_block_m", "line_medium_block_m", "line_low_block_m"]
table_c.insert(0, "line_vs_league_m", per_match.groupby(level=0).mean())
table_c["drop_per_10m"] = c.groupby("defending_team")[["ball_dist", "line_height"]].apply(drop_rate)
table_c["matches"] = n_matches
table_c = table_c.sort_values("line_vs_league_m", ascending=False).round(1)
print(f"League: the line drops {drop_rate(c):.1f} m when the ball moves 10 m closer to goal")
print(table_c.to_string())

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
order = table_c.index[::-1]  # highest line at the top
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axvline(0, color="#999999", lw=1)
for i, team in enumerate(order):
    ax.scatter(per_match[team], [i] * len(per_match[team]), color="#c8c8c8", s=25, zorder=2)
    ax.scatter(table_c.loc[team, "line_vs_league_m"], i, color="#257de0", s=70, zorder=3)
    ax.text(3.3, i, f"{table_c.loc[team, 'line_vs_league_m']:+.1f} m", va="center", fontsize=9, color="#191919")
ax.set_yticks(range(len(order)), [f"{t} ({table_c.loc[t, 'matches']})" for t in order], fontsize=9)
ax.set_xlim(-3.5, 3.9)
ax.set_xlabel("Line height vs league average at the same ball position (m)")
ax.set_title("Who defends higher? Blue: team average. Grey: each match. (n matches)",
             loc="left", fontsize=11)
ax.grid(axis="x", color="#eeeeee")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "c_line_by_team.png", dpi=150)
plt.show()

# %% Team defensive profile: A + B + C in one table
profile = pd.concat([table_c[["line_vs_league_m"]], table_a, table_b], axis=1)
profile.index.name = "team"
profile["matches"] = n_matches
profile = profile.sort_values("line_vs_league_m", ascending=False).round(1)
profile.to_csv(FIG / "team_profile.csv")
print(profile.to_string())
print("Correlations between team metrics (13 teams, read with caution):\n" + profile.drop(columns=["pressing_chains", "matches"]).corr().round(2).to_string())
