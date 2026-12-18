# %% 0. Setup: data is downloaded once into data/ (never committed); reusable helpers live in defending.py
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from defending import defended_goal_x, load_csvs, load_match, load_matches, team_shapes

FIG = pathlib.Path("figures")
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c8c8c8", "#191919", "#666666"
BLOCKS = ["high_block", "medium_block", "low_block"]  # organised defence
rng = np.random.default_rng(0)

matches = load_matches()
events, phases = load_csvs(matches)
sheets = {m["id"]: load_match(m["id"]) for m in matches}
team_name = {t["id"]: t["short_name"] for m in matches for t in (m["home_team"], m["away_team"])}
opponent = {(m["id"], a["id"]): b["id"] for m in matches  # (match_id, team_id) -> id of the other team
            for a, b in [(m["home_team"], m["away_team"]), (m["away_team"], m["home_team"])]}
n_matches = pd.Series([team_name[t] for _, t in opponent]).value_counts()
print(len(matches), "matches |", len(events), "events |", len(phases), "phases")


def boot_ci(df, value, n=1000):
    """95% interval of the mean of `value`, resampling whole matches (rows of one match are not independent)."""
    g = df.groupby("match_id")[value].agg(["sum", "count"]).to_numpy()
    picks = rng.integers(0, len(g), (n, len(g)))
    return np.percentile(g[picks, 0].sum(1) / g[picks, 1].sum(1), [2.5, 97.5])


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)


# %% 1. The defensive line follows the ball (SkillCorner line height, one row per player possession)
c = events[(events.event_type == "player_possession") & events.team_out_of_possession_phase_type.isin(BLOCKS)]
c = c.dropna(subset=["x_start", "last_defensive_line_x_start", "last_defensive_line_height_start"]).copy()
c["defending_team"] = [team_name[opponent[k]] for k in zip(c.match_id, c.team_id)]
c["line_height"] = c.last_defensive_line_height_start  # last defensive line -> own goal (m)
# x points towards the defended goal: line height + line x = half pitch length (~52.5 m)
assert (c.line_height + c.last_defensive_line_x_start).between(50, 56).mean() > 0.95, "unexpected coordinate convention"
c["ball_dist"] = c.line_height + c.last_defensive_line_x_start - c.x_start  # ball -> defended goal (m)
c = c[c.ball_dist.between(0, 110)].copy()


def drop_rate(g):
    """Metres the line drops when the ball moves 10 m closer to goal (slope of a straight-line fit)."""
    return 10 * np.polyfit(g.ball_dist, g.line_height, 1)[0]


# Line height vs the league average for the same ball position (5 m bins); > 0 = higher line than others
c["line_vs_league"] = c.line_height - c.groupby(c.ball_dist // 5).line_height.transform("mean")
per_match = c.groupby(["defending_team", "match_id"]).line_vs_league.mean()  # each match weighs the same
table_c = pd.DataFrame({"line_vs_league_m": per_match.groupby(level=0).mean(),
                        "drop_per_10m": c.groupby("defending_team")[["ball_dist", "line_height"]].apply(drop_rate)})
print(f"League: the line drops {drop_rate(c):.1f} m per 10 m of ball progress "
      f"(teams: {table_c.drop_per_10m.min():.1f} to {table_c.drop_per_10m.max():.1f})")

bins = c.ball_dist // 10 * 10 + 5
curves = c.groupby(["defending_team", bins]).line_height.agg(["mean", "size"])
curves = curves[curves["size"] >= 20]["mean"].unstack(0)  # columns = teams; bins with < 20 possessions dropped
league = c.groupby(bins).line_height.mean()
fig, ax = plt.subplots(figsize=(8, 5))
for team in curves:
    ax.plot(curves.index, curves[team], color=GREY, lw=1)
ax.plot(league.index, league, color=BLUE, lw=2.5, marker="o", ms=5)
ax.annotate(f"A-League average: the line drops {drop_rate(c):.1f} m\nper 10 m of ball progress",
            (league.index[6], league.iloc[6]), xytext=(20, 25), textcoords="offset points", fontsize=9,
            color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.invert_xaxis()  # left = ball far from goal, right = ball close to goal
style(ax, "The defensive line follows the ball almost mechanically (grey: each team)",
      "Distance from the ball to the defended goal (m)", "Last defensive line (m from own goal)")
fig.tight_layout()
fig.savefig(FIG / "fig1_line_follows_ball.png", dpi=150)
plt.show()

# %% 2. Raw compactness misleads (SkillCorner phases of play)
P = "team_out_of_possession_"
a = phases[phases[P + "phase_type"].isin(BLOCKS)].dropna(
    subset=[P + "width_start", P + "length_start", P + "width_end", P + "length_end"]).copy()
a["block"] = a[P + "phase_type"]
a["defending_team"] = [team_name[opponent[k]] for k in zip(a.match_id, a.team_in_possession_id)]
a["area_start"] = a[P + "width_start"] * a[P + "length_start"]  # surface of the defending block (m2)
a["area_end"] = a[P + "width_end"] * a[P + "length_end"]
a["shot"] = a.team_possession_lead_to_shot.astype(float)  # the attack ends in a shot = defensive failure
# Quartiles of block surface WITHIN each block type (1 = 25 % most compact phases of that type, 4 = most spread)
for when in ["start", "end"]:
    a[f"q_{when}"] = a.groupby("block")[f"area_{when}"].transform(lambda x: pd.qcut(x, 4, labels=False)) + 1
quart = pd.DataFrame({w: a.groupby(f"q_{w}").shot.mean() * 100 for w in ["start", "end"]})
lo1, hi1 = boot_ci(a[a.q_end == 1], "shot") * 100
lo4, hi4 = boot_ci(a[a.q_end == 4], "shot") * 100
print(f"{len(a)} phases. Shot rate, most vs least compact at phase END: {quart.end[1]:.0f}% [{lo1:.0f}-{hi1:.0f}] "
      f"vs {quart.end[4]:.0f}% [{lo4:.0f}-{hi4:.0f}]; at phase START: {quart.start[1]:.0f}% vs {quart.start[4]:.0f}%")
# Team level, "actual - expected": expected = league shot rate for the same block type
a["shot_vs"] = a.shot - a.groupby("block").shot.transform("mean")
shots_vs = a.groupby("defending_team").shot_vs.mean() * 100

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for w, col, label in [("start", BLUE, "Block surface at the START of the phase"),
                      ("end", ORANGE, "Block surface at the END of the phase")]:
    ax.plot(quart.index, quart[w], color=col, lw=2, marker="o", ms=6)
    ax.annotate(f"{label}\n({quart[w].iloc[0]:.0f}% -> {quart[w].iloc[-1]:.0f}%)", (4, quart[w].iloc[-1]),
                xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_xticks([1, 2, 3, 4], ["1\nmost compact", "2", "3", "4\nmost spread"])
ax.set_xlim(0.8, 6.3)
ax.set_ylim(0, None)
style(ax, "Raw compactness: compact blocks seem to concede MORE",
      "Compactness quartile of the defending block (within its block type)", "% of phases ending in a shot")
fig.tight_layout()
fig.savefig(FIG / "fig2_raw_compactness.png", dpi=150)
plt.show()

# %% 3. Raw tracking: block shape frame by frame vs what the ball position predicts
shapes = pd.concat([team_shapes(m) for m in matches], ignore_index=True)  # 1st run streams ~1.8 GB of tracking
ph = phases[["match_id", "frame_start", "frame_end", "team_in_possession_id", P + "phase_type", P + "width_start"]]
s = pd.merge_asof(shapes.sort_values("frame"), ph.sort_values("frame_start"),
                  left_on="frame", right_on="frame_start", by="match_id")
s = s[s.frame <= s.frame_end]  # frame inside a phase of play
s = s[s.team_id == [opponent[k] for k in zip(s.match_id, s.team_in_possession_id)]].copy()  # defending team only
s["goal_x"] = [defended_goal_x(sheets[m], t, p) for m, t, p in zip(s.match_id, s.team_id, s.period)]
s["ball_dist"] = (s.ball_x - s.goal_x).abs()
s["line_height"] = np.where(s.goal_x < 0, s.min_x - s.goal_x, s.goal_x - s.max_x)  # deepest outfield player -> own goal
s["width"], s["length"] = s.max_y - s.min_y, s.max_x - s.min_x  # outfield players only (goalkeeper excluded)

# Check: our numbers rebuilt from raw tracking match SkillCorner's own metrics
first = s[s.frame == s.frame_start]
pp = events.loc[events.event_type == "player_possession", ["match_id", "frame_start", "team_id", "last_defensive_line_height_start"]]
pp = pp.assign(def_id=[opponent[k] for k in zip(pp.match_id, pp.team_id)]).drop(columns="team_id")
chk = pp.merge(s[["match_id", "frame", "team_id", "line_height"]],
               left_on=["match_id", "frame_start", "def_id"], right_on=["match_id", "frame", "team_id"])
print(f"Rebuilt from raw tracking vs SkillCorner: width r = {first.width.corr(first[P + 'width_start']):.3f}, "
      f"line height r = {chk.line_height.corr(chk.last_defensive_line_height_start):.3f}")

# Expected shape = average of all open-play frames with the ball in the same spot (5 m bands of distance
# to goal x central/half-space/wide lane) and the same block type. Residual = actual - expected.
s = s[s[P + "phase_type"] != "defending_set_play"].copy()
s["cell"] = ((s.ball_dist // 5).astype(int).astype(str)
             + pd.cut(s.ball_y.abs(), [-1, 9, 20, 99], labels=["c", "h", "w"]).astype(str) + s[P + "phase_type"])
for v in ["width", "length", "line_height"]:
    s[v + "_vs_exp"] = s[v] - s.groupby("cell")[v].transform("mean")
print(f"{len(s)} defending frames; average outfield block {s.width.mean():.0f} m wide x {s.length.mean():.0f} m long")

# Open-play shots; we follow the defending block over the 10 s before each one
ev = events[(events.event_type == "player_possession") & (events.end_type == "shot")
            & (events[P + "phase_type"] != "defending_set_play")]
shots = pd.DataFrame({"match_id": ev.match_id.values, "frame": ev.frame_end.values,
                      "team_id": [opponent[k] for k in zip(ev.match_id, ev.team_id)]})
T = np.arange(-10, 0.01, 0.5)
by_frame = s.drop_duplicates(["match_id", "frame", "team_id"]).set_index(["match_id", "frame", "team_id"])
traj = by_frame.reindex([(m, int(f + t * 10), d) for m, f, d in shots.itertuples(index=False) for t in T])
traj = traj.reset_index(drop=True).assign(t=np.tile(T, len(shots)), shot=np.repeat(np.arange(len(shots)), len(T)),
                                          match_id=np.repeat(shots.match_id.values, len(T)))
# keep shots that started against an organised block (first known frame of the 10 s window)
traj = traj[traj.groupby("shot")[P + "phase_type"].transform("first").isin(BLOCKS)]
window = traj[traj.t <= -1]  # the build-up, before the final collapse
head = {}
for v in ["length", "width", "line_height"]:
    lo, hi = boot_ci(window, v + "_vs_exp")
    head[v] = (window[v + "_vs_exp"].mean(), lo, hi)
    print(f"{v}: {head[v][0]:+.1f} m vs expected (95% CI {lo:+.1f} to {hi:+.1f}) over the 10 s before "
          f"{traj.shot.nunique()} shots against an organised block")

fig, ax = plt.subplots(figsize=(8, 5))
ax.axhline(0, color=MUTED, lw=1)
ax.text(-10, 0.15, "expected for this ball position and block type", fontsize=8, color=MUTED)
for v, col, name in [("length", BLUE, "Block LENGTH (depth)"), ("width", ORANGE, "Block WIDTH")]:
    mean = traj.groupby("t")[v + "_vs_exp"].mean()
    band = np.array([boot_ci(traj[traj.t == t], v + "_vs_exp", n=500) for t in T])
    ax.fill_between(T, band[:, 0], band[:, 1], color=col, alpha=0.15, lw=0)
    ax.plot(T, mean, color=col, lw=2)
    m, lo, hi = head[v]
    ax.text(-9.9, 3.5 if v == "length" else -1.9, f"{name}: {m:+.1f} m on average (95% CI {lo:+.1f} to {hi:+.1f})",
            fontsize=9, color=INK)
style(ax, f"Before a shot, the block is stretched in depth, not in width ({traj.shot.nunique()} shots)",
      "Seconds before the shot (shaded: 95% interval, matches resampled)", "Actual minus expected (m)")
fig.tight_layout()
fig.savefig(FIG / "fig3_stretched_before_shots.png", dpi=150)
plt.show()

# Team "stretch": how much longer than expected each team's organised block is, on average
org = s[s[P + "phase_type"].isin(BLOCKS)]
stretch = org.groupby(["team_id", "match_id"]).length_vs_exp.mean().groupby(level=0).mean()
stretch.index = stretch.index.map(team_name)

# %% 4. Pressing: which teams win the ball back?
# A pressing chain = successive engagements by one team on the ball carrier (pressing_chain_index, per match).
# Its outcome is written on every row of the chain: "regain", "disruption" or empty (the opponent keeps the ball).
e = events[(events.event_type == "on_ball_engagement") & (events.pressing_chain == True)]
chains = e.groupby(["match_id", "pressing_chain_index"]).agg(
    team_id=("team_id", "first"), end=("pressing_chain_end_type", "first"), third=("third_start", "first")).reset_index()
chains["team"] = chains.team_id.map(team_name)  # on_ball_engagement rows carry the pressing team
chains["regain"] = (chains.end == "regain").astype(float)
lo, hi = boot_ci(chains, "regain")
print(f"{len(chains)} pressing chains, {chains.regain.mean():.0%} end with a regain (95% CI {lo:.0%}-{hi:.0%})")
for third in ["attacking_third", "middle_third"]:
    sub = chains[chains.third == third]
    lo, hi = boot_ci(sub, "regain")
    print(f"  started in {third}: {sub.regain.mean():.0%} (95% CI {lo:.0%}-{hi:.0%}, n={len(sub)})")
table_b = chains.groupby("team").agg(pressing_regain_pct=("regain", "mean"), pressing_chains=("regain", "size"))
table_b["pressing_regain_pct"] *= 100

tb = table_b.sort_values("pressing_regain_pct")
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(tb.index, tb.pressing_regain_pct, color=BLUE, height=0.6)
ax.axvline(chains.regain.mean() * 100, color=MUTED, lw=1, ls="--")
ax.text(chains.regain.mean() * 100, len(tb) - 0.4, f" league {chains.regain.mean():.0%}", fontsize=8, color=MUTED)
for i, (team, row) in enumerate(tb.iterrows()):
    ax.text(row.pressing_regain_pct + 0.5, i, f"{row.pressing_regain_pct:.0f}%  (n={row.pressing_chains:.0f})",
            va="center", fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=0.5))
ax.set_xlim(0, 55)
style(ax, "Who wins the ball back when pressing? (n = pressing chains)", "% of pressing chains ending in a ball regain", "")
ax.grid(False)
fig.tight_layout()
fig.savefig(FIG / "fig4_pressing_regain.png", dpi=150)
plt.show()

# %% 5. Team defensive profiles
profile = pd.DataFrame({"line_vs_league_m": table_c.line_vs_league_m, "stretch_vs_expected_m": stretch,
                        "shots_vs_expected_per100": shots_vs, "pressing_regain_pct": table_b.pressing_regain_pct,
                        "matches": n_matches})
profile.index.name = "team"
profile = profile.sort_values("line_vs_league_m", ascending=False).round(1)
profile.to_csv(FIG / "team_profile.csv")
print(profile.to_string())
print("Correlations (13 teams, read with caution):\n" + profile.drop(columns="matches").corr().round(2).to_string())
for x, y in [("stretch_vs_expected_m", "shots_vs_expected_per100"), ("line_vs_league_m", "pressing_regain_pct")]:
    picks = rng.integers(0, len(profile), (1000, len(profile)))  # resample teams
    rs = [np.corrcoef(profile[x].to_numpy()[p], profile[y].to_numpy()[p])[0, 1] for p in picks]
    print(f"r({x}, {y}) = {profile[x].corr(profile[y]):.2f}, 95% CI {np.percentile(rs, 2.5):.2f} to {np.percentile(rs, 97.5):.2f}")

order = profile.index[::-1]  # highest line at the top
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axvline(0, color="#999999", lw=1)
for i, team in enumerate(order):
    ax.scatter(per_match[team], [i] * len(per_match[team]), color=GREY, s=25, zorder=2)
    ax.scatter(profile.loc[team, "line_vs_league_m"], i, color=BLUE, s=70, zorder=3)
    ax.text(3.3, i, f"{profile.loc[team, 'line_vs_league_m']:+.1f} m", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(order)), [f"{t} ({profile.loc[t, 'matches']})" for t in order], fontsize=9)
ax.set_xlim(-3.5, 3.9)
style(ax, "Who defends higher? Blue: team average. Grey: each match. (n matches)",
      "Line height vs league average at the same ball position (m)", "")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIG / "fig5_line_height_by_team.png", dpi=150)
plt.show()
