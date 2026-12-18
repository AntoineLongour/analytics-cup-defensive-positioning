"""Reusable helpers to study defensive shape with SkillCorner open data (A-League 2024/25).

Everything is computed from the public files of https://github.com/SkillCorner/opendata,
downloaded on first use into data/ and never committed.

    from defending import load_matches, load_csvs, team_shapes
    matches = load_matches()
    events, phases = load_csvs(matches)
    shapes = team_shapes(matches[0])   # one row per frame and team, from raw tracking
"""
import json
import pathlib

import pandas as pd
import requests

RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/"
MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/"  # tracking is stored with Git LFS
DATA = pathlib.Path("data")


def get(rel):
    """Local path of a (non-LFS) file of the SkillCorner repo; downloads it once."""
    fp = DATA / rel
    if not fp.exists():
        r = requests.get(RAW + rel, timeout=60)
        r.raise_for_status()
        if r.content.startswith(b"version https://git-lfs"):  # raw only serves a pointer for LFS files
            raise ValueError(f"{rel} is stored with Git LFS: use the MEDIA url")
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(r.content)
    return fp


def load_matches():
    """List of the matches in the open dataset (dicts from matches.json)."""
    return json.loads(get("matches.json").read_bytes())


def load_match(match_id):
    """Match sheet: teams, players (team_id, role), pitch size, side of the home team per period."""
    return json.loads(get(f"matches/{match_id}/{match_id}_match.json").read_bytes())


def load_csvs(matches):
    """Dynamic events and phases of play of the given matches, as two DataFrames."""
    def read(kind):
        return pd.concat([pd.read_csv(get(f"matches/{m['id']}/{m['id']}_{kind}.csv"), low_memory=False)
                          for m in matches], ignore_index=True)
    return read("dynamic_events"), read("phases_of_play")


def shape_of(points):
    """Bounding box of a list of (x, y): (min_x, max_x, min_y, max_y)."""
    xs, ys = zip(*points)
    return min(xs), max(xs), min(ys), max(ys)


def team_shapes(match):
    """Shape of both teams' outfield players (goalkeepers excluded), frame by frame, from raw tracking.

    Returns one row per (frame, team_id) with the bounding box of the outfield players
    (min_x, max_x, min_y, max_y, in metres, origin at the centre spot) and the ball position.
    The raw file (~90 MB) is streamed once; only this small summary is cached in data/.
    """
    mid = match["id"]
    cache = DATA / "shapes" / f"{mid}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    sheet = load_match(mid)
    team = {p["id"]: p["team_id"] for p in sheet["players"]}
    keepers = {p["id"] for p in sheet["players"] if p["player_role"]["acronym"] == "GK"}
    rows = []
    with requests.get(f"{MEDIA}matches/{mid}/{mid}_tracking_extrapolated.jsonl", stream=True, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            f = json.loads(line)  # fails loudly if the download is not JSON (e.g. an LFS pointer)
            if not f["player_data"] or f["ball_data"]["x"] is None:
                continue
            for tid in (sheet["home_team"]["id"], sheet["away_team"]["id"]):
                pts = [(p["x"], p["y"]) for p in f["player_data"]
                       if team.get(p["player_id"]) == tid and p["player_id"] not in keepers]
                if len(pts) >= 8:  # skip frames with players missing (red cards keep >= 8)
                    rows.append((f["frame"], f["period"], tid, *shape_of(pts), f["ball_data"]["x"], f["ball_data"]["y"]))
    out = pd.DataFrame(rows, columns=["frame", "period", "team_id", "min_x", "max_x", "min_y", "max_y", "ball_x", "ball_y"])
    out.insert(0, "match_id", mid)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def defended_goal_x(sheet, team_id, period):
    """x of the goal a team defends in a period (pitch centred on 0)."""
    home_attacks_right = sheet["home_team_side"][period - 1] == "left_to_right"
    is_home = team_id == sheet["home_team"]["id"]
    half = sheet["pitch_length"] / 2
    return -half if is_home == home_attacks_right else half


if __name__ == "__main__":  # tiny self-check, no download needed
    assert shape_of([(0, 0), (10, -5), (4, 20)]) == (0, 10, -5, 20)
    sheet = {"home_team": {"id": 1}, "home_team_side": ["left_to_right", "right_to_left"], "pitch_length": 105}
    assert defended_goal_x(sheet, 1, 1) == -52.5 and defended_goal_x(sheet, 2, 1) == 52.5
    assert defended_goal_x(sheet, 1, 2) == 52.5
    print("defending.py self-check OK")
