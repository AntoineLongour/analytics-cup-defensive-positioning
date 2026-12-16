# %% Étape 0 — schéma des données (1 match, sans tout télécharger)
import json, requests, pandas as pd
RAW = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/"
MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/"  # tracking stocké en Git LFS
matches = requests.get(RAW + "matches.json").json(); mid = matches[0]["id"]; p = f"matches/{mid}/{mid}_"
print("Nb matchs :", len(matches), "| match testé :", mid)
for f, cols in [("dynamic_events", ["event_type", "event_subtype"]), ("phases_of_play", ["team_in_possession_phase_type", "team_out_of_possession_phase_type"])]:
    df = pd.read_csv(RAW + p + f + ".csv", low_memory=False); print(f"\n=== {f} {df.shape}\n" + df.apply(lambda c: c.dropna().iloc[0] if c.notna().any() else None).to_string())
    for c in cols: print(c, "→", list(df[c].dropna().unique()))
with requests.get(MEDIA + p + "tracking_extrapolated.jsonl", stream=True) as r:  # lit ligne à ligne, s'arrête à la 1re image avec joueurs
    row = next(d for d in (json.loads(l) for l in r.iter_lines() if l) if d["player_data"])
print("\n=== tracking, clés :", list(row), "\nball_data :", row["ball_data"], "\nplayer_data[0] :", row["player_data"][0], "| nb joueurs :", len(row["player_data"]))
for a in requests.get("https://api.github.com/repos/SkillCorner/opendata/contents/data/aggregates").json():  # erreur "string indices" = quota API GitHub, réessaie dans 1 h
    print("\n=== aggregates/" + a["name"], "→", list(pd.read_csv(a["download_url"], nrows=1).columns) if a["name"].endswith(".csv") else "(pas un CSV)")
