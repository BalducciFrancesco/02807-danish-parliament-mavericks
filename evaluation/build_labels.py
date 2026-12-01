"""Build one ground-truth party label per MP for Task 5.

Run from the repo root:  python evaluation/build_labels.py

No filtering happens here. Every filter (>= 100 seated sessions, unanimous
sessions removed) is applied once, in data/retrieve.ipynb, so all methods and
the evaluation use exactly the same votes.csv. This script only turns the
time-varying `party` column into one label per MP.

Rules
-----
* Rows with a missing party (NaN: no membership covers that date) are ignored
  when choosing the label; they are not dropped from votes.csv.
* modal    : the party the MP held for the most votes (main ground truth).
* first    : the party at the MP's first vote (sensitivity check).
* noswitch : modal, restricted to MPs who never changed party (sensitivity check).
* gov_bloc : modal label with Socialdemokratiet, Venstre and Moderaterne merged
             into one "S+V+M" label (the SVM government sat for the whole period).
* bloc3    : Government (S, V, M) / Left opposition (SF, EL, ALT, RV) /
             Right opposition (DD, DF, KF, LA); other labels unchanged.
* ufg_flag : 1 for "Uden for folketingsgrupperne" (independents). Each
             independent keeps their own label, i.e. is a singleton class.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evaluation" / "ground-truth"
OUT.mkdir(parents=True, exist_ok=True)

GOV = {"Socialdemokratiet", "Venstre, Danmarks Liberale Parti", "Moderaterne"}
UFG = "Uden for folketingsgrupperne"
# Three blocs of the 2022-25 Folketing: the SVM government, the left/centre-left
# opposition and the right opposition. Parties not listed (independents, North
# Atlantic seats) keep their own label.
BLOC3 = {
    "Socialdemokratiet": "Government", "Venstre, Danmarks Liberale Parti": "Government",
    "Moderaterne": "Government",
    "Socialistisk Folkeparti": "Left opposition", "Enhedslisten": "Left opposition",
    "Alternativet": "Left opposition", "Radikale Venstre": "Left opposition",
    "Danmarksdemokraterne – Inger Støjberg": "Right opposition", "Dansk Folkeparti": "Right opposition",
    "Det Konservative Folkeparti": "Right opposition", "Liberal Alliance": "Right opposition",
}

df = pd.read_csv(ROOT / "data" / "votes.csv", parse_dates=["date"])
lab = df.dropna(subset=["party"]).sort_values(["date", "session"])

modal = lab.groupby("actor")["party"].agg(lambda s: s.value_counts().index[0])
first = lab.groupby("actor")["party"].first()
n_parties = lab.groupby("actor")["party"].nunique()
noswitch = modal[n_parties[n_parties == 1].index]

missing = set(df["actor"]) - set(modal.index)
if missing:
    raise ValueError(f"MPs with no party on any vote: {sorted(missing)}")


def save(series, name):
    out = pd.DataFrame({"actor": series.index, "party_label": series.values}).sort_values("actor")
    out["ufg_flag"] = out["party_label"].str.startswith(UFG).astype(int)
    out["gov_bloc"] = out["party_label"].where(~out["party_label"].isin(GOV), "S+V+M")
    out["bloc3"] = out["party_label"].map(BLOC3).fillna(out["party_label"])
    out.to_csv(OUT / f"ground_truth_{name}.csv", index=False)
    print(f"{name:9s}: {len(out)} MPs, {out['party_label'].nunique()} classes, "
          f"{(out['party_label'].value_counts() == 1).sum()} singletons")


print(f"votes.csv: {df['actor'].nunique()} MPs, {df['session'].nunique()} sessions, "
      f"{df['party'].isna().sum()} rows without party (ignored for labels)")
save(modal, "modal")
save(first, "first")
save(noswitch, "noswitch")
print(f"MPs who changed party: {(n_parties > 1).sum()}; "
      f"first != modal for {(first != modal).sum()} MPs")
