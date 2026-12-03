# Danish Parliament Mavericks (02807 Computational Tools for Data Science)

**Which MPs vote more like another party than their own?**

Course project for DTU 02807 *Computational Tools for Data Science*. We use roll-call votes
from the Danish Parliament (Folketinget) in the 2022–25 legislature to group MPs by how they actually
vote, and to find "mavericks": MPs whose votes put them closer to another party than to their own.

## Approach

1. **Data**: every vote and each MP's ballot from the [Folketinget Open Data API](https://oda.ft.dk/api/),
   with the party each MP belonged to on the day of each vote.
2. **Baseline**: pairwise agreement between MPs, leave-one-out party majorities, a Maverick Score and
   within-party dissent.
3. **Louvain** (course, week 7): communities in the MP–MP agreement graph, implemented from scratch.
4. **DBSCAN** (course, week 6): density clusters on the distance 1 − agreement, implemented from scratch.
5. **Logistic IRT** (outside the course): a 2-dimensional ideal-point model fitted by MAP, then k-means
   on the MPs' positions.
6. **Evaluation**: ARI and NMI (from scratch) against real parties and blocs, permutation tests,
   stability checks, and a comparison of the flagged mavericks with the MPs who actually switched party.

## Data

Period: 1 November 2022 (election day) to 30 September 2025, i.e. three complete parliamentary years.
After removing MPs present in fewer than 100 sessions and unanimous sessions, `data/votes.csv`
has **179,225 rows: 197 MPs × 1,063 sessions**.

| Column | Description |
|---|---|
| `session` | Voting session id |
| `actor` | MP id |
| `vote` | 1 = For, 2 = Against, 3 = Absent, 4 = Abstain |
| `conclusion` | Official outcome text of the session |
| `passed` | Whether the proposal was adopted |
| `date` | Date of the meeting the session belongs to |
| `party` | The MP's party **on the date of the vote**, so party switches are preserved |

## Repository structure

```
run_all.ipynb               runs every step below in order
requirements.txt            Python packages
data/
  retrieve.ipynb            download + clean the votes        -> votes.csv
  similarity_matrix.ipynb   MP x MP agreement matrix          -> similarity.npz
  raw/                      cached API responses (no need to download again)
clustering/
  louvain.ipynb             Louvain communities               -> labels/louvain_labels.csv
  dbscan.ipynb              DBSCAN clusters                   -> labels/dbscan_labels.csv
  irt.ipynb                 logistic IRT + k-means            -> labels/irt_labels.csv
exploratory/
  maverick_detection.ipynb  baseline: Maverick Score and party dissent
evaluation/
  build_labels.py           one ground-truth party label per MP -> ground-truth/*.csv
  evaluation.ipynb          ARI / NMI, tests, stability, maverick check
```

All outputs are already in the repository, so every notebook can be opened and read without running
anything.

## How to run

**Requirements:** Python 3 and Jupyter:

```
pip install -r requirements.txt
```

**Run everything:** open `run_all.ipynb` and run all cells. It runs the steps below in order, each from its
own folder, and shows their outputs.

**Order** (each notebook reads the files written by the previous steps; run each one from its own folder,
which Jupyter and VS Code do by default):

1. `data/retrieve.ipynb` (uses the cached files in `data/raw/`; only calls the API if they are missing).
   It ends by running `data/similarity_matrix.ipynb`.
2. `clustering/louvain.ipynb`, `clustering/dbscan.ipynb`, `clustering/irt.ipynb` (any order)
3. `exploratory/maverick_detection.ipynb`
4. `python evaluation/build_labels.py` (from the repository root)
5. `evaluation/evaluation.ipynb`

A few cells fetch MP names from the API for nicer tables, so an internet connection is useful but not
needed for the results themselves.

## Main results

- All three methods recover the real political structure (ARI against parties 0.41–0.52, all
  p ≤ 0.001). Louvain and IRT find the three blocs of the chamber (government, left and right
  opposition; ARI 0.94); DBSCAN also separates the individual opposition parties.
- No method separates the three government parties (S, V, M), which vote as one bloc.
- Among the MPs labelled by all three methods, every MP flagged as a maverick had actually changed
  party, but most party switchers keep voting with their former bloc.

See the report for details.
