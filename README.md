# Danish Parliament Mavericks (02807 Computational Tools for Data Science)

**Which MPs vote more like another party than their own?**

We cluster the MPs of the Danish Parliament (1 Nov 2022 to 30 Sep 2025) by their votes, with **Louvain**, **DBSCAN** and **logistic IRT**. Then, we compare the clusters with the real parties and with the MPs who later switched party. 

Data obtained: [Folketinget Open Data API](https://oda.ft.dk/api/), 197 MPs × 1,063 sessions.

## How to run
1. Install the requirements via `pip install -r requirements.txt`
2. Open [run_all.ipynb](./run_all.ipynb) and run all its cells: it runs every notebook below and shows their outputs. 

For ideal visualization, though, we recommend running the individual notebooks by hand. All outputs and cached API responses are already in the repository.

1. `data/retrieve.ipynb`: data collection, preprocessing, similarity matrix (used by Louvain)
2. `clustering/louvain.ipynb`: Louvain clustering
3. `clustering/dbscan.ipynb`: DBSCAN clustering
4. `clustering/irt.ipynb`: logistic IRT clustering
5. `evaluation/build_labels.py`: ground-truth party of each MP (run from the repo root)
6. `evaluation/evaluation.ipynb`: ARI / NMI of each clustering against the parties, check against the MPs who switched party
7. `exploratory/maverick_detection.ipynb`: independent baseline (maverick score and within-party dissent)