# The Daughter effect: How personal life events influence professional performance

STAT 5200 final project. Among fathers playing in the Big-5 European men's
leagues, do players whose first child is a daughter change their behaviour on
the pitch differently from players whose first child is a son? Within a
family, the sex of the first child is close to random, which identifies the
effect.

Outcomes, per player and season:

- **Cooperation index (H1):** chances created for teammates through the
  player's own passes, rather than through his own shots.
- **Physical index (H2):** fouls, yellow cards, and fouls relative to all his
  defensive actions.
- **Captaincy (H3):** share of starts as captain.

## Repository layout

```
code/
  data_processing/process_data.py   raw files -> analysis dataset, sample funnel
  data_analysis/analysis.py         tables, figure and LaTeX tables
data/
  raw/          input files (local only, not in the repository)
  processed/    intermediate and analysis datasets (local only)
result/
  tables/       Markdown tables
  figures/      event-study figure
  latex/        the same tables as LaTeX floats (need \usepackage{booktabs})
```

| Result | Table | LaTeX label |
|---|---|---|
| Sample funnel | `sample_funnel` | `tab:sample_funnel` |
| Balance: fathers of a daughter vs. a son | `balance` | `tab:balance` |
| Main results (H1–H3) | `main_results` | `tab:main_results` |
| Heterogeneity by position and age at birth | `heterogeneity` | `tab:heterogeneity` |
| Cronbach's alpha of the indices | `index_validation` | `tab:index_validation` |
| Event study | `figures/event_study.png` | |

## Data

The data are not shared, because the children's information concerns private
individuals. To reproduce the results, place these files in `data/raw/`:

| File | Content |
|---|---|
| `fbref_matchlog_summary.csv` and `fbref_matchlog_{miscellaneous,passing,goal_shot_creation,defensive_actions,possession,pass_types}.csv` | FBref player match logs |
| `mc_players_kids.xlsx` | children coded by research assistants |
| `forum_all_matched.csv` | children from fan forums, matched to FBref players |
| `players_kids_long.csv` | children from web searches, one row per child |
| `kids_manual_review_confirmed.csv` | first children checked by hand |

## How to run

Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python code/data_processing/process_data.py
python code/data_analysis/analysis.py
```

The processing step reads about 5 GB of match logs and takes a few minutes.

## Method in brief

- **Sample:** fathers whose first child's sex is known and whose first birth
  is dated to the month or day.
- **Seasons:** seasons from 2017-18 with at least 450 minutes for the indices;
  at least 5 starts with captaincy recorded for captaincy.
- **Indices:** components are z-scored within position group × league ×
  season, averaged, and scaled to the standard deviation among fathers of a
  son before the birth.
- **Model:** player and club × season fixed effects and a cubic in age.
  Captaincy also has a position-group fixed effect.
- **Estimation:** the indices are weighted by minutes; captaincy is
  unweighted. Standard errors are clustered by player. The two primary tests
  are Holm-adjusted.
