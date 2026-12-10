"""Data analysis: first daughter vs. first son, among fathers.

    python code/data_analysis/analysis.py

Inputs (made by code/data_processing/process_data.py):
    data/processed/analysis_dataset.csv   fathers x season
    data/processed/player_season.parquet  all players x season (index checks)

Outputs (result/):
    tables/balance.md          latex/balance.tex          fathers of a daughter vs. a son
    tables/main_results.md     latex/main_results.tex     H1-H3
    tables/heterogeneity.md    latex/heterogeneity.tex    by position and age at birth
    tables/index_validation.md latex/index_validation.tex Cronbach's alpha of the indices
    figures/event_study.png                               effects by season from the birth

Model, unit = player x season:
    y = b1 Daughter x Post + b0 Daughter x BirthSeason + g1 Post + g0 BirthSeason
        + cubic in age + player FE + club x season FE [+ position group FE]
Post = seasons after the season of the first birth. The two indices are weighted
by minutes; captaincy is unweighted. Standard errors are clustered by player.
"""
from collections import namedtuple
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

warnings.filterwarnings("ignore", message="Dropped .* singleton")

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "processed" / "analysis_dataset.csv"
SEASONS = REPO / "data" / "processed" / "player_season.parquet"
TABLES = REPO / "result" / "tables"
FIGURES = REPO / "result" / "figures"
LATEX = REPO / "result" / "latex"

INDEX_START = 2017       # first season (start year) with all index components
MIN_MINUTES = 450        # season needs >= 5 full matches
EVENT_WINDOW = (-5, 8)   # event-study end points pool all seasons beyond them
BLUE, INK, INK2 = "#257de0", "#191919", "#666666"

# ---------------------------------------------------------------- outcomes
# Index components. kind: "rate" = per 90 minutes; "share" = a / (a + b [+ c]).
# min_den: smallest denominator used for a share.
Comp = namedtuple("Comp", "name label kind parts min_den")

# Cooperation uses only the player's own passes, so it does not depend on a
# teammate shooting or scoring. Physical measures fouling, also relative to the
# amount of defending the player does.
INDICES = {
    "coop_index": ("Cooperation index", [
        Comp("xa_share", "Pass share of expected chances: xA / (xA + npxG)", "share",
             ("xa", "npxg"), 1.0),
        Comp("xa", "Expected assists (xA) / 90", "rate", ("xa",), None),
        Comp("ppa", "Passes into penalty area / 90", "rate", ("passes_pen_area",), None),
    ]),
    "phys_index": ("Physical index", [
        Comp("fouls", "Fouls / 90", "rate", ("fouls_committed",), None),
        Comp("yellows", "Yellow cards / 90", "rate", ("yellow_cards",), None),
        Comp("foul_ratio", "Foul ratio: fouls / (fouls + tackles + interceptions)",
             "share", ("fouls_committed", "tackles", "interceptions"), 20),
    ]),
}

Out = namedtuple("Out", "col label kind exp_col exp_min weighted")
PRIMARY = [Out("coop_index", "Cooperation index", "index", "minutes", MIN_MINUTES, True),
           Out("phys_index", "Physical index", "index", "minutes", MIN_MINUTES, True)]
CAPTAIN = Out("captain_share", "Captain (share of starts)", "single",
              "captain_obs_starts", 5, False)
RHS = "daughter_post + daughter_birthseason + post + birth_season_flag"
AGE = "age_c + age_c2 + age_c3"
# Indices are standardized within position group, so only captaincy needs a
# position fixed effect.
FE = {"index": "player_id + club_season", "single": "player_id + club_season + pos_fe"}


def k_name(t):
    return f"k{'m' if t < 0 else 'p'}{abs(t)}"


# ---------------------------------------------------------------- data
def component_value(s, c):
    """Season value of one component from per-90 rates and their minutes."""
    tot = {p: s[f"{p}_p90"] * s[f"{p}_minutes"] / 90 for p in c.parts}
    mins = s[f"{c.parts[0]}_minutes"]
    if c.kind == "rate":
        return sum(tot.values()) / mins * 90
    if c.kind == "share":
        num = tot[c.parts[0]]
        den = num + sum(tot[p] for p in c.parts[1:])
        return (num / den).where(den >= c.min_den)
    raise ValueError(c.kind)


def z_scores(s, comps):
    """Components z-scored within position group x league x season.

    Seasons from INDEX_START with >= MIN_MINUTES only; a missing position gives
    a missing z-score.
    """
    elig = (s["season"] >= INDEX_START) & (s["minutes"] >= MIN_MINUTES)
    grp = s["pos_group"] + "|" + s["comp"] + "|" + s["season"].astype(str)
    z = {}
    for c in comps:
        v = component_value(s, c).where(elig)
        z[c.name] = (v - v.groupby(grp).transform("median")) / v.groupby(grp).transform("std")
    return pd.DataFrame(z)


def add_indices(s):
    """Index = mean of the component z-scores (at least half present), rescaled
    so that 1 = 1 SD among fathers of a son before the birth (main sample)."""
    ref = (s["main_sample"] == 1) & (s["daughter"] == 0) & (s["event_time"] < 0)
    new = {}
    for idx, (_, comps) in INDICES.items():
        z = z_scores(s, comps)
        v = z.mean(axis=1).where(z.notna().sum(axis=1) >= len(comps) / 2)
        r = v[ref].dropna()
        new[idx] = (v - r.mean()) / r.std()
    return pd.concat([s, pd.DataFrame(new)], axis=1)


def load(path):
    s = pd.read_csv(path, dtype={"player_id": str, "squad": str}).copy()  # one block
    s = s.assign(
        daughter=s["daughter"].astype(float), post=s["post"].astype(float),
        birth_season_flag=s["birth_season_flag"].astype(float),
        club_season=s["squad"] + "_" + s["season"].astype(str),
        pos_fe=s["pos_group"].fillna("unknown"),
    )
    s = s.assign(daughter_post=s["daughter"] * s["post"],
                 daughter_birthseason=s["daughter"] * s["birth_season_flag"])
    k = s["event_time"].clip(*EVENT_WINDOW)
    dummies = {}
    for t in range(EVENT_WINDOW[0], EVENT_WINDOW[1] + 1):
        if t != -1:  # reference: the season before the birth
            dummies[k_name(t)] = (k == t).astype(float)
            dummies[f"d_{k_name(t)}"] = dummies[k_name(t)] * s["daughter"]
    return add_indices(pd.concat([s, pd.DataFrame(dummies)], axis=1)).copy()


def pre_post_players(d):
    """Players with seasons both before and after the birth."""
    both = d.groupby("player_id")["event_time"].agg(lambda e: (e < 0).any() & (e > 0).any())
    return both[both].index


def fit(d, o, rhs=RHS):
    d = d[d[o.col].notna() & np.isfinite(d[o.col]) & (d[o.exp_col] >= o.exp_min)]
    c = (d["age"] - d["age"].mean()).fillna(0)  # missing age: player FE only
    d = d.assign(age_c=c, age_c2=c ** 2, age_c3=c ** 3)
    f = pf.feols(f"{o.col} ~ {rhs} + {AGE} | {FE[o.kind]}", data=d,
                 weights="minutes" if o.weighted else None, vcov={"CRV1": "player_id"})
    return f, f._data  # estimation sample: singleton fixed-effect cells dropped


# ---------------------------------------------------------------- helpers
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def tex_num(x, dec=3):
    """Number for LaTeX: true minus sign; thousands separator only for integers."""
    return (f"{x:,.0f}" if dec == 0 else f"{x:.{dec}f}").replace("-", "$-$")


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def write_md(tab, name, title, note):
    (TABLES / f"{name}.md").write_text(
        f"## {title}\n\n{tab.to_markdown(disable_numparse=True)}\n\n*{note}*\n",
        encoding="utf-8")


def table_float(name, caption, colspec, header, body, notes):
    tex = rf"""% Generated by code/data_analysis/analysis.py. Needs \usepackage{{booktabs}}.
\begin{{table}}[htbp]
\centering
\small
\caption{{{caption}}}
\label{{tab:{name}}}
\begin{{tabular}}{{{colspec}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}

\vspace{{4pt}}
\begin{{minipage}}{{0.95\linewidth}}
\footnotesize
\textit{{Notes:}} {notes}
\end{{minipage}}
\end{{table}}
"""
    (LATEX / f"{name}.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------- balance
def balance(d):
    pl = d.groupby("player_id").first()
    pre = d[d["event_time"] < 0]

    def wmean(col, wcol):
        x = pre[pre[col].notna() & (pre[wcol] > 0)]
        return x.groupby("player_id").apply(
            lambda g: np.average(g[col], weights=g[wcol]), include_groups=False)

    pos = pl["pos_group_career"]
    spec = [  # (block, label, values, decimals)
        ("Family", "Age at first birth (years)", pl["age_at_first_birth"], 1),
        ("Family", "Number of children", pl["n_children"], 2),
        ("Position (career mode)", "Forward", (pos == "FW").astype(float), 3),
        ("Position (career mode)", "Midfielder", (pos == "MF").astype(float), 3),
        ("Position (career mode)", "Defender", (pos == "DF").astype(float), 3),
        ("Position (career mode)", "Goalkeeper", (pos == "GK").astype(float), 3),
        ("Data quality", "Birth date known to the day",
         (pl["birth_date_precision"] == "day").astype(float), 3),
        ("Data quality", "Child data confidence medium or high",
         pl["child_confidence"].isin(["medium", "high"]).astype(float), 3),
        ("Before the birth", "Minutes per season", pre.groupby("player_id")["minutes"].mean(), 0),
        ("Before the birth", "Cooperation index", wmean("coop_index", "minutes"), 3),
        ("Before the birth", "Physical index", wmean("phys_index", "minutes"), 3),
        ("Before the birth", "Captain share of starts",
         wmean("captain_share", "captain_obs_starts"), 3),
        ("Before the birth", "Assists per 90", wmean("assists_p90", "assists_minutes"), 3),
        ("Before the birth", "Yellow cards per 90",
         wmean("yellow_cards_p90", "yellow_cards_minutes"), 3),
    ]
    girl = pl["daughter"] == 1
    res = []
    for block, label, x, dec in spec:
        a, b = x[girl].dropna(), x[~girl].dropna()
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        res.append((block, label, a.mean(), b.mean(), p, dec))

    tab = pd.DataFrame(
        [[lab, f"{ma:.{dec}f}", f"{mb:.{dec}f}", f"{ma - mb:.{dec}f}", f"{p:.3f}"]
         for _, lab, ma, mb, p, dec in res],
        columns=["", "First daughter", "First son", "Difference", "p-value"]).set_index("")
    tab.loc["Fathers"] = [f"{girl.sum():,}", f"{(~girl).sum():,}", "", ""]
    write_md(tab, "balance", "Fathers of a first daughter and of a first son",
             "Player-level means, main sample. Before-the-birth rows average the seasons "
             "before the season of the first birth (weighted by minutes; captain share by "
             "starts with captaincy recorded). p-value from a Welch t-test.")

    lines, cur = [], None
    for block, lab, ma, mb, p, dec in res:
        if block != cur:
            if cur is not None:
                lines.append(r"\addlinespace")
            lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{block}}}}} \\")
            cur = block
        lines.append(rf"\quad {lab} & {tex_num(ma, dec)} & {tex_num(mb, dec)} & "
                     rf"{tex_num(ma - mb, dec)} & {p:.3f} \\")
    lines += [r"\midrule", rf"Fathers & {girl.sum():,} & {(~girl).sum():,} & & \\"]
    table_float(
        "balance", "Fathers of a first daughter and of a first son", "lcccc",
        " & First & First & & \\\\\n & daughter & son & Difference & $p$-value \\\\",
        "\n".join(lines),
        "Player-level means in the main sample (fathers whose first child's sex and "
        "birth month are known). Rows under ``Before the birth'' average the seasons "
        "before the season of the first birth, weighted by minutes (captain share: by "
        "starts with captaincy recorded). They are missing for players with no such "
        "season, so they cover fewer fathers. $p$-values from a two-sample $t$-test "
        "with unequal variances.")


# ---------------------------------------------------------------- main results
def main_results(d):
    outs = PRIMARY + [CAPTAIN]
    fits = [fit(d, o) for o in outs]
    p_holm = holm(np.array([f.pvalue()["daughter_post"] for f, _ in fits[:2]]))
    coefs = [("Daughter x Post", "daughter_post"),
             ("Daughter x Birth season", "daughter_birthseason"), ("Post", "post")]

    def base_mean(o, dd):
        b = dd[(dd["daughter"] == 0) & (dd["event_time"] < 0)]
        return np.average(b[o.col], weights=b["minutes"] if o.weighted else None)

    stats_rows = [
        ("Holm-adjusted p, Daughter x Post", [f"{x:.3f}" for x in p_holm] + ["--"]),
        ("Mean, sons' fathers before birth", [base_mean(o, dd) for o, (_, dd) in zip(outs, fits)]),
        ("Observations (player-seasons)", [f"{f._N:,}" for f, _ in fits]),
        ("Players", [f"{dd['player_id'].nunique():,}" for _, dd in fits]),
        ("Players seen before and after birth", [f"{len(pre_post_players(dd)):,}" for _, dd in fits]),
        ("Player FE", ["Yes"] * 3), ("Club x season FE", ["Yes"] * 3),
        ("Position group FE", ["No", "No", "Yes"]),
        ("Weighted by minutes", ["Yes" if o.weighted else "No" for o in outs]),
    ]

    md = {}
    for lab, v in coefs:
        md[lab] = [f"{f.coef()[v]:.3f}{stars(f.pvalue()[v])}" for f, _ in fits]
        md[f"{lab} se"] = [f"({f.se()[v]:.3f})" for f, _ in fits]
    for lab, vals in stats_rows:
        md[lab] = [f"{x:.3f}" if isinstance(x, float) else x for x in vals]
    tab = pd.DataFrame(md, index=["Cooperation index (H1)", "Physical index (H2)",
                                  "Captaincy share (H3)"]).T
    tab.index = ["" if i.endswith(" se") else i for i in tab.index]
    write_md(tab, "main_results", "Effect of a first daughter, relative to a first son",
             "Main sample, Big-5 league fathers. Cubic in age. Indices: seasons from "
             f"{INDEX_START}-{(INDEX_START + 1) % 100:02d} with >= {MIN_MINUTES} minutes, in "
             "SD of sons' fathers before the birth. Captaincy: >= 5 starts with captaincy "
             "recorded. Holm adjustment over (1) and (2). SEs clustered by player. "
             "* p<0.1, ** p<0.05, *** p<0.01.")

    lines = []
    for lab, v in coefs:
        b = [f"{tex_num(f.coef()[v])}{stars(f.pvalue()[v])}" for f, _ in fits]
        se = [f"({f.se()[v]:.3f})" for f, _ in fits]
        lines += [f"{lab.replace(' x ', r' $\times$ ')} & {' & '.join(b)} \\\\",
                  f" & {' & '.join(se)} \\\\"]
    lines.append(r"\midrule")
    for i, (lab, vals) in enumerate(stats_rows):
        if i == 5:
            lines.append(r"\midrule")
        lab = lab.replace(" x ", r" $\times$ ").replace("Holm-adjusted p", "Holm-adjusted $p$")
        vals = [tex_num(x) if isinstance(x, float) else x for x in vals]
        lines.append(f"{lab} & {' & '.join(vals)} \\\\")
    table_float(
        "main_results", "Effect of a first daughter, relative to a first son", "lccc",
        " & (1) & (2) & (3) \\\\\n & Cooperation & Physical & Captaincy \\\\\n"
        " & index (H1) & index (H2) & share (H3) \\\\",
        "\n".join(lines),
        "Player-season panel of Big-5 league fathers whose first child's sex and birth "
        "month are known. Post = seasons after the season of the first birth; Birth "
        "season = the season of the birth. All columns control for a cubic in age. The "
        "indices are weighted by minutes played; captaincy is unweighted. Indices are in "
        "standard deviations of sons' fathers before the birth, from "
        f"{INDEX_START}--{(INDEX_START + 1) % 100:02d}, seasons with at least {MIN_MINUTES} "
        "minutes. Captaincy: share of starts as captain, seasons with at least 5 starts in "
        "club-seasons where captaincy is recorded. The Holm adjustment covers the two "
        "primary tests (1) and (2). Standard errors clustered by player in parentheses. "
        "* $p<0.1$, ** $p<0.05$, *** $p<0.01$.")


# ---------------------------------------------------------------- heterogeneity
def equality_p(est):
    """p-value that subgroup coefficients are equal. Subgroups hold different
    players and SEs are clustered by player, so the estimates are independent:
    sum((b - b_pooled)^2 / se^2) ~ chi2(G - 1)."""
    b = np.array([e[0] for e in est])
    w = 1 / np.array([e[1] for e in est]) ** 2
    pooled = (w * b).sum() / w.sum()
    return stats.chi2.sf((w * (b - pooled) ** 2).sum(), len(b) - 1)


def heterogeneity(d):
    med = d.groupby("player_id")["age_at_first_birth"].first().median()
    pos = d["pos_group_career"]
    blocks = {
        "Position (career mode)": {"Defenders": d[pos == "DF"], "Midfielders": d[pos == "MF"],
                                   "Forwards": d[pos == "FW"]},
        "Age at first birth": {f"<= {med:.1f}": d[d["age_at_first_birth"] <= med],
                               f"> {med:.1f}": d[d["age_at_first_birth"] > med]},
    }
    est = {}  # est[block][group][outcome] = (b, se, p, players)
    for bl, groups in blocks.items():
        est[bl] = {}
        for g, sub in groups.items():
            est[bl][g] = {}
            for o in PRIMARY:
                f, dd = fit(sub, o)
                est[bl][g][o.col] = (f.coef()["daughter_post"], f.se()["daughter_post"],
                                     f.pvalue()["daughter_post"], dd["player_id"].nunique())

    rows = {}
    for bl, gs in est.items():
        for g, e in gs.items():
            rows[f"{bl}: {g}"] = [f"{b:.3f}{stars(p)} ({se:.3f}) [{n}]"
                                  for b, se, p, n in (e[o.col] for o in PRIMARY)]
        rows[f"{bl}: p-value, equal effects"] = [
            f"{equality_p([gs[g][o.col] for g in gs]):.3f}" for o in PRIMARY]
    write_md(pd.DataFrame(rows, index=[o.label for o in PRIMARY]).T, "heterogeneity",
             "Supplementary analysis: effect of a first daughter by subgroup",
             "Exploratory. Separate regressions by subgroup, main specification. Cells: "
             "Daughter x Post (SE) [players]. Equal-effects p: Wald test across subgroups. "
             "* p<0.1, ** p<0.05, *** p<0.01.")

    lines = []
    for bl, gs in est.items():
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{bl}}}}} \\")
        for g, e in gs.items():
            cells = [c for o in PRIMARY for c in (f"{tex_num(e[o.col][0])}{stars(e[o.col][2])}",
                                                   f"{e[o.col][3]:,}")]
            se = [c for o in PRIMARY for c in (f"({e[o.col][1]:.3f})", "")]
            g = g.replace("<=", r"$\leq$").replace(">", "$>$")
            lines += [rf"\quad {g} & {' & '.join(cells)} \\", rf" & {' & '.join(se)} \\"]
        ps = [c for o in PRIMARY for c in (f"{equality_p([gs[g][o.col] for g in gs]):.3f}", "")]
        lines += [rf"\quad $p$-value, equal effects & {' & '.join(ps)} \\", r"\midrule"]
    table_float(
        "heterogeneity", "Supplementary analysis: effect of a first daughter by subgroup",
        "lcccc",
        " & \\multicolumn{2}{c}{Cooperation index} & \\multicolumn{2}{c}{Physical index} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        " & Daughter $\\times$ Post & Players & Daughter $\\times$ Post & Players \\\\",
        "\n".join(lines[:-1]),
        "Exploratory. Each cell comes from a separate regression on the subgroup, with the "
        "specification of Table~\\ref{tab:main_results}. Position is the player's most "
        "common position group over his career; goalkeepers are not shown. The age split "
        f"is at the median age at the first birth ({med:.1f} years). ``$p$-value, equal "
        "effects'' tests whether the coefficients are the same in all subgroups of the "
        "block (Wald test; the subgroups contain different players, so their estimates "
        "are independent). Standard errors clustered by player in parentheses. "
        "* $p<0.1$, ** $p<0.05$, *** $p<0.01$.")


# ---------------------------------------------------------------- index checks
def cronbach(z):
    """Cronbach's alpha of the component z-scores (complete cases)."""
    z = z.dropna()
    k = z.shape[1]
    return k / (k - 1) * (1 - z.var().sum() / z.sum(axis=1).var())


def index_validation(path):
    """Internal consistency of each index on all Big-5 players (child's sex not used)."""
    s = pd.read_parquet(path)
    s = s[(s["season"] >= INDEX_START) & (s["minutes"] >= MIN_MINUTES)
          & s["pos_group"].notna()].reset_index(drop=True)
    rows = [(label, len(comps), cronbach(z_scores(s, comps)))
            for label, comps in INDICES.values()]
    sample = (f"All Big-5 league player-seasons from {INDEX_START}-{(INDEX_START + 1) % 100:02d} "
              f"with at least {MIN_MINUTES} minutes ({len(s):,} player-seasons, "
              f"{s['player_id'].nunique():,} players), fathers or not")
    tab = pd.DataFrame([[lab, k, f"{a:.2f}"] for lab, k, a in rows],
                       columns=["Index", "Components", "Cronbach's alpha"]).set_index("Index")
    write_md(tab, "index_validation", "Internal consistency of the outcome indices",
             f"{sample}; the child's sex is not used. Components z-scored within position "
             "group x league x season.")
    table_float(
        "index_validation", "Internal consistency of the outcome indices", "lcc",
        " & Components & Cronbach's $\\alpha$ \\\\",
        "\n".join(f"{lab} & {k} & {a:.2f} \\\\" for lab, k, a in rows),
        f"{sample}; the child's sex is not used. Components are z-scored within position "
        "group $\\times$ league $\\times$ season. Cooperation: pass share of expected "
        "chances, expected assists per 90 and passes into the penalty area per 90. "
        "Physical: fouls per 90, yellow cards per 90 and the foul ratio.")


# ---------------------------------------------------------------- event study
def event_study(d):
    lo, hi = EVENT_WINDOW
    ks = [t for t in range(lo, hi + 1) if t != -1]
    rhs = " + ".join([f"d_{k_name(t)}" for t in ks] + [k_name(t) for t in ks])
    outs = PRIMARY + [CAPTAIN]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8))
    axes = axes.ravel()
    axes[-1].set_visible(False)
    ticks = list(range(lo, hi + 1))
    labels = [f"≤{lo}" if t == lo else f"≥{hi}" if t == hi else str(t) for t in ticks]
    for ax, o in zip(axes, outs):
        f, _ = fit(d, o, rhs=rhs)
        b, se = f.coef(), f.se()
        pts = [(-1, 0.0, 0.0)] + [(t, b[f"d_{k_name(t)}"], 1.96 * se[f"d_{k_name(t)}"])
                                  for t in ks if f"d_{k_name(t)}" in b]
        x, y, e = map(np.array, zip(*sorted(pts)))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(-0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.errorbar(x, y, yerr=e, fmt="o", color=BLUE, ms=6, lw=2, capsize=0,
                    mec="white", mew=1)
        ax.set_title(o.label, fontsize=11, color=INK, loc="left")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK2)
        ax.set_xticks(ticks, labels)
        ax.set_xlabel("Seasons from first birth (0 = season of birth)", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIGURES / "event_study.png", dpi=200)
    plt.close(fig)


def main():
    for p in (TABLES, FIGURES, LATEX):
        p.mkdir(parents=True, exist_ok=True)
    s = load(DATA)
    main_s = s[s["main_sample"] == 1]
    balance(main_s)
    main_results(main_s)
    heterogeneity(main_s)
    event_study(main_s)
    index_validation(SEASONS)
    print(f"-> {TABLES}\n-> {FIGURES}\n-> {LATEX}")


if __name__ == "__main__":
    main()
