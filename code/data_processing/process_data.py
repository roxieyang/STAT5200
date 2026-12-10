"""Data processing: raw files -> analysis dataset and sample funnel.

    python code/data_processing/process_data.py

Inputs (data/raw/, not in the repository):
    fbref_matchlog_{summary,miscellaneous,passing,goal_shot_creation,
                    defensive_actions,possession,pass_types}.csv
                                     FBref player match logs, all competitions
    mc_players_kids.xlsx             children coded by research assistants
    forum_all_matched.csv            children from fan forums, matched to FBref
    players_kids_long.csv            children from web searches (one row per child)
    kids_manual_review_confirmed.csv first children checked by hand

Outputs:
    data/processed/kids_first_child.csv   one row per searched player
    data/processed/matches_top5.parquet   one row per player x Big-5 league match
    data/processed/player_season.parquet  one row per player x season (all players)
    data/processed/analysis_dataset.csv   fathers x season: input of the analysis
    result/tables/sample_funnel.md, result/latex/sample_funnel.tex

Steps:
1. Children: each player's first child across the three sources, then the
   hand-checked corrections.
2. Matches: Big-5 men's league matches with all FBref match-log tables.
3. Player-seasons: per-90 rates, club, position, captaincy and event time
   relative to the first birth.
4. Analysis dataset and sample funnel.
"""
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
PROCESSED = REPO / "data" / "processed"
TABLES = REPO / "result" / "tables"
LATEX = REPO / "result" / "latex"

KIDS_OUT = PROCESSED / "kids_first_child.csv"
MATCHES_OUT = PROCESSED / "matches_top5.parquet"
SEASON_OUT = PROCESSED / "player_season.parquet"
ANALYSIS_OUT = PROCESSED / "analysis_dataset.csv"

# Full squads are in the match logs from 2016-17 on, and the indices start in
# 2017-18, so the sample funnel starts from every player in a Big-5 league
# match from 2017-18 on.
FULL_SAMPLE_START = 2017
MIN_MINUTES = 450  # season threshold, as in the analysis


# =====================================================================
# 1. Children
# =====================================================================
SOURCE_ORDER = ["legacy", "forum", "current"]  # precedence among the sources
AGREE_DAYS = 31  # first-child dates further apart than this disagree
LEGACY_COLLECTED = pd.Timestamp("2025-01-01")  # when the coded sheet was made
SEX = {"female": "female", "f": "female", "male": "male", "m": "male",
       "girl": "female", "daughter": "female", "boy": "male", "son": "male"}
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def norm_sex(x):
    return SEX.get(str(x).strip().lower()) if isinstance(x, str) else None


def parse_partial_date(s: pd.Series) -> pd.DataFrame:
    """'YYYY', 'YYYY-MM' or 'YYYY-MM-DD' -> midpoint, lower and upper bound.

    Partial dates are imputed to the midpoint (year -> Jul 1, month -> 15th).
    """
    s = s.fillna("").str.strip()
    y = s.str.extract(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$")
    year, month, day = (pd.to_numeric(y[i], errors="coerce") for i in range(3))

    def ymd(yy, mm, dd):
        return pd.to_datetime(pd.DataFrame({"year": yy, "month": mm, "day": dd}),
                              errors="coerce")

    lo = ymd(year, month.fillna(1), day.fillna(1))
    hi = ymd(year, month.fillna(12), 1) + pd.offsets.MonthEnd(0)
    hi = hi.where(day.isna(), lo)
    mid = ymd(year, month.fillna(7), day.fillna(15))
    mid = mid.where(month.notna() | year.isna(), ymd(year, 7, 1))
    granularity = pd.Series("missing", index=s.index)
    granularity[year.notna()] = "year"
    granularity[month.notna()] = "month"
    granularity[day.notna()] = "day"
    return pd.DataFrame({"date": mid, "lo": lo, "hi": hi, "granularity": granularity})


def read_xlsx(path) -> pd.DataFrame:
    """First sheet of an .xlsx as strings (header = first row)."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target")
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    target = rels[wb.find("m:sheets", _NS)[0].get(f"{{{_NS['r']}}}id")].lstrip("/")
    target = target if target.startswith("xl/") else "xl/" + target

    def col(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group():
            n = n * 26 + ord(ch) - 64
        return n - 1

    rows = []
    for row in ET.fromstring(z.read(target)).iter(f"{{{_NS['m']}}}row"):
        vals = {}
        for c in row.findall("m:c", _NS):
            v = c.find("m:v", _NS)
            if c.get("t") == "s" and v is not None:
                vals[col(c.get("r"))] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                vals[col(c.get("r"))] = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
            elif v is not None:
                vals[col(c.get("r"))] = v.text
        rows.append(vals)
    header = [rows[0].get(i) for i in range(max(rows[0]) + 1)]
    df = pd.DataFrame([[r.get(i) for i in range(len(header))] for r in rows[1:]],
                      columns=header)
    return df.apply(lambda s: s.str.strip() if s.dtype == object else s).replace("", None)


def legacy_date(x):
    """dd/mm/yyyy, Excel serial, mm/yyyy or yyyy -> ISO string; else None."""
    if not isinstance(x, str) or x.strip().lower() in ("", "nan", "na"):
        return None
    s = x.strip()
    if re.fullmatch(r"\d{5}(\.0+)?", s):  # Excel serial (days since 1899-12-30)
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(s)))).strftime("%Y-%m-%d")
    s = re.sub(r"[./-]", "/", s).replace("//", "/")
    s = re.sub(r"^(\d{1,2})/(\d{2})(\d{4})$", r"\1/\2/\3", s)  # '28/032023'
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s):
        day, mon = int(m[1]), int(m[2])
        if mon > 12 and day <= 12:  # unambiguous US order, e.g. '10/29/2021'
            day, mon = mon, day
        d = pd.to_datetime(f"{m[3]}-{mon}-{day}", errors="coerce")
        return None if pd.isna(d) else d.strftime("%Y-%m-%d")
    if m := re.fullmatch(r"(\d{1,2})/(\d{4})", s):
        return f"{m[2]}-{int(m[1]):02d}" if 1 <= int(m[1]) <= 12 else None
    if m := re.fullmatch(r"(\d{4})(/0+)?", s):  # year, possibly stored as '2024.0'
        return m[1]
    return None


def legacy_children(path):
    """Coded sheet -> (one row per child, players reported without children)."""
    df = read_xlsx(path)
    df = df[(pd.to_numeric(df["female"], errors="coerce") == 0) & df["playerid_fbref"].notna()]
    if df["playerid_fbref"].duplicated().any():  # keep the most complete row
        df = (df.assign(_n=df.notna().sum(axis=1)).sort_values("_n", ascending=False)
                .drop_duplicates("playerid_fbref").drop(columns="_n"))
    n_rep = pd.to_numeric(df["num_kids"], errors="coerce")
    out = []
    for (_, r), n in zip(df.iterrows(), n_rep):
        seq = 0
        for i in range(1, 7):
            name, sex, raw = (None if str(v).strip().lower() in ("nan", "na", "none") else v
                              for v in (r.get(f"name{i}"), r.get(f"gender{i}"),
                                        r.get(f"birthday{i}")))
            if not any(isinstance(v, str) and v for v in (name, sex, raw)):
                continue
            seq += 1
            out.append(dict(fbref_id=r["playerid_fbref"], player=r["playername_fbref"],
                            player_birth_date=legacy_date(r.get("player_birthday")),
                            child_seq=seq, birth_raw=legacy_date(raw), sex=norm_sex(sex),
                            n_reported=n))
    no_kids = df.loc[n_rep == 0].set_index("playerid_fbref")["playername_fbref"]
    return pd.DataFrame(out), no_kids


def forum_date(x):
    s = x.strip()
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s):
        d = pd.to_datetime(f"{m[3]}-{m[2]}-{m[1]}", errors="coerce")
        return None if pd.isna(d) else d.strftime("%Y-%m-%d")
    if m := re.fullmatch(r"(\d{1,2})/(\d{4})", s):
        return f"{m[2]}-{int(m[1]):02d}" if 1 <= int(m[1]) <= 12 else None
    if re.fullmatch(r"\d{4}", s):
        return s
    return None  # ranges such as '2009/2010', notes, empty


def forum_children(path):
    """Forum families -> one row per child.

    Ambiguous matches are dropped. A player matched to several forum families is
    kept only if their earliest children agree (same sex, within AGREE_DAYS);
    the family listing the most children is used.
    """
    f = pd.read_csv(path, dtype=str, encoding="utf-8")
    f = f[(f["player_gender"] == "men") & (f["match_ambiguous"] != "True")]
    out = []
    for _, r in f.iterrows():
        toks = [t for t in str(r["children_summary"] or "").split("|") if t.strip()]
        for seq, tok in enumerate(toks, 1):
            m = re.match(r"^(.*?)\[([^\]]*)\]\s*(.*)$", tok.strip())
            if m:
                out.append(dict(fbref_id=r["fbref_id"], forum_id=r["forum_id"], player=r["player"],
                                player_birth_date=r["player_birth_date"]
                                if isinstance(r["player_birth_date"], str) else None,
                                child_seq=seq, birth_raw=forum_date(m[3]), sex=norm_sex(m[2]),
                                n_reported=pd.to_numeric(r["n_children"], errors="coerce")))
    ch = pd.DataFrame(out)
    ch["_d"] = pd.to_datetime(ch["birth_raw"], format="mixed", errors="coerce")
    fam = (ch.dropna(subset=["_d"]).sort_values("_d")
             .groupby(["fbref_id", "forum_id"]).first()[["_d", "sex"]].reset_index())
    g = fam.groupby("fbref_id").agg(n=("forum_id", "size"), n_sex=("sex", "nunique"),
                                    lo=("_d", "min"), hi=("_d", "max"))
    drop = g.index[(g["n"] > 1) & ((g["n_sex"] > 1)
                                   | ((g["hi"] - g["lo"]).dt.days > AGREE_DAYS))]
    ch = ch[~ch["fbref_id"].isin(drop)]
    size = ch.groupby(["fbref_id", "forum_id"]).size().rename("k").reset_index()
    keep = size.sort_values("k", ascending=False).drop_duplicates("fbref_id")
    ch = ch.merge(keep[["fbref_id", "forum_id"]], on=["fbref_id", "forum_id"])
    return ch.drop(columns=["forum_id", "_d"])


def source_first_child(ch):
    """One source's children -> one row per player with the earliest-dated child.

    If no child is dated, the sex is kept only when a single child is listed.
    undated_sibling: another listed child has no date, so it could be older.
    """
    d = parse_partial_date(ch["birth_raw"])
    ch = ch.assign(birth=d["date"], birth_lo=d["lo"], birth_hi=d["hi"],
                   birth_granularity=d["granularity"])
    out = ch.groupby("fbref_id").agg(
        player=("player", "first"), player_birth_date=("player_birth_date", "first"),
        n_children=("child_seq", "size"),
        n_children_dated=("birth", lambda x: x.notna().sum()),
        n_reported=("n_reported", "first"))
    dated = ch[ch["birth"].notna()].sort_values(["fbref_id", "birth_lo", "child_seq"])
    first = dated.groupby("fbref_id").head(1).set_index("fbref_id")
    out = out.join(first[["birth_raw", "sex", "birth", "birth_lo", "birth_hi",
                          "birth_granularity"]])
    single = ch[~ch["fbref_id"].isin(first.index)].groupby("fbref_id").filter(
        lambda g: len(g) == 1).set_index("fbref_id")["sex"]
    out.loc[single.index, "sex"] = single
    out["birth_granularity"] = out["birth_granularity"].fillna("missing")
    same = dated.merge(first[["birth_lo"]].rename(columns={"birth_lo": "f_lo"}),
                       left_on="fbref_id", right_index=True)
    same = same[(same["birth_lo"] == same["f_lo"]) & (same["birth_granularity"] == "day")]
    out = out.join(same.groupby("fbref_id").agg(
        first_birth_n_children=("child_seq", "size"),
        first_birth_sexes=("sex", lambda x: "+".join(sorted(x.fillna("unknown"))))))
    out["first_birth_n_children"] = out["first_birth_n_children"].fillna(1)
    sexes = out["first_birth_sexes"].fillna("")
    out["mixed"] = sexes.str.contains("female") & sexes.str.contains(r"(?<!fe)male")
    n_max = np.maximum(out["n_children"], out["n_reported"].fillna(0))
    out["undated_sibling"] = out["birth"].notna() & (out["n_children_dated"] < n_max)
    return out


def current_children(path):
    """Web-search collection -> one row per searched player with the first child.

    First child = lowest child_order across all partners; a sibling with the
    same exact date marks a multiple birth.
    """
    raw = pd.read_csv(path, dtype=str, encoding="utf-8")
    raw["child_order"] = pd.to_numeric(raw["child_order"], errors="coerce")
    players = raw.groupby("fbref_id", sort=False).agg(
        player=("player", "first"), player_birth_date=("player_birth_date", "first"),
        kids_status=("kids_status", "first")).reset_index()
    kids = raw[raw["child_order"].notna()].copy()
    d = parse_partial_date(kids["birth_date"])
    kids = kids.assign(birth=d["date"], birth_lo=d["lo"], birth_hi=d["hi"],
                       birth_granularity=d["granularity"])
    counts = kids.groupby("fbref_id").agg(n_children=("child_order", "size"))
    kids = kids.sort_values(["fbref_id", "child_order", "birth"])
    first = kids.groupby("fbref_id").head(1).set_index("fbref_id")
    same = kids.merge(first[["birth"]].rename(columns={"birth": "first_birth"}),
                      left_on="fbref_id", right_index=True)
    same = same[(same["birth_granularity"] == "day") & (same["birth"] == same["first_birth"])]
    multi = same.groupby("fbref_id").agg(
        first_birth_n_children=("child_order", "size"),
        first_birth_sexes=("sex", lambda x: "+".join(sorted(x.fillna("unknown")))))
    out = pd.DataFrame({
        "first_child_sex": first["sex"], "first_child_birth_raw": first["birth_date"],
        "first_child_date_precision": first["date_precision"],
        "first_child_birth_granularity": first["birth_granularity"],
        "first_child_birth": first["birth"], "first_child_birth_lo": first["birth_lo"],
        "first_child_birth_hi": first["birth_hi"],
        "first_child_confidence": first["confidence"],
    }).join(multi).join(counts)
    out["first_birth_n_children"] = out["first_birth_n_children"].fillna(1)
    out["first_birth_multiple"] = out["first_birth_n_children"] > 1

    res = players.merge(out, left_on="fbref_id", right_index=True, how="left")
    res["n_children"] = res["n_children"].fillna(0).astype(int)
    res["has_child"] = (res["n_children"] > 0) | (res["kids_status"] == "found")
    res["first_child_female"] = res["first_child_sex"].map({"female": 1, "male": 0}).astype("Int64")
    sexes = res["first_birth_sexes"].fillna("")
    mixed = sexes.str.contains("female") & sexes.str.contains(r"(?<!fe)male")
    res.loc[mixed, "first_child_female"] = pd.NA  # mixed-sex twins: treatment unclear
    res["first_birth_mixed_sex"] = mixed
    return res


def merge_sources(res, srcs, legacy_none):
    """Choose each player's first child across the sources.

    Usable = sex known (not mixed-sex twins) and birth dated to the month or
    day. The source with the best information wins (usable > some information),
    ties broken by SOURCE_ORDER. Flags:
      source_conflict - usable sources disagree on sex or by more than
                        AGREE_DAYS, or the coded sheet reports no children for
                        a birth before it was made;
      corroborated    - the coded sheet agrees with another source: confidence
                        'high'; a first child from an uncorroborated coded or
                        forum record is 'medium'.
    """
    res = res.set_index("fbref_id")
    cand = {"current": pd.DataFrame({
        "sex": res["first_child_sex"], "birth": res["first_child_birth"],
        "gran": res["first_child_birth_granularity"], "raw": res["first_child_birth_raw"],
        "mixed": res["first_birth_mixed_sex"].fillna(False).astype(bool),
    })[res["has_child"]]}
    for n, s in srcs.items():
        cand[n] = pd.DataFrame({"sex": s["sex"], "birth": s["birth"],
                                "gran": s["birth_granularity"], "raw": s["birth_raw"],
                                "mixed": s["mixed"]})
    c = pd.concat(cand, names=["source", "fbref_id"]).reset_index()
    sex_ok = c["sex"].isin(["female", "male"])
    c["usable"] = sex_ok & c["gran"].isin(["day", "month"]) & ~c["mixed"]
    c["score"] = np.where(c["usable"], 2, np.where(sex_ok | c["birth"].notna(), 1, 0))
    c["rank"] = c["source"].map(SOURCE_ORDER.index)
    pick = (c.sort_values(["score", "rank"], ascending=[False, True])
             .drop_duplicates("fbref_id").set_index("fbref_id"))

    u = c[c["usable"]]
    a = u.groupby("fbref_id").agg(n_sex=("sex", "nunique"), lo=("birth", "min"),
                                  hi=("birth", "max"))
    conflict = set(a.index[(a["n_sex"] > 1) | ((a["hi"] - a["lo"]).dt.days > AGREE_DAYS)])
    early = pick.index[pick["birth"] < LEGACY_COLLECTED]
    conflict |= set(early.intersection(legacy_none.index))
    lg = u[u["source"] == "legacy"][["fbref_id", "sex", "birth"]]
    oth = u[u["source"] != "legacy"].merge(lg, on="fbref_id", suffixes=("", "_lg"))
    agree = (oth["sex"] == oth["sex_lg"]) & (
        (oth["birth"] - oth["birth_lg"]).dt.days.abs() <= AGREE_DAYS)
    corroborated = set(oth.loc[agree, "fbref_id"])

    # players found only in the coded sheet or the forum
    new = pick.index.difference(res.index)
    if len(new):
        info = pd.concat([srcs[s].loc[srcs[s].index.intersection(new),
                                      ["player", "player_birth_date"]]
                          for s in SOURCE_ORDER if s in srcs])
        info = info[~info.index.duplicated()]
        add = pd.DataFrame(index=new).join(info).assign(kids_status="found", has_child=True)
        add["player_birth_date"] = pd.to_datetime(add["player_birth_date"], errors="coerce")
        res = pd.concat([res, add])
    # reported childless by the coded sheet: searched non-fathers
    none_new = legacy_none.index.difference(res.index)
    res = pd.concat([res, pd.DataFrame(
        {"player": legacy_none.reindex(none_new), "kids_status": "none_legacy",
         "has_child": False}, index=none_new)])
    res["player_birth_date"] = pd.to_datetime(res["player_birth_date"], errors="coerce")
    for s in SOURCE_ORDER:  # fill a missing player birth date
        if s in srcs:
            res["player_birth_date"] = res["player_birth_date"].fillna(
                pd.to_datetime(srcs[s]["player_birth_date"], errors="coerce").reindex(res.index))

    # take the first child from the chosen source
    for s, ids in pick[pick["source"] != "current"].groupby("source").groups.items():
        f = srcs[s].loc[ids]
        vals = {
            "first_child_sex": f["sex"], "first_child_birth_raw": f["birth_raw"],
            "first_child_date_precision": f["birth_granularity"],
            "first_child_birth_granularity": f["birth_granularity"],
            "first_child_birth": f["birth"], "first_child_birth_lo": f["birth_lo"],
            "first_child_birth_hi": f["birth_hi"],
            "first_birth_n_children": f["first_birth_n_children"],
            "first_birth_sexes": f["first_birth_sexes"],
            "first_birth_multiple": f["first_birth_n_children"] > 1,
            "first_birth_mixed_sex": f["mixed"],
            "first_child_female": f["sex"].map({"female": 1, "male": 0}).where(~f["mixed"]),
            "n_children": f["n_children"], "has_child": True, "kids_status": "found",
        }
        for col, v in vals.items():
            res.loc[ids, col] = v.reindex(ids) if isinstance(v, pd.Series) else v
        res.loc[ids, "first_child_confidence"] = "medium"

    res["first_child_female"] = res["first_child_female"].astype("Int64")
    res["n_children"] = res["n_children"].fillna(0).astype(int)
    res["first_child_source"] = pick["source"].reindex(res.index)
    res["source_conflict"] = res.index.isin(list(conflict))
    res["corroborated"] = res.index.isin(list(corroborated))
    res.loc[res["corroborated"], "first_child_confidence"] = "high"
    return res.rename_axis("fbref_id").reset_index()


def manual_date(x):
    """Free-form checked date -> 'YYYY-MM-DD' / 'YYYY-MM' / 'YYYY', or None.

    Accepts 'Feb 24 2018', 'Dec XX 2020' (day unknown), 'Aug-21', '2021',
    ISO dates and m/d/yyyy.
    """
    if not isinstance(x, str) or not x.strip():
        return None
    s = re.sub(r"\s+", " ", x.strip().replace(",", " ").replace(".", " "))
    if re.fullmatch(r"\d{4}(-\d{2}){0,2}", s):
        return s
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s):
        return f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}"
    if m := re.fullmatch(r"([A-Za-z]+) (\d{1,2}|XX) (\d{4})", s, flags=re.I):
        mon = MONTHS.get(m[1][:3].lower())
        if mon:
            return f"{m[3]}-{mon:02d}" + ("" if m[2].upper() == "XX" else f"-{int(m[2]):02d}")
    if m := re.fullmatch(r"([A-Za-z]+)[ -](\d{2}|\d{4})", s):
        mon = MONTHS.get(m[1][:3].lower())
        if mon:
            return f"{m[2] if len(m[2]) == 4 else '20' + m[2]}-{mon:02d}"
    if m := re.fullmatch(r"(?:XX )?(?:XX )?(\d{4})", s, flags=re.I):
        return m[1]
    return None


def read_checked(path):
    """Hand-checked file -> first child per player (earliest-dated listed child).

    A name containing 'twin', or two listed children with the same date, marks a
    multiple birth. Without any date, the sex is used only for a single child.
    """
    r = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    out = []
    for _, row in r.iterrows():
        listed = []
        for p in ("first_kid", "second", "third"):
            name, sex, raw = (row.get(f"{p}_{k}") for k in ("name", "gender", "birthday"))
            if all(pd.isna(v) or not str(v).strip() for v in (name, sex, raw)):
                continue
            listed.append({"sex": norm_sex(sex), "date": manual_date(raw),
                           "twin": "twin" in str(name).lower()})
        if not listed:
            continue
        rec = {"fbref_id": row["fbref_id"], "rev_birth": None, "rev_sex": None,
               "rev_multiple": False, "rev_sexes": None}
        dated = [k for k in listed if k["date"]]
        if dated:
            lo = parse_partial_date(pd.Series([k["date"] for k in dated]))["lo"]
            firsts = [k for k, l in zip(dated, lo) if l == lo.min()]
            rec["rev_birth"] = firsts[0]["date"]
            rec["rev_multiple"] = len(firsts) > 1 or any(k["twin"] for k in firsts)
            sexes = sorted({k["sex"] for k in firsts if k["sex"]})
            rec["rev_sexes"] = "+".join(sexes) or None
            rec["rev_sex"] = sexes[0] if len(sexes) == 1 else None
        elif len(listed) == 1:
            rec["rev_sex"], rec["rev_multiple"] = listed[0]["sex"], listed[0]["twin"]
        out.append(rec)
    return pd.DataFrame(out).set_index("fbref_id")


def apply_checked(res, rev):
    """Overwrite the first child with the hand-checked information.

    The checked date replaces the collected one, unless the collected date is
    more precise and lies inside the checked date (e.g. checked 'Aug 2021',
    collected 2021-08-16).
    """
    res["manually_checked"] = False
    idx = res["fbref_id"].isin(rev.index)
    c = rev.reindex(res["fbref_id"]).set_index(res.index)
    res.loc[idx, "manually_checked"] = True

    has_date = idx & c["rev_birth"].notna()
    d = parse_partial_date(c.loc[has_date, "rev_birth"])
    rank = {"missing": 0, "year": 1, "month": 2, "day": 3}
    keep_old = (res.loc[has_date, "first_child_birth"].between(d["lo"], d["hi"])
                & (res.loc[has_date, "first_child_birth_granularity"].map(rank)
                   > d["granularity"].map(rank)))
    new_date = has_date.copy()
    new_date[has_date] = ~keep_old
    d = d[~keep_old]
    res.loc[new_date, "first_child_birth_raw"] = c.loc[new_date, "rev_birth"]
    res.loc[new_date, "first_child_date_precision"] = "manual"
    for col, src in [("first_child_birth", "date"), ("first_child_birth_lo", "lo"),
                     ("first_child_birth_hi", "hi"),
                     ("first_child_birth_granularity", "granularity")]:
        res.loc[new_date, col] = d[src]
    res.loc[idx, "has_child"] = True

    new_sex = idx & c["rev_sex"].notna()
    res.loc[new_sex, "first_child_sex"] = c.loc[new_sex, "rev_sex"]
    res.loc[new_sex, "first_child_female"] = (c.loc[new_sex, "rev_sex"] == "female").astype(int)
    res.loc[idx, "first_birth_multiple"] = res.loc[idx, "first_birth_multiple"].fillna(False)
    res.loc[idx & c["rev_multiple"].fillna(False).astype(bool), "first_birth_multiple"] = True
    mixed = idx & (c["rev_sexes"] == "female+male")
    res.loc[mixed, "first_birth_mixed_sex"] = True
    res.loc[mixed, "first_child_female"] = pd.NA
    res.loc[new_sex & ~mixed, "first_birth_mixed_sex"] = False
    return res


def build_kids():
    res = current_children(RAW / "players_kids_long.csv")
    legacy, legacy_none = legacy_children(RAW / "mc_players_kids.xlsx")
    srcs = {"legacy": source_first_child(legacy),
            "forum": source_first_child(forum_children(RAW / "forum_all_matched.csv"))}
    res = merge_sources(res, srcs, legacy_none)
    res = apply_checked(res, read_checked(RAW / "kids_manual_review_confirmed.csv"))
    res.to_csv(KIDS_OUT, index=False, encoding="utf-8")
    kids = pd.read_csv(KIDS_OUT, dtype={"fbref_id": str}, parse_dates=[
        "player_birth_date", "first_child_birth", "first_child_birth_lo", "first_child_birth_hi"])
    kids["first_child_female"] = kids["first_child_female"].astype("Int64")
    print(f"kids: {len(kids):,} searched players, {int(kids['has_child'].sum()):,} fathers")
    return kids


# =====================================================================
# 2. Matches
# =====================================================================
TOP5_ANCHOR = {"Premier League": "Arsenal", "La Liga": "Real Madrid",
               "Serie A": "Juventus", "Bundesliga": "Bayern Munich", "Ligue 1": "Paris S-G"}
# Austrian Bundesliga clubs: must not survive the league filter
MUST_DROP = {"Bundesliga": ["Admira", "Austria Wien", "RB Salzburg",
                            "SC Austria Lustenau", "Wolfsberger AC"]}
# Women's clubs linked to a men's league through shared club names
WOMEN_ONLY_CLUBS = {
    "Bundesliga": ["Turbine Potsdam", "Essen", "Sand", "FFC Frankfurt",
                   "USV Jena", "Carl-Zeiss Jena", "SV Meppen"],
    "Serie A": ["Orobica Calcio", "Tavagnacco", "Florentia", "Pink Bari",
                "San Marino", "FC Como Women", "ASD Calcio Pomigliano",
                "AGSM Verona", "ChievoVerona", "AC Milan", "Internazionale", "AS Roma"],
}
# Summary table; the raw header has "Att" twice, so columns are named explicitly.
RAW_COLS = {
    "Date": "date", "Day": "weekday", "Comp": "comp", "Round": "round",
    "Venue": "venue", "Result": "result", "Squad": "squad",
    "Opponent": "opponent", "Start": "start_raw", "Pos": "pos", "Min": "minutes",
    "Gls": "goals", "Ast": "assists", "PK": "pk_goals", "PKatt": "pk_att",
    "Sh": "shots", "SoT": "shots_on_target", "CrdY": "yellow_cards",
    "CrdR": "red_cards", "Touches": "touches", "Tkl": "tackles",
    "Int": "interceptions", "Blocks": "blocks", "xG": "xg", "npxG": "npxg",
    "xAG": "xag", "SCA": "sca", "GCA": "gca", "Cmp": "passes_cmp",
    "Att_pass": "passes_att", "Cmp%": "pass_cmp_pct", "PrgP": "prog_passes",
    "Carries": "carries", "PrgC": "prog_carries", "Att_takeon": "takeons_att",
    "Succ": "takeons_succ", "URL": "url",
}
STAT_COLS = list(RAW_COLS.values())[10:-1]  # minutes ... takeons_succ
MISC_COLS = {
    "2CrdY": "second_yellows", "Fls": "fouls_committed", "Fld": "fouls_drawn",
    "Off": "offsides", "Crs": "crosses", "TklW": "tackles_won",
    "PKwon": "pk_won", "PKcon": "pk_conceded", "OG": "own_goals",
    "Recov": "recoveries", "Won": "aerials_won", "Lost": "aerials_lost",
}
# Other tables repeat column names, so columns are named by position: all
# columns between the 11 common ones and URL; "_" = not kept.
COMMON_HEAD = ["Date", "Day", "Comp", "Round", "Venue", "Result", "Squad",
               "Opponent", "Start", "Pos", "Min"]
EXTRA_TABLES = {
    "passing": ["_", "_", "_", "_", "_", "short_cmp", "short_att", "_",
                "medium_cmp", "medium_att", "_", "_", "_", "_",
                "_", "_", "xa", "key_passes", "passes_final_third",
                "passes_pen_area", "crosses_pen_area", "_"],
    "goal_shot_creation": ["_", "sca_passlive", "sca_passdead", "sca_takeon",
                           "sca_shot", "sca_fouled", "sca_defense",
                           "_", "_", "_", "_", "_", "_", "_"],
    "defensive_actions": ["_", "_", "tkl_def3rd", "tkl_mid3rd", "tkl_att3rd",
                          "challenges_tkl", "challenges_att", "_", "challenges_lost",
                          "_", "_", "_", "_", "_", "clearances", "errors"],
    "possession": ["_", "touches_def_pen", "touches_def3rd", "touches_mid3rd",
                   "touches_att3rd", "touches_att_pen", "_", "_", "_", "_",
                   "takeons_tackled", "_", "_", "_", "_", "_",
                   "carries_final_third", "carries_pen_area", "miscontrols",
                   "dispossessed", "passes_received", "prog_received"],
    "pass_types": ["_", "passes_live", "passes_dead", "passes_fk", "_", "_", "_",
                   "_", "passes_ck", "_", "_", "_", "_", "_", "_"],
}
MATCH_KEY = ["player_id", "date", "squad", "opponent", "comp"]
POS_GROUP = {"GK": "GK", "CB": "DF", "LB": "DF", "RB": "DF", "WB": "DF",
             "DF": "DF", "DM": "MF", "CM": "MF", "AM": "MF", "LM": "MF",
             "RM": "MF", "MF": "MF", "LW": "FW", "RW": "FW", "FW": "FW"}


def league_component(df, anchor):
    """Clubs connected to `anchor` by having played each other.

    FBref competition names are not unique across countries ("Premier League"
    also covers Russia and Ukraine, "Bundesliga" Austria, "Serie A" Ecuador),
    so the league is the set of clubs that play the anchor club's opponents.
    """
    adj = {}
    for a, b in df[["squad", "opponent"]].drop_duplicates().itertuples(index=False):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, stack = {anchor}, [anchor]
    while stack:
        for nb in adj.get(stack.pop(), ()):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen


def read_table(path, names, keep, rename):
    """One match-log table, Big-5 competition names only, one row per match key.

    Duplicates (the same match listed under two season pages) keep the copy
    with the most non-missing statistics.
    """
    t = pacsv.read_csv(path, read_options=pacsv.ReadOptions(column_names=names, skip_rows=1),
                       convert_options=pacsv.ConvertOptions(
                           include_columns=keep, column_types={c: "string" for c in keep},
                           strings_can_be_null=False)).to_pandas()
    t = t[t["Comp"].isin(TOP5_ANCHOR)].rename(columns={
        "Date": "date", "Comp": "comp", "Squad": "squad", "Opponent": "opponent", **rename})
    t["player_id"] = t["URL"].str.extract(r"/players/([^/]+)/")[0]
    t["date"] = pd.to_datetime(t["date"], errors="coerce")
    stats = [rename.get(c, c) for c in keep[5:]]
    for c in stats:
        t[c] = pd.to_numeric(t[c].replace("", pd.NA), errors="coerce")
    t["_n"] = t[stats].notna().sum(axis=1)
    t = (t.sort_values(MATCH_KEY + ["_n"], ascending=[True] * 5 + [False])
         .drop_duplicates(MATCH_KEY))
    return t[MATCH_KEY + stats]


def build_matches():
    header = list(RAW_COLS)
    df = pacsv.read_csv(
        RAW / "fbref_matchlog_summary.csv",
        read_options=pacsv.ReadOptions(column_names=header, skip_rows=1),
        convert_options=pacsv.ConvertOptions(column_types={c: "string" for c in header},
                                              strings_can_be_null=False),
    ).to_pandas().rename(columns=RAW_COLS)
    df = df[df["comp"].isin(TOP5_ANCHOR)].copy()

    # Big-5 men's league within each competition name
    keep = pd.Series(False, index=df.index)
    for comp, anchor in TOP5_ANCHOR.items():
        kept = league_component(df[df["comp"] == comp], anchor) - set(WOMEN_ONLY_CLUBS.get(comp, []))
        assert not set(MUST_DROP.get(comp, [])) & kept, f"Austrian club kept in {comp}"
        keep |= (df["comp"] == comp) & df["squad"].isin(kept)
    df = df[keep].copy()

    df["player_id"] = df["url"].str.extract(r"/players/([^/]+)/")[0]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in STAT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA), errors="coerce")
    df["pos"] = df["pos"].replace("", pd.NA)
    df["_n"] = df[STAT_COLS].notna().sum(axis=1)
    df = (df.sort_values(MATCH_KEY + ["_n"], ascending=[True] * 5 + [False])
            .drop_duplicates(MATCH_KEY).drop(columns=["_n", "url"]))

    misc_keep = ["Date", "Comp", "Squad", "Opponent", "URL", *MISC_COLS]
    misc_names = COMMON_HEAD + ["CrdY", "CrdR", *list(MISC_COLS)[:5], "Int",
                                *list(MISC_COLS)[5:], "Won%", "URL"]
    misc = read_table(RAW / "fbref_matchlog_miscellaneous.csv", misc_names, misc_keep, MISC_COLS)
    df = df.merge(misc, on=MATCH_KEY, how="left", validate="one_to_one")
    for table, cols in EXTRA_TABLES.items():
        names = COMMON_HEAD + [f"_{i}" if c == "_" else c for i, c in enumerate(cols)] + ["URL"]
        keep = ["Date", "Comp", "Squad", "Opponent", "URL"] + [c for c in cols if c != "_"]
        x = read_table(RAW / f"fbref_matchlog_{table}.csv", names, keep, {})
        df = df.merge(x, on=MATCH_KEY, how="left", validate="one_to_one")

    df["season"] = df["date"].dt.year - (df["date"].dt.month < 7)  # season start year
    df["started"] = df["start_raw"].str.startswith("Y")
    # FBref marks the starting captain 'Y*'. Club-seasons without any captain
    # mark do not record captaincy: missing, not 0.
    df["captain"] = (df["start_raw"] == "Y*").astype("boolean")
    observed = df.groupby(["comp", "season", "squad"])["captain"].transform("any")
    df.loc[~observed, "captain"] = pd.NA
    df["pos_group"] = df["pos"].str.split(",").str[0].map(POS_GROUP)
    df = df.reset_index(drop=True)
    df.to_parquet(MATCHES_OUT, index=False)
    print(f"matches: {len(df):,} player-matches, {df['player_id'].nunique():,} players")
    return df


# =====================================================================
# 3. Player-seasons
# =====================================================================
COUNT_STATS = [
    "goals", "assists", "pk_goals", "shots", "shots_on_target", "yellow_cards",
    "red_cards", "touches", "tackles", "interceptions", "blocks", "xg", "npxg",
    "xag", "sca", "gca", "passes_cmp", "passes_att", "prog_passes", "carries",
    "prog_carries", "takeons_att", "takeons_succ",
    *MISC_COLS.values(),
    *[c for cols in EXTRA_TABLES.values() for c in cols if c != "_"],
]
KIDS_COLS = ["player", "player_birth_date", "has_child", "first_child_female",
             "first_child_birth", "first_child_birth_granularity",
             "first_child_confidence", "first_birth_multiple", "n_children",
             "manually_checked", "first_child_source", "source_conflict"]


def mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else pd.NA


def build_seasons(m, kids):
    """Player x season for every player.

    Per-90 rates use only the minutes of matches where the statistic is
    recorded, so missing coverage never counts as zero.
    """
    m = m.copy()
    k = kids.set_index("fbref_id")[KIDS_COLS]
    m["age"] = ((m["date"] - m["player_id"].map(k["player_birth_date"])).dt.days
                / 365.25).round(2)
    m["minutes"] = m["minutes"].fillna(0)
    m["started"] = m["started"].astype(int)
    m["captain_obs"] = m["captain"].notna() & (m["started"] == 1)
    m["captain_n"] = (m["captain"].fillna(False) & m["started"].astype(bool)).astype(int)
    m = pd.concat([m, pd.DataFrame(
        {f"_min_{c}": m["minutes"].where(m[c].notna(), 0) for c in COUNT_STATS})], axis=1)

    g = m.groupby(["player_id", "season"])
    s = g.agg(apps=("date", "size"), starts=("started", "sum"), minutes=("minutes", "sum"),
              captain_starts=("captain_n", "sum"), captain_obs_starts=("captain_obs", "sum"),
              age=("age", "mean"), n_clubs=("squad", "nunique"),
              **{c: (c, "sum") for c in COUNT_STATS},
              **{f"_min_{c}": (f"_min_{c}", "sum") for c in COUNT_STATS})
    # club (and league) with the most minutes in the season; ties broken by name
    top = (m.groupby(["player_id", "season", "comp", "squad"])["minutes"].sum().reset_index()
           .sort_values(["player_id", "season", "minutes", "squad"],
                        ascending=[True, True, False, True])
           .groupby(["player_id", "season"])[["comp", "squad"]].first())
    s = s.join(top).join(g["pos_group"].agg(mode).rename("pos_group"))

    new = {}
    for c in COUNT_STATS:
        mins = s.pop(f"_min_{c}")
        new[f"{c}_p90"] = (s[c] / mins * 90).where(mins > 0)
        new[f"{c}_minutes"] = mins
        s[c] = s[c].where(mins > 0)
    new["captain_share"] = (s["captain_starts"] / s["captain_obs_starts"]).where(
        s["captain_obs_starts"] > 0)
    s = pd.concat([s, pd.DataFrame(new)], axis=1).reset_index()

    pl = k.reindex(s["player_id"].unique())
    pl["pos_group_career"] = m.groupby("player_id")["pos_group"].agg(mode)
    s = s.merge(pl, left_on="player_id", right_index=True)
    b = s["first_child_birth"]
    birth_season = (b.dt.year - (b.dt.month < 7)).astype("Int64")  # seasons run Jul-Jun
    event_time = (s["season"] - birth_season).astype("Int64")
    father = s["has_child"].fillna(False).astype(bool)
    return s.assign(
        event_time=event_time,
        post=(event_time >= 1).astype("Int64"),
        birth_season_flag=(event_time == 0).astype("Int64"),
        age_at_first_birth=(b - s["player_birth_date"]).dt.days / 365.25,
        comp_season=s["comp"] + "_" + s["season"].astype(str),
        # main sample: first child's sex known, birth dated to the month or day
        main_sample=(father & s["first_child_female"].notna()
                     & s["first_child_birth_granularity"].isin(["day", "month"])),
    )


# =====================================================================
# 4. Analysis dataset and sample funnel
# =====================================================================
ANALYSIS_VARS = [
    "player_id", "season", "comp", "comp_season", "squad", "age", "pos_group",
    "pos_group_career", "daughter", "event_time", "post", "birth_season_flag",
    "birth_date_precision", "main_sample", "child_confidence", "manually_checked",
    "child_source", "source_conflict", "first_birth_multiple", "n_children",
    "first_birth_year", "age_at_first_birth", "apps", "starts", "minutes",
    "captain_starts", "captain_obs_starts", "captain_share",
]


def analysis_dataset(s):
    """Fathers with a known first-child sex and a dated first birth.

    Births dated only to the year are kept so that z-scores use all fathers;
    the analysis itself uses the main sample. No names, no exact dates.
    """
    a = s[s["has_child"].fillna(False).astype(bool) & s["first_child_female"].notna()
          & s["first_child_birth_granularity"].isin(["day", "month", "year"])].copy()
    a = a.assign(
        daughter=a["first_child_female"].astype(int),
        birth_date_precision=a["first_child_birth_granularity"],
        child_confidence=a["first_child_confidence"],
        first_birth_year=a["first_child_birth"].dt.year.astype("Int64"),
        age_at_first_birth=a["age_at_first_birth"].round(1),
        age=a["age"].round(1),
        main_sample=a["main_sample"].astype(int),
        manually_checked=a["manually_checked"].astype(bool).astype(int),
        child_source=a["first_child_source"],
        source_conflict=a["source_conflict"].astype(bool).astype(int),
        first_birth_multiple=a["first_birth_multiple"].astype(bool).astype(int),
    )
    stat_cols = [f"{c}_{x}" for c in COUNT_STATS for x in ("p90", "minutes")]
    return a[ANALYSIS_VARS + stat_cols].sort_values(["player_id", "season"])


def drop_singletons(d, fes=("player_id", "club_season")):
    """Repeatedly drop rows alone in a fixed-effect group, as the regression does."""
    while True:
        keep = pd.Series(True, index=d.index)
        for c in fes:
            keep &= d.groupby(c)[c].transform("size") > 1
        if keep.all():
            return d
        d = d[keep]


def sample_funnel(m, kids, a):
    """From every player in Big-5 league matches to the estimation sample."""
    m = m.loc[m["season"] >= FULL_SAMPLE_START, ["player_id", "season", "minutes"]]
    last = int(m["season"].max())
    ps = m.groupby(["player_id", "season"]).agg(matches=("minutes", "size")).reset_index()
    players = pd.Index(ps["player_id"].unique())
    k = kids.set_index("fbref_id").reindex(players)
    father = k["has_child"].fillna(False).astype(bool)
    clear = (father & k["first_child_female"].notna()
             & k["first_child_birth_granularity"].isin(["day", "month"]))
    idx = a[(a["main_sample"] == 1) & (a["season"] >= FULL_SAMPLE_START)
            & (a["minutes"] >= MIN_MINUTES)]
    est = drop_singletons(idx.assign(club_season=idx["squad"] + "_" + idx["season"].astype(str)))
    both = est.groupby("player_id")["event_time"].agg(lambda x: (x < 0).any() & (x > 0).any())
    daughter = a.drop_duplicates("player_id").set_index("player_id")["daughter"]

    # first four rows: all seasons in the window; below: seasons used in estimation
    used = ps.merge(idx[["player_id", "season"]], on=["player_id", "season"])
    used_est = ps.merge(est[["player_id", "season"]], on=["player_id", "season"])
    w = f"{FULL_SAMPLE_START}--{(FULL_SAMPLE_START + 1) % 100:02d}"
    w_last = f"{last}--{(last + 1) % 100:02d}"
    steps = [
        ("All Big-5 league players", players, ps),
        ("Searched in a kids source", players[k["has_child"].notna().values], ps),
        ("Fathers (child found)", players[father.values], ps),
        ("First child: sex, birth month known", players[clear.values], ps),
        (f"Seasons with >= {MIN_MINUTES} minutes",
         players.intersection(idx["player_id"].unique()), used),
        ("Estimation sample", players.intersection(est["player_id"].unique()), used_est),
        ("Seen before and after the birth", both.index[both], used_est),
    ]
    rows = []
    for i, (name, ids, obs) in enumerate(steps):
        o = obs[obs["player_id"].isin(ids)]
        dau = daughter.reindex(ids)
        rows.append((name, len(ids), len(o), int(o["matches"].sum()),
                     f"{100 * dau.mean():.1f}" if i >= 2 else "--"))
    counts = ["Players", "Player-seasons", "Player-matches"]
    tab = pd.DataFrame(rows, columns=["", *counts, "% first daughter"])
    note = (f"Big-5 league matches {w.replace('--', '-')} to {w_last.replace('--', '-')}; "
            "earlier seasons are left out because the match logs hold full squads only "
            "from 2016-17. Player-seasons (the unit of observation) and player-matches "
            "count all of a player's seasons in the first four rows and only seasons with "
            f">= {MIN_MINUTES} minutes below. The estimation sample drops player-seasons "
            "alone in their player or club x season group. % first daughter: among fathers "
            "whose first child's sex is known.")
    md = tab.assign(**{c: tab[c].map("{:,}".format) for c in counts})
    (TABLES / "sample_funnel.md").write_text(
        "## Sample funnel\n\n" + md.set_index("").to_markdown(disable_numparse=True)
        + f"\n\n*{note}*\n", encoding="utf-8")

    body = []
    for i, (name, n, n_ps, pm, dau) in enumerate(rows):
        lab = name.replace(">=", r"$\geq$")
        body.append(("\\quad " if i >= 4 else "") + f"{lab} & {n:,} & {n_ps:,} & {pm:,} & {dau} \\\\"
                    + ("\n\\midrule" if i == 3 else ""))
    tex = rf"""% Generated by code/data_processing/process_data.py. Needs \usepackage{{booktabs}}.
\begin{{table}}[htbp]
\centering
\caption{{Sample, Big-5 league matches {w} to {w_last}}}
\label{{tab:sample_funnel}}
\small
\begin{{tabular}}{{lrrrr}}
\toprule
 &  & Player- & Player- & \% first \\
 & Players & seasons & matches & daughter \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\par\medskip
\begin{{minipage}}{{\linewidth}}\footnotesize
\textit{{Notes:}} Seasons before {w} are left out because the match logs hold full
squads only from 2016--17. Birth month known: the first birth is dated to the month
or day. Player-seasons are the unit of observation. Player-seasons and
player-matches count all of a player's seasons in the first four rows and only
seasons with $\geq$ {MIN_MINUTES} minutes below. The estimation sample
drops player-seasons that are alone in their player or club $\times$ season group.
\% first daughter is among fathers whose first child's sex is known.
\end{{minipage}}
\end{{table}}
"""
    (LATEX / "sample_funnel.tex").write_text(tex, encoding="utf-8")
    print(tab.to_string(index=False))


def main():
    for p in (PROCESSED, TABLES, LATEX):
        p.mkdir(parents=True, exist_ok=True)
    kids = build_kids()
    matches = build_matches()
    seasons = build_seasons(matches, kids)
    seasons.to_parquet(SEASON_OUT, index=False)
    a = analysis_dataset(seasons)
    a.to_csv(ANALYSIS_OUT, index=False, encoding="utf-8")
    print(f"analysis dataset: {len(a):,} father-seasons, {a['player_id'].nunique():,} fathers")
    sample_funnel(matches, kids, a)


if __name__ == "__main__":
    main()
