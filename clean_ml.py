"""Clean the RLS Foundation survey export into an ML-ready dataset.

Input : RLS_National_Survey_2026-08-24.csv   (raw Qualtrics export, never edited)
Output: derived/ml_ready.csv                 (one row per analyzed respondent)
        derived/cleaning_log.txt             (row counts at every step)

Run:  ~/.venvs/rls/bin/python clean_ml.py

The scoring rules follow ../analysis/src/prep.py, which was validated for the
severity analysis. This file re-implements them here (rather than importing) so
the ML folder stands on its own, and then cross-checks its result against
../analysis/derived/analytic.csv so the two can never silently disagree.

WHAT CLEANING DOES, IN ORDER
----------------------------
 1. Reading the file
    - Keep only response rows (ResponseId starts with "R_"), which drops the
      question-text header row (and the importId row, if the export has one).
    - Read as latin-1 (the file has a stray non-UTF-8 byte, 0xa0).
    - Strip trailing / non-breaking spaces from column names ("Q20 " -> "Q20").

 2. Removing rows
    - Drop the 28 Qualtrics "preview" responses (DistributionChannel =
      "preview"). These are test submissions made while building the survey.
      NEW relative to analysis/: one of them (22 seconds long) had been counted
      among the 396 analyzed respondents.
    - Drop the 1 internal test entry (age "dd", zip "ddddd", gender "prefer not
      to say", every item answered 1, so IRLS total 40).
    - Keep only respondents who consented (Q58 = 1).
    - Keep only complete cases: all 10 IRLS items + all 14 interest items +
      all 14 willingness items answered. Nothing is imputed.
    - Drop IRLS total = 0 (no RLS symptoms in the past week).
    - "Finished" is deliberately NOT a criterion: a few people answered every
      needed item without pressing submit.

 3. Recoding values
    - IRLS items Q9-Q18: score = 5 - code. Qualtrics numbers the choices in
      display order and the survey shows the most severe option first, so code
      1 is the WORST answer. Getting this backwards flips every result while
      still looking like valid 0-4 data; check_irls_direction() guards it.
    - IRLS total (0-40) and the standard severity bands (mild 1-10,
      moderate 11-20, severe 21-30, very severe 31-40).
    - Interest (Q20-Q33) and willingness (Q62-Q75) kept as 1-4
      (1 = extremely unlikely ... 4 = extremely likely) and renamed by modality.
    - Age: the one non-numeric entry ("dd") becomes missing.
    - Multi-select questions (race Q35, time of day Q5) are split into one
      0/1 column per option, e.g. "1,3" -> race_1 = 1, race_3 = 1.
    - Single-choice demographics (living arrangement, gender, education,
      employment) become one 0/1 column per answer code. The CSV export holds
      only numeric codes; the text labels must come from the Qualtrics survey
      itself, so columns are named by code (gender_1, gender_2, ...).

 4. Flags (kept as columns, rows NOT removed -- a judgment call for the team)
    - possible_repeat: 14 pairs of analyzed respondents share an IP address,
      13 of them with identical age and gender. They may be the same person
      answering twice, or two people in one household. None share an identical
      answer pattern. For ML, keep each pair in the same train/test fold
      (repeat_group gives the pair an ID) or drop one of each pair.
    - straightliner: gave the same answer to all 28 interest/willingness items
      (8 respondents: 6 "extremely likely" to everything, 1 all-3, 1 all-1).
      This may be careless answering, or genuine openness to any treatment.

 5. Removing identifying information
    - IP address, latitude/longitude, zip code (Q38), dates, and the free-text
      comment (Q60) are dropped. IP is used only to build possible_repeat and
      is never written out.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "RLS_National_Survey_2026-08-24.csv"
OUT = HERE / "derived"
REFERENCE = HERE.parent / "analysis" / "derived" / "analytic.csv"

IRLS_ITEMS = [f"Q{n}" for n in range(9, 19)]

# rank (least -> most invasive), label, interest item, willingness item
MODALITIES = [
    (1, "lifestyle", "Q20", "Q62"),
    (2, "oral_iron", "Q21", "Q63"),
    (3, "otc_supplements", "Q22", "Q64"),
    (4, "short_term_rx", "Q23", "Q65"),
    (5, "long_term_rx", "Q24", "Q66"),
    (6, "iv_iron", "Q25", "Q67"),
    (7, "opioids_long_term", "Q26", "Q68"),
    (8, "noninvasive_procedure", "Q27", "Q69"),
    (9, "wearable_device", "Q28", "Q70"),
    (10, "repeated_clinic_procedures", "Q29", "Q71"),
    (11, "minimally_invasive_implant", "Q30", "Q72"),
    (12, "scs_trial", "Q31", "Q73"),
    (13, "scs_permanent", "Q32", "Q74"),
    (14, "dbs", "Q33", "Q75"),
]

# RLS screening questions, kept as answer codes (one-hot below).
SCREENING = {"Q1": "screen_q1", "Q2": "screen_q2", "Q3": "screen_q3",
             "Q4": "screen_q4", "Q6": "screen_q6", "Q7": "screen_q7"}

SINGLE_CHOICE = {"Q36": "living", "Q37": "gender", "Q39": "education",
                 "Q41": "employment"}
MULTI_CHOICE = {"Q35": "race", "Q5": "time_of_day"}

DROPPED_IDENTIFYING = ["IPAddress", "LocationLatitude", "LocationLongitude",
                       "Q38", "Q60", "StartDate", "EndDate", "RecordedDate"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW, header=0, encoding="latin-1", dtype=str)
    df.columns = [c.replace("\xa0", " ").strip() for c in df.columns]
    df = df[df["ResponseId"].str.startswith("R_", na=False)].reset_index(drop=True)
    return df


def num(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce")


def require_codes(block: pd.DataFrame, lo: int, hi: int, name: str) -> None:
    vals = block.stack().dropna()
    bad = vals[~vals.between(lo, hi)]
    if len(bad):
        raise ValueError(f"{name}: codes outside {lo}-{hi}: {sorted(set(bad))}")


def check_irls_direction(irls: pd.DataFrame) -> None:
    """Item 7 (Q15) = 0 means 'never had symptoms this week'; such a person
    cannot score above 0 on discomfort (Q9), relief (Q11) or overall (Q14).
    Only the correct scoring direction satisfies this (inverted: 278 conflicts)."""
    never = irls["Q15"].eq(0)
    bad = never & (irls["Q9"].gt(0) | irls["Q11"].gt(0) | irls["Q14"].gt(0))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} IRLS contradictions -- scoring direction is inverted")


def band(total: float):
    if pd.isna(total):
        return None
    if total == 0:
        return "none"
    if total <= 10:
        return "mild"
    if total <= 20:
        return "moderate"
    if total <= 30:
        return "severe"
    return "very severe"


def one_hot_single(series: pd.Series, prefix: str) -> pd.DataFrame:
    codes = sorted(series.dropna().unique(), key=int)
    out = pd.DataFrame({f"{prefix}_{c}": series.eq(c).astype(int) for c in codes},
                       index=series.index)
    # A missing answer stays missing, rather than reading as "none of these".
    out[series.isna()] = pd.NA
    return out


def one_hot_multi(series: pd.Series, prefix: str) -> pd.DataFrame:
    split = series.str.split(",")
    codes = sorted({c.strip() for lst in split.dropna() for c in lst}, key=int)
    out = pd.DataFrame(
        {f"{prefix}_{c}": split.map(lambda l, c=c: pd.NA if not isinstance(l, list)
                                    else int(c in [x.strip() for x in l]))
         for c in codes},
        index=series.index,
    )
    return out


def main() -> None:
    log = []

    def step(label: str, n: int) -> None:
        log.append(f"{label:52s} {n:5d}")

    df = load_raw()
    step("rows in raw export", len(df))

    # --- 2. remove rows ------------------------------------------------------
    preview = df["DistributionChannel"].eq("preview")
    step("  minus Qualtrics preview (test) responses", -int(preview.sum()))

    consented = pd.to_numeric(df["Q58"], errors="coerce").eq(1)

    # --- 3. recode -----------------------------------------------------------
    irls = num(df, IRLS_ITEMS)
    require_codes(irls, 1, 5, "IRLS")
    irls = 5 - irls
    check_irls_direction(irls)
    irls_complete = irls.notna().all(axis=1)
    irls_total = irls.sum(axis=1).where(irls_complete)

    interest = num(df, [m[2] for m in MODALITIES])
    willing = num(df, [m[3] for m in MODALITIES])
    require_codes(interest, 1, 4, "interest")
    require_codes(willing, 1, 4, "willingness")
    complete = irls_complete & interest.notna().all(axis=1) & willing.notna().all(axis=1)

    keep = ~preview
    keep &= consented
    step("after consent (Q58 = yes)", int(keep.sum()))
    keep &= complete
    step("after complete case (IRLS + interest + willingness)", int(keep.sum()))
    test_entry = df["Q34"].eq("dd") & df["Q38"].eq("ddddd")
    keep &= ~test_entry
    step("after excluding internal test entry", int(keep.sum()))
    keep &= irls_total.gt(0)
    step("after excluding IRLS total = 0  -> ANALYZED", int(keep.sum()))

    out = pd.DataFrame(index=df.index)
    out["response_id"] = df["ResponseId"]
    for item in IRLS_ITEMS:
        out[f"irls_{item}"] = irls[item]
    out["irls_total"] = irls_total
    out["severity_band"] = irls_total.map(band)
    out["severity_higher"] = irls_total.gt(20).astype(int)  # severe + very severe
    for _, label, i_item, w_item in MODALITIES:
        out[f"interest_{label}"] = interest[i_item]
    for _, label, i_item, w_item in MODALITIES:
        out[f"willing_{label}"] = willing[w_item]

    out["age"] = pd.to_numeric(df["Q34"], errors="coerce")
    blocks = [out]
    for src, name in SCREENING.items():
        blocks.append(one_hot_single(df[src], name))
    for src, name in SINGLE_CHOICE.items():
        blocks.append(one_hot_single(df[src], name))
    for src, name in MULTI_CHOICE.items():
        blocks.append(one_hot_multi(df[src], name))
    out = pd.concat(blocks, axis=1)

    # --- 4. flags (computed among analyzed rows only) ------------------------
    ip = df["IPAddress"].where(keep)
    shared = ip.notna() & ip.duplicated(keep=False)
    out["possible_repeat"] = shared.astype(int)
    group_ids = {v: i + 1 for i, v in enumerate(ip[shared].unique())}
    out["repeat_group"] = ip.where(shared).map(group_ids).astype("Int64")

    answers = out[[c for c in out.columns if c.startswith(("interest_", "willing_"))]]
    out["straightliner"] = answers.nunique(axis=1).eq(1).astype(int)

    out = out[keep].reset_index(drop=True)

    # --- 5. identifying information never reaches the output ----------------
    raw_identifying = set()
    for col in ["IPAddress", "LocationLatitude", "LocationLongitude", "Q38"]:
        raw_identifying |= set(df[col].dropna().astype(str).str.strip()) - {""}
    for col in out.columns:
        overlap = set(out[col].dropna().astype(str)) & raw_identifying
        if len(overlap) > 5:
            raise ValueError(f"column {col} carries identifying values")

    verify(out)

    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "ml_ready.csv", index=False)

    log += ["",
            f"severity bands: {out['severity_band'].value_counts().to_dict()}",
            f"possible_repeat rows: {int(out['possible_repeat'].sum())} "
            f"({out['repeat_group'].nunique()} pairs)",
            f"straightliners: {int(out['straightliner'].sum())}",
            f"age missing: {int(out['age'].isna().sum())}",
            f"columns: {out.shape[1]}",
            f"dropped identifying columns: {', '.join(DROPPED_IDENTIFYING)}"]
    (OUT / "cleaning_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nwrote {OUT / 'ml_ready.csv'}  ({len(out)} rows x {out.shape[1]} cols)")


def verify(out: pd.DataFrame) -> None:
    """Fail loudly if the cleaned data is not what it should be."""
    irls_cols = [f"irls_Q{n}" for n in range(9, 19)]
    assert out["response_id"].is_unique
    assert out[irls_cols].stack().between(0, 4).all()
    assert (out[irls_cols].sum(axis=1) == out["irls_total"]).all()
    assert out["irls_total"].between(1, 40).all()
    likert = out[[c for c in out.columns if c.startswith(("interest_", "willing_"))]]
    assert likert.notna().all().all() and likert.stack().between(1, 4).all()

    # Expected counts: the 396 from analysis/, minus the 1 preview and the 1 test entry (both very severe).
    assert len(out) == 394, len(out)
    expected = {"mild": 21, "moderate": 102, "severe": 197, "very severe": 74}
    got = out["severity_band"].value_counts().to_dict()
    assert got == expected, got

    # Sanity of direction: interest/willingness should fall as invasiveness rises.
    assert out["willing_lifestyle"].mean() > out["willing_dbs"].mean()

    # Cross-check every shared value against the validated analytic file.
    if REFERENCE.exists():
        ref = pd.read_csv(REFERENCE)
        ref = ref[ref["in_analysis"]].set_index("response_id")
        assert set(out["response_id"]) <= set(ref.index)
        assert len(set(ref.index) - set(out["response_id"])) == 2  # the preview and the test entry
        mine = out.set_index("response_id")
        shared_cols = [c for c in mine.columns if c in ref.columns and c != "severity_band"]
        diff = (mine[shared_cols] - ref.loc[mine.index, shared_cols]).abs().max().max()
        assert diff == 0, f"disagrees with analysis/derived/analytic.csv by {diff}"
    print("verification: all checks passed\n")


if __name__ == "__main__":
    main()
