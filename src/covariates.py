"""Extra subject covariates for the 3-class fusion model and continuum analyses (PLAN.md 0.7).

Writes data/labels/<cohort>_covariates.csv (git-ignored, subject level):
  key, apoe4 (number of e4 alleles 0/1/2), educ (years), cdrsb (CDR sum of boxes, nearest visit)

APOE and education are fusion inputs. CDR-SB is NEVER a model input (it defines labels); it is used only to
validate the continuum score (N2). Labels in <cohort>_labels.csv are not touched.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from labels_v2 import nearest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "labels"


def e4(g) -> float:
    s = str(g)
    return float(s.count("4")) if any(ch.isdigit() for ch in s) else np.nan


def adni() -> pd.DataFrame:
    import pyreadr
    R = lambda n: list(pyreadr.read_r(str(ROOT / "adni/tables/rda/ADNIMERGE2/data" / f"{n}.rda")).values())[0]
    sel = pd.read_csv(ROOT / "adni/selection/selected_images.csv", parse_dates=["image_date"])
    df = pd.DataFrame({"key": "I" + sel["image_id"].astype(str), "subject": sel["subject_id"],
                       "t": sel["image_date"].map(pd.Timestamp.toordinal)})
    ap = R("APOERES").rename(columns={"PTID": "subject"})
    ap["apoe4"] = ap["GENOTYPE"].map(e4)
    df = df.merge(ap.dropna(subset=["apoe4"]).groupby("subject")["apoe4"].first(), on="subject", how="left")
    demo = R("PTDEMOG").rename(columns={"PTID": "subject"})
    demo["educ"] = pd.to_numeric(demo["PTEDUCAT"], errors="coerce").where(lambda x: x > 0)
    df = df.merge(demo.dropna(subset=["educ"]).groupby("subject")["educ"].first(), on="subject", how="left")
    cdr = R("CDR").rename(columns={"PTID": "subject"})
    cdr["t"] = pd.to_datetime(cdr["VISDATE"], errors="coerce").map(lambda x: x.toordinal() if pd.notna(x) else np.nan)
    cdr["cdrsb"] = pd.to_numeric(cdr["CDRSB"], errors="coerce").where(lambda x: x >= 0)
    df = nearest(df, cdr.dropna(subset=["cdrsb"]), "subject", "t", "t", ["cdrsb"], 180)
    return df[["key", "apoe4", "educ", "cdrsb"]]


def oasis() -> pd.DataFrame:
    base = ROOT / "oasis3_clinical" / "OASIS3_data_files"
    f = lambda p: glob.glob(str(base / p / "**" / "*.csv"), recursive=True)[0]
    lab = pd.read_csv(OUT / "oasis3_labels.csv")[["key", "subject"]]
    lab["day"] = lab["key"].str.extract(r"_d(\d+)$")[0].astype(float)
    demo = pd.read_csv(f("demo")).rename(columns={"OASISID": "subject"})
    demo["apoe4"] = demo["APOE"].map(e4)
    demo["educ"] = pd.to_numeric(demo["EDUC"], errors="coerce")
    df = lab.merge(demo[["subject", "apoe4", "educ"]], on="subject", how="left")
    b4 = pd.read_csv(f("UDSb4")).rename(columns={"OASISID": "subject"})
    b4["cdrsb"] = pd.to_numeric(b4["CDRSUM"], errors="coerce")
    df = nearest(df, b4.dropna(subset=["cdrsb"]), "subject", "day", "days_to_visit", ["cdrsb"], 365)
    return df[["key", "apoe4", "educ", "cdrsb"]]


def main() -> None:
    for name, fn in (("adni", adni), ("oasis3", oasis)):
        d = fn()
        d.to_csv(OUT / f"{name}_covariates.csv", index=False)
        cov = {c: f"{d[c].notna().mean():.0%}" for c in ("apoe4", "educ", "cdrsb")}
        print(name, len(d), "coverage", cov)


if __name__ == "__main__":
    main()
