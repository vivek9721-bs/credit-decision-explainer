"""Stage 1: build a modelling table from the Home Credit data.

Inputs (data/raw/): application_train.csv (307,511 loan applications, one row each, with
TARGET = 1 if the borrower later had payment difficulties) and bureau.csv (the applicants'
loans at other lenders, as reported by the credit bureau).

Design choices:
* Only features a lender could explain to a customer and the customer could act on.
* Protected / sensitive attributes are NOT model inputs: gender, age, marital status,
  children, education, region rating, social-circle defaults. Gender and age are kept
  aside only to *audit* the model for bias afterwards.
* "Thin-file" = no record at all in the credit bureau, i.e. a first-time borrower.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "model_table.parquet"

# feature name -> (plain-English label shown to customers, short description)
FEATURES = {
    "bureau_score":        ("Credit bureau score", "average of the external credit bureau scores (0 to 1, higher is better)"),
    "emi_to_income":       ("EMI burden", "this loan's monthly instalment as a share of monthly income"),
    "credit_to_income":    ("Loan size vs income", "loan amount divided by annual income"),
    "loan_to_value":       ("Loan-to-value", "loan amount divided by the price of the goods being financed"),
    "employment_years":    ("Employment tenure", "years in current employment"),
    "id_years":            ("Identity document age", "years since the ID document was last changed"),
    "phone_years":         ("Phone number tenure", "years since the phone number was last changed"),
    "income_type":         ("Income source", "salaried, business, pensioner, etc."),
    "owns_property":       ("Property ownership", "whether the applicant owns property"),
    "owns_car":            ("Vehicle ownership", "whether the applicant owns a car"),
    "bureau_loans":        ("Number of past loans", "loans ever reported to the credit bureau"),
    "bureau_active":       ("Active loans elsewhere", "currently open loans at other lenders"),
    "bureau_overdue_amt":  ("Overdue amount elsewhere", "total amount currently overdue at other lenders"),
    "bureau_max_dpd":      ("Worst current delay elsewhere", "most days overdue on any current loan elsewhere"),
    "bureau_debt_ratio":   ("Utilisation of other loans", "outstanding debt divided by total credit at other lenders"),
    "recent_enquiries":    ("Recent credit enquiries", "credit applications in the last year"),
}
AUDIT_COLS = ["gender", "age_years"]


def build() -> pd.DataFrame:
    app = pd.read_csv(RAW / "application_train.csv")
    bureau = pd.read_csv(RAW / "bureau.csv",
                         usecols=["SK_ID_CURR", "CREDIT_ACTIVE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                                  "AMT_CREDIT_SUM_OVERDUE", "CREDIT_DAY_OVERDUE"])

    b = bureau.assign(active=(bureau["CREDIT_ACTIVE"] == "Active").astype(int)).groupby("SK_ID_CURR").agg(
        bureau_loans=("CREDIT_ACTIVE", "size"),
        bureau_active=("active", "sum"),
        bureau_overdue_amt=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        bureau_max_dpd=("CREDIT_DAY_OVERDUE", "max"),
        credit_sum=("AMT_CREDIT_SUM", "sum"),
        debt_sum=("AMT_CREDIT_SUM_DEBT", "sum"),
    )
    b["bureau_debt_ratio"] = (b["debt_sum"] / b["credit_sum"].replace(0, np.nan)).clip(0, 2)

    df = pd.DataFrame({"id": app["SK_ID_CURR"], "target": app["TARGET"]})
    ext = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["bureau_score"] = ext.mean(axis=1)
    df["emi_to_income"] = app["AMT_ANNUITY"] / (app["AMT_INCOME_TOTAL"] / 12)
    df["credit_to_income"] = app["AMT_CREDIT"] / app["AMT_INCOME_TOTAL"]
    df["loan_to_value"] = app["AMT_CREDIT"] / app["AMT_GOODS_PRICE"]
    emp = app["DAYS_EMPLOYED"].where(app["DAYS_EMPLOYED"] != 365243)   # 365243 is the dataset's code for "not employed"
    df["employment_years"] = -emp / 365.25
    df["id_years"] = -app["DAYS_ID_PUBLISH"] / 365.25
    df["phone_years"] = -app["DAYS_LAST_PHONE_CHANGE"] / 365.25
    df["income_type"] = app["NAME_INCOME_TYPE"].replace(
        {"Commercial associate": "Business", "State servant": "Government", "Unemployed": "Other",
         "Student": "Other", "Businessman": "Business", "Maternity leave": "Other"})
    df["owns_property"] = app["FLAG_OWN_REALTY"].map({"Y": "Yes", "N": "No"})
    df["owns_car"] = app["FLAG_OWN_CAR"].map({"Y": "Yes", "N": "No"})
    df["recent_enquiries"] = app["AMT_REQ_CREDIT_BUREAU_YEAR"]

    df = df.merge(b[["bureau_loans", "bureau_active", "bureau_overdue_amt", "bureau_max_dpd", "bureau_debt_ratio"]],
                  left_on="id", right_index=True, how="left")
    df["thin_file"] = df["bureau_loans"].isna()
    df[["bureau_loans", "bureau_active"]] = df[["bureau_loans", "bureau_active"]].fillna(0)

    # audit-only columns (never model inputs)
    df["gender"] = app["CODE_GENDER"].replace({"XNA": np.nan})
    df["age_years"] = -app["DAYS_BIRTH"] / 365.25
    df["income"] = app["AMT_INCOME_TOTAL"]
    df["loan_amount"] = app["AMT_CREDIT"]

    # 60 / 20 / 20 split, stratified so every split has the same default rate
    train, rest = train_test_split(df, test_size=0.4, stratify=df["target"], random_state=42)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest["target"], random_state=42)
    df["split"] = "train"
    df.loc[valid.index, "split"] = "valid"
    df.loc[test.index, "split"] = "test"
    return df


if __name__ == "__main__":
    df = build()
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} applications, default rate {df['target'].mean():.2%}, thin-file {df['thin_file'].mean():.1%}")
    print(df.groupby("split")["target"].agg(["size", "mean"]))
