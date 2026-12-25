"""
Create data/phishing.csv from the UCI Phishing Websites dataset (id 327, CC BY 4.0).

Option A (needs internet):
    pip install ucimlrepo
    python download_data.py

Option B (manual download):
    Download "Training Dataset.arff" from
    https://archive.ics.uci.edu/dataset/327/phishing+websites
    then run:
    python download_data.py --arff "Training Dataset.arff"
"""

import argparse
import os

import pandas as pd


def from_uci() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=327)
    return pd.concat([ds.data.features, ds.data.targets], axis=1)


def from_arff(path: str) -> pd.DataFrame:
    from scipy.io import arff

    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    for col in df.columns:
        df[col] = df[col].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        df[col] = pd.to_numeric(df[col])
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arff", help="path to a manually downloaded ARFF file")
    parser.add_argument("--out", default="data/phishing.csv")
    args = parser.parse_args()

    df = from_arff(args.arff) if args.arff else from_uci()

    target = df.columns[-1]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Saved {args.out}: {df.shape[0]} rows, {df.shape[1] - 1} features + label '{target}'")
    print("Label counts:")
    print(df[target].value_counts().to_string())
    print("\nExpected from UCI: 11055 rows, 30 features, no missing values.")
    print("Next: python phishing.py")
    if target != "Result":
        print(f"NOTE: the label column is '{target}'. Run: python phishing.py --target {target}")


if __name__ == "__main__":
    main()
