# Data

The dataset is not stored in this repository. Create `data/phishing.csv` with one of these two options.

## Option A: automatic

```bash
pip install ucimlrepo
python download_data.py
```

## Option B: manual

1. Open https://archive.ics.uci.edu/dataset/327/phishing+websites
2. Download `Training Dataset.arff`.
3. Run `python download_data.py --arff "Training Dataset.arff"`.

## About the dataset

| | |
|---|---|
| Name | Phishing Websites |
| Source | UCI Machine Learning Repository, dataset id 327 |
| Creators | Rami Mohammad, Lee McCluskey |
| Donated | 25 March 2015 |
| Size | 11,055 instances, 30 features (integer valued), no missing values |
| Collected from | PhishTank archive, MillerSmiles archive, Google search operators |
| Label | `-1` = phishing, `1` = legitimate |
| License | CC BY 4.0 (credit the creators when you reuse the data) |
| DOI | https://doi.org/10.24432/C51W2X |

The UCI page also has a "Phishing Websites Features" document that explains what each of the 30 features means.

**Please cite:** Mohammad, R. & McCluskey, L. (2012). *Phishing Websites* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X

If your CSV uses another label column or value, run `python phishing.py --target <column> --phishing-value <value>`.
