# Dataset instructions

## Preferred source

Use the exact dataset and any preprocessing details if the paper authors provide them. The article's data availability statement says its data are available from the corresponding authors upon reasonable request. Record the date and any provenance information received.

## Candidate public alternative

If the authors do not provide the data in time, the planned alternative is the [Crop Recommendation Dataset on Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). This is not yet verified as identical to the dataset used in the paper.

Download the CSV and place it at:

```text
data/raw/Crop_recommendation.csv
```

Keep the downloaded source file unchanged. Before training, audit its columns, row and class counts, missing values, duplicates, numeric ranges, and license. Record the download date and SHA-256 hash in the audit output. Do not generate or modify NPK values unless the authors' procedure becomes available and can be reproduced.

Raw and processed data are excluded from Git by the root `.gitignore`. Do not commit data until redistribution permissions are clear.
