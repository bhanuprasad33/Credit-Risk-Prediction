# Credit Risk Prediction

Independent educational implementation of applicant default prediction and risk ranking, inspired by the [2018 American Express challenge description](https://github.com/sudhanshusks/Data_Analyze-American_Express-). No original repository code or datasets are copied. This starter implementation was generated with AI assistance; review and extend it before representing your contributions.

## Run locally

```sh
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

The training script generates reproducible synthetic data, compares models on a validation split, evaluates the selected model on a separate test split, and exports risk rankings. Synthetic performance does not establish real-world predictive validity. Not suitable for lending decisions. The default threshold of 0.5 is illustrative only.

## Outputs

- data/synthetic.csv
- reports/validation.csv and test.csv
- reports/risk_ranking.csv
- models/model.joblib

## Next steps

Review feature assumptions, calibration, fairness, threshold selection and validation on an appropriately licensed real dataset.
