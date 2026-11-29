# Dataset

The included `synthetic_diabetes_dataset_10000-v2.csv` is the default dataset.
`trainer.py` uses `Diagnosis` as its binary label. Pass `--csv` and `--target`
to select another CSV and label. Input columns must be numeric and the label
must contain only `0` and `1`. Missing feature values are filled using means
calculated from the training partition only.
