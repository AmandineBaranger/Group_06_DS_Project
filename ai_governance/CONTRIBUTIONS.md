# Contributions & Module Ownership (Group 06)

Project: Predicting 30-day hospital readmission of diabetic patients (UCI Diabetes 130-US Hospitals, 1999-2008)

Team: Amandine, Felicia, Ambre (3 students)

We split the pipeline in 4 modules. As we are 3, Ambre owns 2 modules (she did the biggest part of notebook 03). Each module has one owner who wrote the code, ran it and can explain every line during the oral. The others reviewed it (mostly by re-running the notebook and checking the numbers) but the owner is responsible for it.

## Ownership matrix

| Module | Owner | Files / sections | What was done |
| :--- | :--- | :--- | :--- |
| 1. Data cleaning, EDA & patient split | Amandine | `notebooks/01_eda_cleaning_preprocessing.ipynb`, `src/preprocessing.py` | Loading of the raw CSV (`?` = missing, `None` kept as text), missing values decisions (drop `weight` and `payer_code`), invalid gender rows, exclusion of death / hospice discharge codes, binary target (`<30` = 1), ICD-9 grouping, age midpoint, medication counts, unfitted `ColumnTransformer`, train/test split with `StratifiedGroupKFold` by `patient_nbr`, EDA on the training set only |
| 2. Baselines & first model comparison | Felicia | `notebooks/02_baseline.ipynb`, first version of notebook 03 (`03_model_development.ipynb`), Part I sections 1 to 4 of `03_model_development-bis.ipynb` | Dummy / logistic regression / balanced logistic regression / shallow tree on 5 patient-grouped folds, choice of AP (PR-AUC) as main metric, test evaluation of the baseline, coefficients, literature reference. Then the evaluation setup of notebook 03 (folds, scoring, `evaluate_cv`) and the screening of the 8 standard models with default hyperparameters |
| 3. Feature engineering, tuning & threshold (Standard AutoML) | Ambre | `03_model_development-bis.ipynb`, Part I sections 5 to 9 | Feature creation (pairwise products) and selection (SelectKBest, L1 SVM) inside the pipeline, RandomizedSearchCV on the finalists (30 draws, PR-AUC), re-evaluation on a new CV split (seed + 1), F1-threshold tuning on out-of-fold scores |
| 4. Advanced models & final evaluation | Ambre | `03_model_development-bis.ipynb` Part II | Soft voting, stacking with patient-grouped inner folds (`PatientGroupKFold`), `BalancedMLP` (oversampling inside `fit`, early stopping on PR-AUC), overfitting analysis, single run on the test set, ROC / PR curves, permutation importance |

Shared work (not a module): the report `report/Report_Group_06.pdf` and the `ai_governance/` files. Each person wrote the part about his/her module and logged his/her own prompts and AI errors, Amandine put the 3 governance files together.

## Timeline (from the git history)

- 27/11: dataset added in `data/raw`, notebook 01 + `src/preprocessing.py` merged, first version of notebook 02 (baselines)
- 29/11: notebook 02 updated to load the `train.csv` / `test.csv` saved by notebook 01 (same split everywhere)
- 04/12: notebooks 01, 02 and first notebook 03 updated, merge conflicts solved
- 07/12: notebook 03-bis created (pipeline refitted in each fold, feature engineering section)
- 08/12 - 09/12: notebook 03-bis completed and run until the end (Part II, test set, feature importance)

## Shared rules we agreed on (so the modules fit together)

- One split only, done in notebook 01 and saved to `data/processed/`. Notebooks 02 and 03 never re-split the data.
- `patient_nbr` is never a feature, it is only used as `groups` for the folds.
- Every model goes through `make_pipeline` (preprocessor + model) so imputation / scaling / encoding are learned inside each fold.
- The test set is used once, at the end of notebook 03. Model choice, hyperparameters and threshold are chosen on the training set only.
- Main metric: PR-AUC (average precision), because only 11.4 % of the stays are positive.
