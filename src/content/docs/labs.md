---
title: Hands-on Labs
---

Work in pairs. Before each experiment, predict what you expect to see. One person types while the other checks the inputs, the split, and the output. Switch roles after the first checkpoint. End by showing one result and using it to defend one decision. With only 10 minutes, do the **First 5 min** task and explain the result to your partner. The suggested times cover the full activity after setup. Extensions are optional.

| Lab | Course chapter | Main dataset | Time | What to show |
|---|---|---|---:|---|
| 0. Start the notebook | [Course Roadmap & Learning Objectives][ch0] | Titanic | 15 min | A running notebook and a prediction contract |
| 1. Beat a hand-written rule | [What Is Machine Learning?][ch1] | Titanic | 25 min | A baseline comparison and one disagreement |
| 2. Catch a leak | [Data and Preprocessing][ch2] | Titanic | 35 min | A pipeline and a leakage experiment |
| 3. Train a linear baseline | [Linear Models and Gradient Descent][ch3] | California Housing, Titanic | 40 min | Loss curves, a regression error, and two classifier scores |
| 4. Work with a review budget | [Evaluating a Model][ch4] | FinBench CF1 | 35 min | A review queue backed by rare-positive evaluation |
| 5. Compare a tree, a forest, and boosting | [Decision Trees and Ensembles][ch5] | Titanic | 35 min | A model comparison and a tree path |
| 6. Run a fair model tournament | [k-Nearest Neighbours, Support Vector Machines, and Model Selection][ch6] | Wine Recognition | 40 min | Cross-validation results and a model choice |
| 7. Decide whether groups are useful | [Clustering][ch7] | Wine Recognition | 35 min | Two plots and a clustering recommendation |
| 8. Build an anomaly review queue | [Dimensionality Reduction and Anomaly Detection][ch8] | Wine Recognition, FinBench CF1 | 40 min | A variance plot and a review queue comparison |
| 9. Debug a network that plateaus | [Neural Networks][ch9] | California Housing | 40 min | Learning curves and a diagnosis |
| 10. Test whether a representation transfers | [Representations and Transfer Learning][ch10] | California Housing | 45 min | A comparison on two labelled-data budgets |
| 11. Audit the model across groups | [Trustworthy Machine Learning][ch11] | Adult Census v2 | 40 min | A subgroup audit and an evidence-based decision |
| 12. Turn the model into a local service | [From Notebook to Product][ch12] | Titanic | 45 min | A reloaded pipeline and passing API tests |
| 13. Defend the final decision | [Group Project: From Evidence to Decision][ch13] | Titanic or California Housing | 45 min | A reproducible decision brief and peer review |

## Starter notebook

Use Python 3.10+ in Colab or Jupyter with NumPy, pandas, Matplotlib, and scikit-learn 1.4 or newer. Download [the versioned course_data.py][helper] and put it next to your notebook. Use this file for the exact Titanic and FinBench revisions used in the course. The FinBench card and license are available through the helper's `DATASET_MANIFEST`. Credit FinBench in your lab notes and respect its noncommercial license. Lab 12 also needs FastAPI, Pydantic v2, and httpx.

**Before class:** run the imports below and load the datasets for the labs you plan to do. The first download of Titanic, FinBench, California Housing, and Adult Census requires network access. Keep the notebook session open after loading Titanic or FinBench because the course helper caches downloads in memory. Wine Recognition ships with scikit-learn.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing, fetch_openml, load_wine
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from course_data import load_finbench_cf1, load_titanic

SEED = 42

def split_rows(frame, target, *, classification):
    stratify = frame[target] if classification else None
    dev, test = train_test_split(
        frame, test_size=0.20, random_state=SEED, stratify=stratify,
    )
    train, val = train_test_split(
        dev, test_size=0.25, random_state=SEED,
        stratify=dev[target] if classification else None,
    )
    return train.copy(), val.copy(), test.copy()

TITANIC_NUM = ["age", "fare"]
TITANIC_CAT = ["pclass", "sex", "embarked"]
TITANIC_X = TITANIC_NUM + TITANIC_CAT

def tabular(numeric, categorical, *, scale=True):
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale:
        numeric_steps.append(StandardScaler())
    return ColumnTransformer([
        ("numeric", make_pipeline(*numeric_steps), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
    ])
```

For Titanic, use `t_train, t_val, t_test = split_rows(load_titanic(), "survived", classification=True)`. For California Housing, use `h_train, h_val, h_test = split_rows(fetch_california_housing(as_frame=True).frame, "MedHouseVal", classification=False)`. Keep both test sets sealed until Lab 13. FinBench, Wine, and Adult use the protocols in their own labs.

## Lab 0 — Start the notebook · 15 min

[Open Chapter 0 — Course Roadmap & Learning Objectives][ch0]

- **First 5 min.** Load and split Titanic. Display five rows from `t_train[TITANIC_X]`. Identify one field that is missing or could be missing.
- **Build.** Write a four-line contract for a historical analysis of passenger survival. State the question, target, available inputs, and how you would measure success. Rerun the split and verify that it returns the same row indices.
- **Show.** The contract, your sample rows, and one question the historical dataset could help investigate.

## Lab 1 — Beat a hand-written rule · 25 min

[Open Chapter 1 — What Is Machine Learning?][ch1]

- **First 5 min.** Predict “did not survive” for every validation passenger. Print accuracy and count how many survivors the rule misses.
- **Build.** Compare two hand-written rules on training data: predict survival for first-class passengers, or predict survival for passengers who paid at or above the training median fare. Choose the rule with higher training F1. Fit a depth-one `DecisionTreeClassifier(random_state=SEED)` with `pclass` and `fare`, using a training-fitted median imputer. Compare the all-negative baseline, the selected rule, and the learned rule on validation using accuracy and recall.
- **Show.** A three-row table and an example where a hand-written rule and the tree disagree. Identify which decision rule a person supplied and which the tree estimated.

## Lab 2 — Catch a leak · 35 min

[Open Chapter 2 — Data and Preprocessing][ch2]

- **First 5 min.** Print Titanic's training missing rates for `TITANIC_X`. Identify which inputs need numeric imputation, category imputation, and encoding.
- **Build.** Assert that train, validation, and test have pairwise disjoint row indices. Fit `make_pipeline(tabular(TITANIC_NUM, TITANIC_CAT), LogisticRegression(max_iter=1000))` on training rows. For a deliberate leakage experiment, fit a fresh pipeline that accidentally includes the existing target `survived` among its numeric inputs. Compare average precision on the same validation passengers, then discard the leaking pipeline and exclude the target from prediction inputs.
- **Show.** The two scores and the columns retained for prediction. Explain where the imputer learns its median.
- **Extension.** Check whether any ticket appears in both training and validation. Describe how you would use `GroupShuffleSplit` if the intended claim concerned entirely unseen ticket groups.

## Lab 3 — Train a linear baseline · 40 min

[Open Chapter 3 — Linear Models and Gradient Descent][ch3]

- **First 5 min.** Plot California Housing's training `MedInc` against `MedHouseVal`. Mark the visible ceiling and predict one region where a straight line will fit poorly.
- **Build.** Standardize `MedInc` using training statistics. Fit a slope and intercept by minimizing mean squared error with NumPy. Start both at zero and use residuals `r = w*x + b - y`, with gradients `2*mean(r*x)` and `2*mean(r)`. Plot 30 updates for learning rates `0.01`, `0.1`, and `1.1` from the same initialization. Compare a convergent run with `LinearRegression` on validation MAE using the same single feature. Then fit logistic regression on Titanic with `TITANIC_X` and show `predict_proba` for two validation passengers on opposite sides of its 0.5 threshold.
- **Show.** The three loss curves, the two housing MAEs in dollars (multiply by 100,000), and two example survival probabilities. Explain what changes when the target switches from a price to a class label.

## Lab 4 — Work with a review budget · 35 min

[Open Chapter 4 — Evaluating a Model][ch4]

- **First 5 min.** Load the published FinBench validation split with `X_val, y_val, meta = load_finbench_cf1("validation")`. Calculate the accuracy of predicting “legitimate” every time and count how many frauds this misses.
- **Build.** Load the published `"train"` split with the same helper. Fit two pipelines with `StandardScaler` and `LogisticRegression(max_iter=2000)`, one with default class weights and one with `class_weight="balanced"`. Rank validation records using positive-class probabilities. For each model record average precision and precision and recall at a review budget of 20 records. Use a stable descending score sort, such as `np.argsort(-scores, kind="stable")[:20]`, with the original row order as the tie-break.
- **Show.** The all-negative result, both model comparisons, and the lowest score in each top-20 queue. Translate one extra fraud found into a recall gain using the validation positive count. Choose a ranking to take forward and explain how few positive examples support that choice. Use the published validation split throughout this exercise.

## Lab 5 — Compare a tree, a forest, and boosting · 35 min

[Open Chapter 5 — Decision Trees and Ensembles][ch5]

- **First 5 min.** Predict which feature a depth-two Titanic tree will split on first. Fit it and check using `export_text` and the fitted preprocessor's `get_feature_names_out()`.
- **Build.** Fit a depth-two tree, an unrestricted tree, a `RandomForestClassifier(n_estimators=100, min_samples_leaf=4, random_state=SEED)`, and a `GradientBoostingClassifier(random_state=SEED)`. Use a fresh `tabular(TITANIC_NUM, TITANIC_CAT, scale=False)` for each and keep the rows and features fixed. Set `random_state=SEED` for the trees. Compare train and validation average precision and time each fit. Trace one validation example down the shallow tree and record the training sample count in its leaf.
- **Show.** The comparison table, the example path, and the model you would carry forward. Explain the train-to-validation gap for the two trees.
- **Extension.** Compare impurity-based importance and validation permutation importance. Explain why the rankings can differ.

## Lab 6 — Run a fair model tournament · 40 min

[Open Chapter 6 — k-Nearest Neighbours, Support Vector Machines, and Model Selection][ch6]

- **First 5 min.** Load Wine with `load_wine(as_frame=True)`. Make a stratified 80/20 split using `random_state=SEED`. For one held-out sample, compare its closest training sample in the alcohol/proline plane before and after scaling fitted on training data.
- **Build.** Put `StandardScaler` inside each pipeline. Use `GridSearchCV` on the training rows with `StratifiedKFold(4, shuffle=True, random_state=SEED)` and `scoring="balanced_accuracy"`. Search `n_neighbors=[5, 15, 35]` for k-NN and `C=[0.1, 1, 10]`, `gamma=["scale", 0.1]` for an RBF SVM. Prefix grid parameters with the pipeline step name, for example `svc__C`. Score logistic regression on the same folds as a reference. Pick your candidate using the cross-validation results, then evaluate the candidate and reference on the held-out rows.
- **Show.** Mean and standard deviation across folds, held-out balanced accuracy, and the confusion matrix for your candidate. Explain whether scaling and tuning changed your preferred model.

## Lab 7 — Decide whether groups are useful · 35 min

[Open Chapter 7 — Clustering][ch7]

- **First 5 min.** Load `load_wine(as_frame=True)` from scikit-learn. Use only its `.data` for clustering. Print the ranges of alcohol and proline. Predict how their scales affect Euclidean distance.
- **Build.** Fit k-means with `k=2, 3, 4, 5`, `n_init=20`, and `random_state=SEED` on standardized Wine features. Plot inertia and silhouette against `k`. Fit k-means again at the same `k` on raw features. Score both sets of assignments using the standardized features so the silhouette comparison uses one distance space. For a second comparison, project the standardized Wine features onto two principal components. On those same coordinates, fit k-means using the selected `k` and DBSCAN with `min_samples=5` and `eps` values of 0.30, 0.50, and 0.70. Record the number of clusters and noise points for each DBSCAN run, then pick one run to visualize alongside k-means.
- **Show.** The Wine diagnostic plot, the side-by-side assignment plots, and a recommendation about which method you would use to explore Wine. Explain how changing `eps` affected the number of unassigned samples. Reveal the Wine targets only after deciding on `k` if you want to measure agreement with the known classes.
- **Extension.** Fit a diagonal and a full-covariance Gaussian mixture on standardized Wine and compare BIC across two choices of component count. Explain which shape each covariance model can describe.

## Lab 8 — Build an anomaly review queue · 40 min

[Open Chapter 8 — Dimensionality Reduction and Anomaly Detection][ch8]

- **First 5 min.** Fit standardized PCA on Wine features. Plot cumulative explained variance and identify how many components retain at least 90%. Keep the Wine labels hidden during this step.
- **Build.** Use `X_fit, X_eval, y_eval, meta = load_finbench_cf1("anomaly_teaching", random_state=SEED)`. The helper gives you the published training features without training labels. This fit set can contain fraud. Fit a scaler on `X_fit`, then fit two-component PCA and `IsolationForest(random_state=SEED)` on the scaled fit set. Rank evaluation rows by squared PCA reconstruction error and by negative `IsolationForest.score_samples`. Fix both top-100 queues before using `y_eval`. Use a stable descending sort for ties.
- **Show.** The Wine variance plot and, for each FinBench queue, fraud count, precision at 100, and average precision. Compare average precision with the fraud prevalence in `y_eval`. Explain why an unusual record is a lead for review.
- **Extension.** Find records that rank high in one queue but low in the other. Compare their original features with training quantiles.

## Lab 9 — Debug a network that plateaus · 40 min

[Open Chapter 9 — Neural Networks][ch9]

- **First 5 min.** Report the shapes of the California Housing training features and target. Sketch the flow from eight features to a hidden layer of width 32 and one predicted median home value.
- **Build.** Use the eight columns other than `MedHouseVal` as features. Standardize the inputs and target separately with statistics fitted on `h_train`. Fit two independent `MLPRegressor(hidden_layer_sizes=(32,), solver="adam", random_state=SEED)` models with `learning_rate_init=1e-6` and `1e-3`. Call `partial_fit` once per epoch for 25 epochs. When scoring, undo the target scaling with the target scaler's `inverse_transform(pred.reshape(-1, 1)).ravel()`. Record train and validation MAE after each epoch. Fit a `LinearRegression` reference using the same eight features.
- **Show.** Both learning curves in dollars, the reference MAE, and a high-error validation example. Explain whether the curves show slow learning or a widening generalization gap.
- **Extension.** Use one standardized training row and the first hidden neuron of your trained network. Compute its weighted sum and ReLU output by hand or with NumPy, using `coefs_[0][:, 0]` and `intercepts_[0][0]`. Choose one input feature and explain when a small change would affect that neuron.

## Lab 10 — Test whether a representation transfers · 45 min

[Open Chapter 10 — Representations and Transfer Learning][ch10]

- **First 5 min.** Using California Housing training rows, count the districts north and south of latitude 36°N and compare their median target values. Predict whether a model trained in the north will learn features that help in the south.
- **Build.** Use `h_train[h_train["Latitude"] >= 36]` as the source, `h_train[h_train["Latitude"] < 36]` as the target training pool, and `h_val[h_val["Latitude"] < 36]` as the target evaluation set. Fit a `StandardScaler` for the eight input columns using source rows only. Train a source `MLPRegressor(hidden_layer_sizes=(32,), activation="relu", max_iter=500, random_state=SEED)` to predict `MedHouseVal`. Freeze it. For the southern rows, compute the hidden representation with `np.maximum(0, X_scaled @ source_model.coefs_[0] + source_model.intercepts_[0])`, where `X_scaled` comes from the source scaler.
- **Compare.** Shuffle the target training pool once with `random_state=SEED`. Use the first 25 and then the first 100 rows as your two labelled-data budgets. At each budget, fit two `StandardScaler` + `Ridge(alpha=1.0)` pipelines using the same rows, one on the eight original features and one on the 32 frozen features. Fit each pipeline's scaler using its own target training rows. Score both on the same southern validation districts and report MAE in dollars.
- **Show.** A 2×2 MAE table and one southern district with a large difference between predictions. Decide which representation you would use at each budget and describe a limitation of the north–south split.
- **Extension.** Repeat target sampling with three seeds and report the spread of MAE. Compare this spread with the difference between the two representations.

## Lab 11 — Audit the model across groups · 40 min

[Open Chapter 11 — Trustworthy Machine Learning][ch11]

- **First 5 min.** Load `adult = fetch_openml("adult", version=2, as_frame=True, parser="auto")`. Define the target with `adult.target.astype(str).str.strip().eq(">50K")`. Count rows and positive labels by recorded sex. Predict which group's recall estimate will be less stable based on its positive count.
- **Build.** Make a stratified 80/20 split with `random_state=SEED`. Select numeric columns with `select_dtypes(include="number")` and treat the remaining columns as categorical. Fit logistic regression in a `tabular(...)` pipeline with `solver="liblinear", max_iter=2000`. Use a fixed 0.5 threshold. Report the selection rate and true-positive rate by recorded sex, with their respective denominators. Compute the rate gaps in percentage points. Refit a second pipeline after removing `sex` from the inputs, and recompute the gaps on the same held-out rows. Keep recorded sex in a separate series aligned to those rows for auditing. Use held-out permutation importance, scored by average precision, to inspect what the original model used.
- **Show.** Both audit tables, one feature the model relies on for ranking, and a decision about what the results justify for this historical income task. State what changed after removing the feature and name one source of uncertainty in the subgroup comparison.
- **Extension.** Repeat the rates by recorded race. Report every group denominator and flag estimates based on few positive labels.

## Lab 12 — Turn the model into a local service · 45 min

[Open Chapter 12 — From Notebook to Product][ch12]

- **First 5 min.** Copy one Titanic validation row with complete `TITANIC_X` into a dictionary. Pair up and decide what the API should return for a missing age and a nonnumeric fare.
- **Build.** Fit a Titanic logistic pipeline and save it with a fixed 0.5 threshold in one trusted local `joblib` artifact. Reload it and verify that a validation row's score agrees before and after reloading. Build a local FastAPI `POST /predict` endpoint with a Pydantic request model. Accept JSON `null` for `age`, a number for `fare`, an integer for `pclass`, and strings for `sex` and `embarked`. Use `model_dump()` to build a single-row DataFrame with the training feature names. Cast both numeric columns to float so a null age becomes `NaN`. Return a native Python `float` survival score and a native `bool` for whether it meets the saved threshold.
- **Show.** Three `TestClient` checks: an ordinary row whose response matches the notebook, a row with null age that succeeds, and a row with nonnumeric fare that produces HTTP 422. Add a monitoring note specifying a signal, a threshold, and the action to take. Keep the service as a local teaching demo.

## Lab 13 — Defend the final decision · 45 min

[Open Chapter 13 — Group Project: From Evidence to Decision][ch13]

- **First 5 min.** In teams of three or four, choose Titanic classification or California Housing regression. Write one sentence stating the question, the primary metric, and the minimum improvement over a baseline you consider worthwhile.
- **Build.** Freeze a baseline, a candidate, and their decision rules before opening the dataset's test set. For Titanic, pick any model-specific threshold on validation, then report test average precision, recall, and the number of missed survivors. For housing, report MAE and RMSE in dollars and compare with a training-median predictor. For either dataset, report one slice with its denominator and one failure example. Use the same held-out rows for baseline and candidate.
- **Peer review.** Swap briefs for five minutes. The reviewer finds the split definition, reruns the evaluation cell, and checks whether the evidence is sufficient for the stated decision.
- **Show.** A one-page brief and a three-minute presentation. End with a decision to retain the simpler baseline, carry the candidate forward for further evaluation, or collect more evidence. Include the dataset source, split seed, reproducible code, test results, and one condition that would make you revisit your decision.

[helper]: https://raw.githubusercontent.com/CLMNTGQ/Machine-Learning-foundation-and-practice/25aaca2e1f532276c6235cbfec4cf47b47c528e1/course_data.py
[ch0]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#0-course-roadmap--learning-objectives
[ch1]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#1-what-is-machine-learning
[ch2]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#2-data-and-preprocessing
[ch3]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#3-linear-models-and-gradient-descent
[ch4]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#4-evaluating-a-model
[ch5]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#5-decision-trees-and-ensembles
[ch6]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#6-k-nearest-neighbours-support-vector-machines-and-model-selection
[ch7]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#7-clustering
[ch8]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#8-dimensionality-reduction-and-anomaly-detection
[ch9]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#9-neural-networks
[ch10]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#10-representations-and-transfer-learning
[ch11]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#11-trustworthy-machine-learning
[ch12]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#12-from-notebook-to-product
[ch13]: https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#13-group-project-from-evidence-to-decision
