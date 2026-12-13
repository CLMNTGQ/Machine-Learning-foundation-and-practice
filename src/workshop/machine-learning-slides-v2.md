---
marp: true
theme: deftech3
size: 16:9
paginate: true
class: compact
footer: '43.1240° N · 5.9280° E'
style: |
  section { --frame-right:calc(30% + 44px); --deftech-author:""; }
  section.full-width { display:flex; flex-direction:column; justify-content:center; align-items:stretch; padding:86px 44px 72px; text-align:left; font-size:24px; }
  section.full-width:is(.accent-band,.takeaway,.objectives) { justify-content:flex-start; padding-top:88px; }
  section.full-width > :is(h1,h2,h3):first-of-type { margin-top:0; }
  section.concept > h2:first-of-type { margin:0 0 16px; font-size:40px; }
  section.concept.image-right > p:first-of-type:has(> img:only-child) { inset:0 0 0 auto; height:100%; margin:0; }
  section.concept > header, section.full-width > header { top:36px; height:33px; left:44px; right:var(--frame-right); border:0; padding:0; color:var(--deftech-ink); font:700 21px/1.25 var(--deftech-sans); }
  section.concept > footer, section.full-width > footer { bottom:20px; height:32px; left:0; right:0; border:0; font-size:12px; text-align:center; }
  section.concept > footer::before, section.full-width > footer::before { display:none; content:none; }
  section > footer::after { display:none; content:none; }
  section.concept::after, section.full-width::after { top:auto; bottom:23px; left:44px; right:auto; width:68px; border:0; padding:0; text-align:right; font:400 12px/17px var(--deftech-mono); content:attr(data-marpit-pagination); }
  section.concept[data-marpit-pagination-total]::after, section.full-width[data-marpit-pagination-total]::after { content:attr(data-marpit-pagination) " / " attr(data-marpit-pagination-total); }
  section.concept.watermark { padding-inline:44px; isolation:isolate; justify-content:center; }
  section.concept.watermark > p:first-of-type:has(> img:only-child) { inset:80px 0 66px; width:100%; opacity:1; z-index:-1; }
  section.concept.watermark > :is(p,ul,ol,h1,h2,h3,blockquote), section.concept.watermark strong { color:#fff; }
---

<!-- _class: full-width -->
<!-- _paginate: false -->

# Machine Learning
# Foundations and Practice

16 hours · CPU only · open-source tools

**Clément Gicquel** · AI Solution Architect

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Course access QR code on the flight deck](images/course-access-flight-deck.jpg)

---

<!-- _class: full-width -->
## Course map

1. Roadmap & objectives [0]
2. Foundations and data preparation [1–2]
3. Linear models and honest evaluation [3–4]
4. Trees, ensembles and model selection [5–6]
5. Clustering, reduction and anomaly detection [7–8]
6. Neural networks and transferable representations [9–10]
7. Trustworthy ML and productization [11–12]

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 00](images/generic/transitions-chapitre/introduction/transitions-centrees--00-introduction.jpg)

---

<!-- _class: full-width -->
<!-- header: '[0] — Course Roadmap & Learning Objectives' -->

# 0. Course Roadmap & Learning Objectives

### Format, objectives, assessment

---

<!-- header: '[0] — Course Roadmap & Learning Objectives' -->
<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**00   /   WORKSHOP   ·   2 min**

## Machine Learning

Work in pairs. One person codes while the other checks the data and the split. Swap after the first result. For a short round, do only the first five minutes and explain your result.

> Keep a record of your prediction, your result and your decision.

[Course map](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#0-course-roadmap--learning-objectives)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**00   /   EXPERIMENT   ·   15 min**

## Start the notebook

Load and split Titanic. Display five rows from `t_train[TITANIC_X]`. Identify one field that is missing or could be missing.

> Write down what you predict and when the inputs become available.

[Open Lab 0](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-0--start-the-notebook--15-min)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**00   /   QUIZ   ·   2 min**

## Which task predicts a price?

A. Predict the sale price in euros.   B. Predict whether the price exceeds €300,000. Which is regression?

> Vote alone, compare with a neighbour, then vote again.


---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**00   /   DEBRIEF   ·   2 min**

## Which task predicts a price?

A predicts a numerical amount. B predicts membership in one of two classes.

> What made the other answer tempting?


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 01](images/generic/transitions-chapitre/laboratoire-robotique/transitions-centrees--01-laboratoire-robotique--6e06a0b2d3ce.jpg)

---

<!-- _class: full-width -->
<!-- header: '[1] — What Is Machine Learning?' -->

# 1. What is machine learning?

### Paradigms, vocabulary and the learning problem

---

<!-- header: '[1] — What Is Machine Learning?' -->
<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**01   /   PREDICT   ·   3 min**

## Can a useless rule win on accuracy?

Imagine 70 of 100 passengers died. How many predictions will an always-negative rule get right?

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**01   /   COURSE   ·   12 min**

## Beat a hand-written rule

How do accuracy and recall describe the same rule when it misses every survivor?

- Learning task, experience and performance measure
- Features and labels, training and inference
- Baseline rules, accuracy and recall

> Write down one check to run in the lab.

[Open chapter 1](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#1-what-is-machine-learning)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**01   /   EXPERIMENT   ·   15 min**

## Beat a hand-written rule

Load and split Titanic. Display five rows from `t_train[TITANIC_X]`. Identify one field that is missing or could be missing.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 1](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-1--beat-a-hand-written-rule--25-min)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**01   /   CHALLENGE   ·   10 min**

## What will you recommend?

Find one passenger where your tree and your rule disagree. Which input explains the difference?

> Prepare one result you can show another team.

[Lab 1](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-1--beat-a-hand-written-rule--25-min)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/titanic/recadrages-verticaux--titanic--54cce2768819.jpg)

**01   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Which rule would you keep? Give the score and the number of survivors it missed.

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 02](images/generic/transitions-chapitre/conteneur-suspendu/transitions-centrees--02-conteneur-suspendu--9bc32c12124d.jpg)

---

<!-- _class: full-width -->
<!-- header: '[2] — Data and Preprocessing' -->

# 2. Data and preprocessing

### Exploration, transformations and leakage-safe pipelines

---

<!-- header: '[2] — Data and Preprocessing' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/type/type1.png)

**02   /   PREDICT   ·   3 min**

## Would you trust a perfect score?

A Titanic model gets a perfect score. You find `survived` among its inputs. Would that column be available at departure?

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/type/type1.png)

**02   /   COURSE   ·   12 min**

## Catch a leak

Which information is available at prediction time? Which statistics must come from training rows alone?

- Data quality and missing values
- Train, validation and test splits
- Leakage prevention in imputation, encoding and scaling

> Write down one check to run in the lab.

[Open chapter 2](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#2-data-and-preprocessing)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/type/type1.png)

**02   /   EXPERIMENT   ·   25 min**

## Catch a leak

Predict “did not survive” for every validation passenger. Print accuracy and count how many survivors the rule misses.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 2](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-2--catch-a-leak--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/type/type1.png)

**02   /   CHALLENGE   ·   10 min**

## What will you recommend?

Remove `survived` from the inputs and refit the pipeline. Compare both scores on exactly the same passengers.

> Prepare one result you can show another team.

[Lab 2](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-2--catch-a-leak--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/type/type1.png)

**02   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Which columns survive your audit? Where did the imputer learn its median?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 03](images/generic/transitions-chapitre/puce-electronique/transitions-centrees--03-puce-electronique--a052890f91c0.jpg)

---

<!-- _class: full-width -->
<!-- header: '[3] — Linear Models and Gradient Descent' -->

# 3. Linear models and gradient descent

### Regression, optimisation and regularisation

---

<!-- header: '[3] — Linear Models and Gradient Descent' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/descente-de-gradient/portraits-spatiaux--24-descente-de-gradient--e7644df4335e.jpg)

**03   /   PREDICT   ·   3 min**

## Where will the line miss?

Sketch price against income. What happens to your prediction if recorded prices stop increasing at a ceiling?

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/descente-de-gradient/portraits-spatiaux--24-descente-de-gradient--e7644df4335e.jpg)

**03   /   COURSE   ·   12 min**

## Train a linear baseline

How does the learning rate change the loss curve? How would you express a housing error in dollars?

- Linear and logistic regression, regularization
- Loss functions, gradient descent and learning rate
- Mean absolute error (MAE) in the target’s units

> Write down one check to run in the lab.

[Open chapter 3](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#3-linear-models-and-gradient-descent)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/descente-de-gradient/portraits-spatiaux--24-descente-de-gradient--e7644df4335e.jpg)

**03   /   EXPERIMENT   ·   30 min**

## Train a linear baseline

Print Titanic's training missing rates for `TITANIC_X`. Identify which inputs need numeric imputation, category imputation, and encoding.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 3](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-3--train-a-linear-baseline--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/descente-de-gradient/portraits-spatiaux--24-descente-de-gradient--e7644df4335e.jpg)

**03   /   CHALLENGE   ·   10 min**

## What will you recommend?

Pick a learning rate from the three curves. Compare your housing error in dollars with the baseline.

> Prepare one result you can show another team.

[Lab 3](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-3--train-a-linear-baseline--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/descente-de-gradient/portraits-spatiaux--24-descente-de-gradient--e7644df4335e.jpg)

**03   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Where did the line miss on the housing plot? Compare your MAE in dollars with the baseline.

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 04](images/generic/transitions-chapitre/drone-sous-marin/transitions-centrees--04-drone-sous-marin--d1567aee0402.jpg)

---

<!-- _class: full-width -->
<!-- header: '[4] — Evaluating a Model' -->

# 4. Evaluating a model

### Generalisation, validation and decision metrics

---

<!-- header: '[4] — Evaluating a Model' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/cout-des-erreurs/portraits-spatiaux-essais--08-cout-des-erreurs--0f8d50e16575.jpg)

**04   /   PREDICT   ·   3 min**

## Would you buy a 99% accurate model?

Imagine 10 fraudulent payments in 1,000. A model clears every payment. How many frauds does it catch?

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/cout-des-erreurs/portraits-spatiaux-essais--08-cout-des-erreurs--0f8d50e16575.jpg)

**04   /   COURSE   ·   12 min**

## Work with a review budget

Which metric tells you how many frauds you catch when reviewers can check only 20 payments?

- Training and validation loss, underfitting and overfitting
- Confusion matrix, precision and recall
- Decision thresholds and precision at a fixed review budget

> Write down one check to run in the lab.

[Open chapter 4](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#4-evaluating-a-model)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/cout-des-erreurs/portraits-spatiaux-essais--08-cout-des-erreurs--0f8d50e16575.jpg)

**04   /   EXPERIMENT   ·   25 min**

## Work with a review budget

Plot California Housing's training `MedInc` against `MedHouseVal`. Mark the visible ceiling and predict one region where a straight line will fit poorly.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 4](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-4--work-with-a-review-budget--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/cout-des-erreurs/portraits-spatiaux-essais--08-cout-des-erreurs--0f8d50e16575.jpg)

**04   /   CHALLENGE   ·   10 min**

## What will you recommend?

You can review only 20 payments. Choose between the two queues using the number of frauds each would catch.

> Prepare one result you can show another team.

[Lab 4](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-4--work-with-a-review-budget--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/cout-des-erreurs/portraits-spatiaux-essais--08-cout-des-erreurs--0f8d50e16575.jpg)

**04   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Report the fraud count in each top-20 queue. How much would recall increase if you caught one more fraud?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 05](images/generic/transitions-chapitre/decollage/transitions-centrees--05-decollage--f2674f72d02b.jpg)

---

<!-- _class: full-width -->
<!-- header: '[5] — Decision Trees and Ensembles' -->

# 5. Decision trees and ensembles

### Splits, bagging and boosting

---

<!-- header: '[5] — Decision Trees and Ensembles' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/83-gini-split.jpg)

**05   /   PREDICT   ·   3 min**

## Which question comes first?

Choose the first split you expect a shallow Titanic tree to make. Write down a runner-up.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/83-gini-split.jpg)

**05   /   COURSE   ·   12 min**

## Compare a tree, a forest, and boosting

How does a tree choose its first split? What might happen to validation average precision as the tree grows?

- Split quality and impurity reduction
- Tree depth and generalization
- Random forests and boosting

> Write down one check to run in the lab.

[Open chapter 5](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#5-decision-trees-and-ensembles)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/83-gini-split.jpg)

**05   /   EXPERIMENT   ·   25 min**

## Compare a tree, a forest, and boosting

Load the published FinBench validation split with `X_val, y_val, meta = load_finbench_cf1("validation")`. Calculate the accuracy of predicting “legitimate” every time and count how many frauds this misses.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 5](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-5--compare-a-tree-a-forest-and-boosting--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/83-gini-split.jpg)

**05   /   CHALLENGE   ·   10 min**

## What will you recommend?

Compare the two trees, forest and boosting. Pick a model and trace one passenger through a tree.

> Prepare one result you can show another team.

[Lab 5](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-5--compare-a-tree-a-forest-and-boosting--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/83-gini-split.jpg)

**05   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Which tree had the larger train–validation gap? Did the extra depth help on validation?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 06](images/generic/transitions-chapitre/ecran-pixels/transitions-centrees--06-ecran-pixels--3fda77f3bd17.jpg)

---

<!-- _class: full-width -->
<!-- header: '[6] — k-Nearest Neighbours, Support Vector Machines, and Model Selection' -->

# 6. k-NN, SVM and model selection

### Distance, margins and leakage-safe comparison

---

<!-- header: '[6] — k-Nearest Neighbours, Support Vector Machines, and Model Selection' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/curse-of-dimensionality/star-neighbours.jpg)

**06   /   PREDICT   ·   3 min**

## Can a change of units change a prediction?

Multiply one Wine feature by 1,000. Will the closest wine still be the same? Vote before computing distances.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/curse-of-dimensionality/star-neighbours.jpg)

**06   /   COURSE   ·   12 min**

## Run a fair model tournament

Why can changing units change a neighbour? Where should you fit the scaler during cross-validation?

- Feature scaling and nearest neighbours
- SVM margins and kernels
- Cross-validation and hyperparameter selection

> Write down one check to run in the lab.

[Open chapter 6](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#6-k-nearest-neighbours-support-vector-machines-and-model-selection)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/curse-of-dimensionality/star-neighbours.jpg)

**06   /   EXPERIMENT   ·   30 min**

## Run a fair model tournament

Predict which feature a depth-two Titanic tree will split on first. Fit it and check using `export_text` and the fitted preprocessor's `get_feature_names_out()`.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 6](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-6--run-a-fair-model-tournament--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/curse-of-dimensionality/star-neighbours.jpg)

**06   /   CHALLENGE   ·   10 min**

## What will you recommend?

Choose a candidate using fold means and variability. Lock the choice before checking held-out balanced accuracy.

> Prepare one result you can show another team.

[Lab 6](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-6--run-a-fair-model-tournament--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/curse-of-dimensionality/star-neighbours.jpg)

**06   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Did scaling change the nearest neighbour? Find the most frequent mistake in the confusion matrix.

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- header: 'Day 2 — Review of Chapters 1–6' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   RESTART   ·   2 min**

## What do you remember?

Close your notebook. Write down one mistake from the last session and the check that exposed it.

> Compare notes with another pair.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   QUIZ   ·   2 min**

## Which median fills a missing age?

A. The median of all rows.   B. The median of the training fold.   C. The median of the validation fold.

> Vote alone, compare with a neighbour, then vote again.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   DEBRIEF   ·   2 min**

## Which median fills a missing age?

B. Fit the imputer on each training fold and reuse it on its validation fold.

> What made the other answer tempting?


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   QUIZ   ·   2 min**

## Can 98% accuracy hide zero recall?

There are 20 positives in 1,000 cases. A model predicts negative every time. Vote yes or no and calculate both metrics.

> Vote alone, compare with a neighbour, then vote again.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   DEBRIEF   ·   2 min**

## Can 98% accuracy hide zero recall?

Yes. The model gets 980 cases right and finds 0 of the 20 positives.

> What made the other answer tempting?


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   QUIZ   ·   2 min**

## Which model goes forward?

Validation scores are 0.84 and 0.86. A. Select using validation, then test once. B. Test both and keep the higher test score.

> Vote alone, compare with a neighbour, then vote again.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**DAY 2   /   DEBRIEF   ·   2 min**

## Which model goes forward?

A. Using test scores to select the winner makes that test set part of model selection.

> What made the other answer tempting?


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 07](images/generic/transitions-chapitre/assemblage-robot/transitions-centrees--07-assemblage-robot--3f7a852e7d1e.jpg)

---

<!-- _class: full-width -->
<!-- header: '[7] — Clustering' -->

# 7. Clustering

### Structure, geometry and validation without labels

---

<!-- header: '[7] — Clustering' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**07   /   PREDICT   ·   3 min**

## Which feature will shape the groups?

Hide the Wine labels. Which feature will dominate raw distances, alcohol or proline?

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**07   /   COURSE   ·   12 min**

## Decide whether groups are useful

How do feature scales and the neighbourhood radius affect which wines belong together?

- Feature scales and distance
- Centroids in k-means and density in DBSCAN
- Soft assignments in Gaussian mixture models

> Write down one check to run in the lab.

[Open chapter 7](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#7-clustering)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**07   /   EXPERIMENT   ·   25 min**

## Decide whether groups are useful

Load Wine with `load_wine(as_frame=True)`. Make a stratified 80/20 split using `random_state=SEED`. For one held-out sample, compare its closest training sample in the alcohol/proline plane before and after scaling fitted on training data.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 7](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-7--decide-whether-groups-are-useful--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**07   /   CHALLENGE   ·   10 min**

## What will you recommend?

Compare the assignment plots. Change DBSCAN’s radius and count how many samples remain unassigned.

> Prepare one result you can show another team.

[Lab 7](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-7--decide-whether-groups-are-useful--35-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/121-which-clustering-algorithm.jpg)

**07   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Point to one group that survives a change of settings. What would make you doubt it?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 08](images/generic/transitions-chapitre/soufflerie/transitions-centrees--08-soufflerie--cb2fac332158.jpg)

---

<!-- _class: full-width -->
<!-- header: '[8] — Dimensionality Reduction and Anomaly Detection' -->

# 8. Dimensionality reduction and anomaly detection

### Compression, visualisation and unusual observations

---

<!-- header: '[8] — Dimensionality Reduction and Anomaly Detection' -->
<!-- _class: concept image-right -->

![](images/ml/exemples/vignoble/slides--wine--2a891c02a013.jpg)

**08   /   PREDICT   ·   3 min**

## Will the strangest payment be fraudulent?

A customer makes one unusually large purchase. Give two explanations and vote on whether to flag it.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/exemples/vignoble/slides--wine--2a891c02a013.jpg)

**08   /   COURSE   ·   12 min**

## Build an anomaly review queue

What does PCA preserve? Why might a large reconstruction error flag a legitimate payment?

- Principal components and explained variance
- Reconstruction error and anomaly scores
- Isolation Forest and precision at 100

> Write down one check to run in the lab.

[Open chapter 8](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#8-dimensionality-reduction-and-anomaly-detection)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/vignoble/slides--wine--2a891c02a013.jpg)

**08   /   EXPERIMENT   ·   30 min**

## Build an anomaly review queue

Load `load_wine(as_frame=True)` from scikit-learn. Use only its `.data` for clustering. Print the ranges of alcohol and proline. Predict how their scales affect Euclidean distance.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 8](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-8--build-an-anomaly-review-queue--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/vignoble/slides--wine--2a891c02a013.jpg)

**08   /   CHALLENGE   ·   10 min**

## What will you recommend?

You have 100 review slots. Pick a FinBench queue using precision at 100. Check the ranking by average precision.

> Prepare one result you can show another team.

[Lab 8](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-8--build-an-anomaly-review-queue--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/exemples/vignoble/slides--wine--2a891c02a013.jpg)

**08   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Did the two metrics agree? Use the fraud rate to explain how much the ranking helped.

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 09](images/generic/transitions-chapitre/antenne-polaire/transitions-centrees--09-antenne-polaire--5c3ed38bb697.jpg)

---

<!-- _class: full-width -->
<!-- header: '[9] — Neural Networks' -->

# 9. Neural networks

### Representations, backpropagation and training control

---

<!-- header: '[9] — Neural Networks' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/143-why-nonlinearity.jpg)

**09   /   PREDICT   ·   3 min**

## Why did learning stop?

Training error keeps falling while validation error rises. Would you keep training? Sketch the next five epochs.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/143-why-nonlinearity.jpg)

**09   /   COURSE   ·   12 min**

## Debug a network that plateaus

Which pattern in the training and validation curves would suggest slow learning? Which would suggest overfitting?

- Layers and nonlinear activations
- Backpropagation and gradient updates
- Learning curves, learning rate and overfitting

> Write down one check to run in the lab.

[Open chapter 9](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#9-neural-networks)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/143-why-nonlinearity.jpg)

**09   /   EXPERIMENT   ·   30 min**

## Debug a network that plateaus

Fit standardized PCA on Wine features. Plot cumulative explained variance and identify how many components retain at least 90%. Keep the Wine labels hidden during this step.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 9](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-9--debug-a-network-that-plateaus--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/143-why-nonlinearity.jpg)

**09   /   CHALLENGE   ·   10 min**

## What will you recommend?

Use both curves to choose one change. State which curve should move and in which direction.

> Prepare one result you can show another team.

[Lab 9](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-9--debug-a-network-that-plateaus--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/slide-artwork/143-why-nonlinearity.jpg)

**09   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Compare your MAE in dollars with the reference. Which observation would contradict your diagnosis?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 10](images/generic/transitions-chapitre/piste-dessais/transitions-centrees--10-piste-dessais--5e68963ec9af.jpg)

---

<!-- _class: full-width -->
<!-- header: '[10] — Representations and Transfer Learning' -->

# 10. Representations and transfer learning

### Embeddings, pre-trained models and measured escalation

---

<!-- header: '[10] — Representations and Transfer Learning' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/transfer-learning/deftech--28-transfer-learning--9ea134a20002.jpg)

**10   /   PREDICT   ·   3 min**

## Would you reuse a model from the north?

Ridge can use eight original features or 32 frozen features from a northern model. Which will give lower MAE with 25 labelled southern districts? Vote again for 100.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/transfer-learning/deftech--28-transfer-learning--9ea134a20002.jpg)

**10   /   COURSE   ·   12 min**

## Test whether a representation transfers

What does a frozen network pass to Ridge? Which rows can you use to fit each scaler?

- Embeddings and domain shift
- Frozen features and fine-tuning
- Transfer gains at different label budgets

> Write down one check to run in the lab.

[Open chapter 10](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#10-representations-and-transfer-learning)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/transfer-learning/deftech--28-transfer-learning--9ea134a20002.jpg)

**10   /   EXPERIMENT   ·   35 min**

## Test whether a representation transfers

Report the shapes of the California Housing training features and target. Sketch the flow from eight features to a hidden layer of width 32 and one predicted median home value.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 10](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-10--test-whether-a-representation-transfers--45-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/transfer-learning/deftech--28-transfer-learning--9ea134a20002.jpg)

**10   /   CHALLENGE   ·   10 min**

## What will you recommend?

Fill the four MAE cells. Choose a method for each budget and find one district where predictions diverge.

> Prepare one result you can show another team.

[Lab 10](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-10--test-whether-a-representation-transfers--45-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/transfer-learning/deftech--28-transfer-learning--9ea134a20002.jpg)

**10   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Did more labels change your choice? How does the geographic split limit your conclusion?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 11](images/generic/transitions-chapitre/baie-de-calcul/transitions-centrees--11-baie-de-calcul--f49416172d0a.jpg)

---

<!-- _class: full-width -->
<!-- header: '[11] — Trustworthy Machine Learning' -->

# 11. Trustworthy machine learning

### Explainability, fairness, robustness and accountability

---

<!-- header: '[11] — Trustworthy Machine Learning' -->
<!-- _class: concept image-right -->

![](images/ml/illustrations/equite-et-taux-d-erreur/portraits-travail--54-equite-et-taux-d-erreur--2bd1e2a65e01.jpg)

**11   /   PREDICT   ·   3 min**

## Who pays for the errors?

Two models have the same accuracy. Could one miss twice as many positive cases in a subgroup? Sketch an example.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/ml/illustrations/equite-et-taux-d-erreur/portraits-travail--54-equite-et-taux-d-erreur--2bd1e2a65e01.jpg)

**11   /   COURSE   ·   12 min**

## Audit the model across groups

Who counts in the denominator of each group’s selection rate and true-positive rate?

- Global and local explanations
- Group selection rates and true-positive rates
- Robustness checks and uncertainty in small groups

> Write down one check to run in the lab.

[Open chapter 11](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#11-trustworthy-machine-learning)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/equite-et-taux-d-erreur/portraits-travail--54-equite-et-taux-d-erreur--2bd1e2a65e01.jpg)

**11   /   EXPERIMENT   ·   30 min**

## Audit the model across groups

Using California Housing training rows, count the districts north and south of latitude 36°N and compare their median target values. Predict whether a model trained in the north will learn features that help in the south.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 11](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-11--audit-the-model-across-groups--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/equite-et-taux-d-erreur/portraits-travail--54-equite-et-taux-d-erreur--2bd1e2a65e01.jpg)

**11   /   CHALLENGE   ·   10 min**

## What will you recommend?

Compare true-positive rates by recorded sex. Refit without `sex` and measure the gap again on the same rows.

> Prepare one result you can show another team.

[Lab 11](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-11--audit-the-model-across-groups--40-min)

---

<!-- _class: concept image-right -->

![](images/ml/illustrations/equite-et-taux-d-erreur/portraits-travail--54-equite-et-taux-d-erreur--2bd1e2a65e01.jpg)

**11   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Show the group counts alongside the rates. What can you conclude about this historical dataset?

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapitre 12](images/generic/transitions-chapitre/satellite/transitions-centrees--12-satellite--3ceb2d5f2be5.jpg)

---

<!-- _class: full-width -->
<!-- header: '[12] — From Notebook to Product' -->

# 12. From notebook to product

### Reproducibility, packaging, serving and monitoring

---

<!-- header: '[12] — From Notebook to Product' -->
<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   PREDICT   ·   3 min**

## What should the API reject?

One passenger has a missing age. Another has text in the fare field. Write the response you expect for each.

> Commit to one answer and give a reason. Keep it for the debrief.


---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   COURSE   ·   12 min**

## Turn the model into a local service

Which input errors should the API reject? Which missing values can the fitted pipeline handle?

- Reproducible pipelines and model versions
- Input validation and API consistency tests
- Monitoring, data drift and rollback

> Write down one check to run in the lab.

[Open chapter 12](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/course/#12-from-notebook-to-product)

---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   EXPERIMENT   ·   35 min**

## Turn the model into a local service

Load `adult = fetch_openml("adult", version=2, as_frame=True, parser="auto")`. Define the target with `adult.target.astype(str).str.strip().eq(">50K")`. Count rows and positive labels by recorded sex. Predict which group's recall estimate will be less stable based on its positive count.

> Swap roles after five minutes. Finish the build before the ten-minute challenge.

[Open Lab 12](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-12--turn-the-model-into-a-local-service--45-min)

---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   CHALLENGE   ·   10 min**

## What will you recommend?

Demonstrate three API tests. Check a normal prediction against the notebook and test both unusual inputs.

> Prepare one result you can show another team.

[Lab 12](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/labs/#lab-12--turn-the-model-into-a-local-service--45-min)

---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   DEBRIEF   ·   5 min**

## Did your prediction hold?

Which failure would a running server hide? Name one signal you would monitor.

> Compare your initial answer with the evidence. Invite another pair to challenge it.


---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   QUIZ   ·   2 min**

## Can the API pass and still be wrong?

The service returns HTTP 200 for a valid row. Is that enough to prove the notebook and API agree?

> Vote alone, compare with a neighbour, then vote again.


---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   DEBRIEF   ·   2 min**

## Can the API pass and still be wrong?

No. Send the same row to both and compare their predictions. A successful response only confirms the request succeeded.

> What made the other answer tempting?


---

<!-- _class: concept image-right -->

![](images/mlops/illustrations/git-and-dvc/deftech--04-git-and-dvc--e7244570c8a1.jpg)

**12   /   EXIT TICKET   ·   4 min**

## What changed your mind?

Write down one prediction you revised, the result that changed it and one question you still have.

> Hand in your answer individually before leaving.
