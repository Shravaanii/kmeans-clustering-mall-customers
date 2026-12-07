# Mall Customer Segmentation with K-Means

Grouping 200 mall customers into segments with K-Means clustering, choosing K with the elbow method and silhouette score, and describing what each segment means.

**Tools used:** Python, Shell, Batch, pandas, scikit-learn, matplotlib, seaborn, Jupyter

Dataset: Mall Customers, 200 customers with gender, age, annual income (k$) and spending score (1-100, given by the mall based on spending behaviour). No missing values or duplicates.

## What I did

- compared 3 feature choices to see which gives the clearest clusters
- scaled the features (income and spending score are on different ranges)
- tried k = 2 to 10, used the elbow method and the silhouette score to pick k
- named each cluster from its average income and spending score
- profiled the segments (size, age, share of men)

## Choosing the features

| features | best k | silhouette |
|---|---|---|
| age + income + spending + gender (first version) | 10 | 0.42 |
| age + income + spending | 6 | 0.43 |
| **income + spending** | **5** | **0.555** |

The first version used gender as 0/1. After scaling, gender became one of the strongest directions, so K-Means mostly split men from women: with k = 6, 4 of the 6 clusters were 100% one gender (see `notebooks/gender_check.ipynb`). Using income and spending score gives much clearer, more useful groups, and every group has both men and women.

![feature sets](images/feature_sets_silhouette.png)

## Choosing k

Both methods point to **k = 5**: the elbow bends at 5 and the silhouette score is highest there (0.555).

![elbow and silhouette](images/elbow_and_silhouette.png)

## Segments

| segment | customers | avg income (k$) | avg spending | avg age | men |
|---|---|---|---|---|---|
| low income, high spending | 22 | 25.7 | 79.4 | 25 | 41% |
| low income, low spending | 23 | 26.3 | 20.9 | 45 | 39% |
| average income, average spending | 81 | 55.3 | 49.5 | 43 | 41% |
| high income, high spending | 39 | 86.5 | 82.1 | 33 | 46% |
| high income, low spending | 35 | 88.2 | 17.1 | 41 | 54% |

![clusters](images/clusters.png)

What the segments could mean for the mall:
- **high income, high spending** (39): the best customers, younger (avg 33). Good target for loyalty programs and premium offers
- **high income, low spending** (35): they have money but don't spend much here. The biggest opportunity, worth finding out why
- **low income, high spending** (22): the youngest group (avg 25), spend a lot compared to income. Discounts and student offers could work
- **low income, low spending** (23): older (avg 45), careful spenders
- **average income, average spending** (81): the biggest group, the "typical" customer

Notes: K-Means assumes roughly round clusters of similar size and depends on scaling. The spending score is made by the mall, so how it's calculated isn't known.

## Files

```
data/mall_customers.csv          original data
data/customers_clean.csv         short column names (made by prepare_data.py)
src/prepare_data.py              checks + renaming
src/eda.py                       distributions, income vs spending
src/clustering.py                feature comparison, k selection, K-Means, segment names + profiles
src/run_all.py                   runs everything in order
run_all.sh                       one-click run for mac / linux / git bash
run_all.bat                      one-click run for windows
notebooks/gender_check.ipynb     why gender was removed from the clustering
images/                          charts
results/                         cluster_assignments.csv, segment_profiles.csv, k_scan.csv, summary.json
```

## How to run

Windows: double click `run_all.bat`

Mac / Linux / Git Bash:
```
bash run_all.sh
```

Or manually:
```
pip install -r requirements.txt
python src/run_all.py
```
