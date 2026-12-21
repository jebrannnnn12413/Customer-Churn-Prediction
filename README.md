# Customer Churn Prediction

**Jebran Shafiq · Lovely Professional University**

Which telecom customers are most likely to leave, and how well can a classifier identify them? I explored billing and service patterns, compared three classifiers, and grouped customers by tenure and monthly charges.

[Open the dashboard source](Customer_Churn_Dashboard.html) · [Analysis](churn_analysis.py) · [Results](data/stats.json)

![Comparison of test accuracy and churn F1 for three models](figures/fig13_model_comparison.png)

## Findings

Of 7,032 customers with complete billing information, 1,869 left (26.6%). The average tenure of customers who left was 18.0 months, compared with 37.7 months for those who stayed.

| Model | Test accuracy | Churn F1 |
| --- | ---: | ---: |
| Logistic regression | 79.39% | 59.27% |
| Decision tree, depth 6 | 77.83% | 55.17% |
| K-nearest neighbors, k = 7 | 74.84% | 53.05% |

The stratified test set contains 1,407 customers. Predicting that everyone stays would give 73.42% accuracy but miss every customer who leaves. Logistic regression identified about 56% of the customers who left. A useful next step would be to compare decision thresholds against the cost of contacting customers and the cost of missing departures.

![Observed churn by customer segment](figures/fig12_cluster_churn_rate.png)

I fitted K-means on standardized tenure and monthly charges for exploratory analysis. The group with the shortest mean tenure had 47.7% churn. Segment membership describes patterns in this sample and does not establish why customers left.

## Explore or reproduce

Download and extract the repository, then open **Customer_Churn_Dashboard.html** in a browser. Keep the figures folder beside it. Choose a chart from the sidebar or use the left and right arrow keys.

To regenerate the charts and metrics with Python 3.12, run the following from the project directory.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python churn_analysis.py
```

The script writes 13 plots to **figures/** and metrics to **data/stats.json**. The dashboard captions describe the included dataset and run.

## Data and evaluation

The input is the IBM Telco Customer Churn sample, supplied here without the customer ID column. The analysis converts TotalCharges to numbers and excludes 11 blank entries from 7,043 rows. Supervised models use an 80/20 stratified split with seed 42 and scaling fitted on the training set. The target is Churn = Yes.

These are educational results from one split. Label encoding imposes an order on categorical fields. A follow-up experiment could use a one-hot encoding pipeline and cross-validation before evaluating on a new holdout.
