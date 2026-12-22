# When is a machine inspection worth the cost?

[Read the notebook](analysis.ipynb) · [Open the dataset](data/ai4i2020.csv) · [Compare inspection costs](reports/scenarios.csv)

Only 339 of 10,000 readings show a failure. A rule that always says “fine” would be 96.61% accurate and miss every failure. I wanted to know how many checks a team would have to carry out to catch most of the warning signs.

**86 checks flagged 29 of 39 failures** in the final 2,000 readings. That leaves 10 missed failures and 57 false alarms. These are simulated machine readings. The task is to identify a failure condition in the current reading. There is no time-to-failure information here.

## Is it worth doing 58 extra checks?

| Rule | Checks | Failures flagged | Missed | Estimated cost |
| --- | ---: | ---: | ---: | ---: |
| Skip checks | 0 | 0 | 39 | $39,000 |
| Check every reading | 2,000 | 39 | 0 | $65,600 |
| Model score at least 0.50 | 28 | 26 | 13 | $24,100 |
| Model score at least 0.08 | 86 | 29 | 10 | $23,750 |

I assumed each inspection costs $25, each failure costs $1,000 and a timely intervention avoids 60% of the loss. Each flagged failure still costs $400. Under those assumptions, the 58 extra checks cost $1,450 and the three additional catches avoid $1,800. The advantage is only **$350**.

At $75 per inspection and 20% loss avoidance, the same rule costs $650 more than skipping checks. I would measure the actual cost of a check and how often an intervention helps before changing a maintenance schedule.

![Inspection trade-offs and the five inputs that most influenced the model](reports/inspection.png)

## How the comparison works

1. Keep the file in order. Train on the first 6,000 rows, choose a model and cutoff on the next 2,000, then evaluate once on the last 2,000. Row order is a stand-in for separate batches. The data has no field timestamps.
2. Use temperature difference, rotational speed, torque, wear and product type. Calculate power from speed and torque. Exclude IDs and all five diagnostic flags because those flags reveal the outcome.
3. Compare logistic regression, random forest and XGBoost. The [validation costs](reports/validation.csv) favoured the random forest by only $25 over XGBoost. The selected model achieved 0.762 average precision on the final batch, a measure of how well it ranks failures near the top.
4. Use [SHAP values](reports/importance.csv) to check which readings moved model scores most. Speed ranked first. A model explanation alone cannot establish the physical cause of a failure.

## Data and reproduction

[UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) · [Original ZIP](https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip) · [All four policies](reports/policies.csv)

The original synthetic CSV is included. Credit to S. Matzka (2020), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The inspection prices and intervention effects are assumptions for this exercise.

In the project folder, use Python 3.12 and choose **Run All Cells** in JupyterLab.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m pytest -q
python -m jupyterlab analysis.ipynb
```
