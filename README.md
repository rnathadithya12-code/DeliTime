# FoodPredict

### Estimate delivery times. Compare models. Make better-informed decisions.

FoodPredict is an interactive machine-learning dashboard that estimates food delivery duration from historical order data. Explore the dataset, benchmark regression models on a shared test split, and try a prediction with order details.

**Made by Adithya R Nath, Dito Dileep and Shreya Medimi**

## Screenshots

**Dataset overview**

![FoodPredict dataset overview](screenshots/foodpredict-overview.png)

**Model comparison**

![FoodPredict model comparison dashboard](screenshots/foodpredict-dashboard.png)

## Highlights

- Compare Ridge, Random Forest, Extra Trees, Histogram Gradient Boosting, Voting, and Stacking models.
- Review MAE, RMSE, and R² on the same held-out test data.
- Explore actual-versus-predicted results and the model leaderboard.
- Estimate delivery time from order details and export a fitted model.
- Upload another CSV and choose a numeric target column.

## Get started

**Requirements:** Windows and Python 3.10 or newer.

1. Clone or download this repository.
2. Double-click `Start FoodPredict.bat`.
3. On first launch, the script creates a local virtual environment and installs the dependencies.
4. Open the local Streamlit address shown in the terminal (usually `http://localhost:8501`).
5. Select **Train and compare models** in the sidebar. Disable stacking for a quicker first run.

You can also start the app from a terminal:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## How it works

The app cleans missing and categorical values within each model pipeline, derives approximate straight-line distance and order date/time features, then compares models using one reproducible train/test split. Row IDs, delivery partner IDs, and pickup time are excluded; pickup time is not known when an order is first placed.

The included dataset has 36,467 rows and uses `Time_taken (min)` as its default target. Adjust the test-set size and random seed in the sidebar to explore different evaluation runs.

## Project structure

```text
.
├── app.py
├── foodpredict_models.py
├── requirements.txt
├── Start FoodPredict.bat
├── data/
│   └── food_delivery_train.csv
└── screenshots/
    ├── foodpredict-overview.png
    └── foodpredict-dashboard.png
```

## Notes

- This is a local demonstration using historical data; it does not use live traffic, road routing, or delivery tracking.
- Distance is calculated as straight-line distance, not road distance.
- Scores depend on the data, split, and random seed. Reference scores from an earlier experiment are labeled separately because their original evaluation settings are unknown.
- Model training can take several minutes, especially with stacking enabled.
