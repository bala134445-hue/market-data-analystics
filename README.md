# Market Basket Analysis — Task 4: Visualizing Purchase Patterns

Data Analytics Internship — Task 4

## Overview

This project analyzes grocery transaction data to uncover purchase patterns
and item associations using **Market Basket Analysis (Apriori algorithm)**.
It produces six visualizations covering item popularity, basket composition,
time trends, and product associations.

## Dataset

**Groceries Dataset** (Kaggle)
🔗 https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset

| Column           | Description                              |
|------------------|-------------------------------------------|
| `Member_number`  | Unique ID of the customer                |
| `Date`           | Date of purchase                         |
| `itemDescription` | Name of the item purchased              |

Download `Groceries_dataset.csv` and place it in the same folder as the
script (or update the `DATA_PATH` variable inside the script).

## Setup

```bash
pip install pandas matplotlib seaborn mlxtend
```

## Run

```bash
python market_basket_analysis.py
```

The script will print summary stats and the top association rules to the
console, and save 6 PNG charts to the working directory.

## What the script does

1. **Load & clean data** — lowercases item names, parses dates, drops invalid rows
2. **Build transactions** — groups items into "baskets" (all items one member bought on one day)
3. **Run Apriori** — finds frequent itemsets and association rules (support, confidence, lift)
4. **Generate visualizations**

## Output charts

| File                              | Chart                                              |
|-----------------------------------|-----------------------------------------------------|
| `01_top_items.png`               | Top 15 most frequently purchased items (bar chart)   |
| `02_basket_size_distribution.png`| Distribution of items per transaction (histogram)    |
| `03_monthly_trend.png`           | Purchase volume over time, monthly (line chart)       |
| `04_day_of_week.png`             | Purchase volume by day of week (bar chart)            |
| `05_co_occurrence_heatmap.png`   | Co-occurrence of top 15 items (heatmap)               |
| `06_rules_scatter.png`           | Association rules: support vs confidence, colored by lift (scatter plot) |

## Key concepts used

- **Support** — how frequently an itemset appears across all transactions
- **Confidence** — likelihood of buying item B given item A was bought
- **Lift** — how much more likely B is bought with A, compared to chance
  (lift > 1 means a positive association)

## Notes / things to tweak

- `N_TOP_ITEMS = 50` in the script limits Apriori to the 50 most common
  items to keep runtime fast. Increase it for a deeper search (slower).
- `min_support=0.005` and `min_threshold=1.0` (on lift) control how many
  rules get generated — lower `min_support` to surface more (rarer) rules.
- Date parsing uses `dayfirst=True` (DD/MM/YYYY). If your CSV uses
  MM/DD/YYYY, remove that argument.

## Possible next steps

- Filter to a specific time period or customer segment
- Increase `N_TOP_ITEMS` for a more complete rule set
- Export `frequent_itemsets` and `rules` to CSV for a written report
- Build a network graph of item associations (e.g. using `networkx`)
