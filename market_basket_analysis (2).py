
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
# Change this path to wherever you saved the CSV
DATA_PATH = r"C:\Users\ADMIN\Downloads\archive (6)\Groceries_dataset.csv"

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())

# Basic cleaning
df["itemDescription"] = df["itemDescription"].str.strip().str.lower()
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
df = df.dropna(subset=["Date"])

# A "transaction" = everything one member bought on one day
df["TransactionID"] = df["Member_number"].astype(str) + "_" + df["Date"].astype(str)

# ---------------------------------------------------------------
# 2. TOP 15 MOST FREQUENTLY PURCHASED ITEMS
# ---------------------------------------------------------------
top_items = df["itemDescription"].value_counts().head(15)

plt.figure(figsize=(9, 6))
sns.barplot(x=top_items.values, y=top_items.index, hue=top_items.index,
            palette="viridis", legend=False)
plt.title("Top 15 Most Frequently Purchased Items", fontsize=14, fontweight="bold")
plt.xlabel("Number of Purchases")
plt.ylabel("Item")
plt.tight_layout()
plt.savefig("01_top_items.png")
plt.show()

# ---------------------------------------------------------------
# 3. BASKET SIZE DISTRIBUTION
# ---------------------------------------------------------------
basket_sizes = df.groupby("TransactionID")["itemDescription"].count()

plt.figure(figsize=(8, 5))
sns.histplot(basket_sizes, bins=range(1, basket_sizes.max() + 2), color="steelblue", edgecolor="black")
plt.title("Distribution of Basket Sizes", fontsize=14, fontweight="bold")
plt.xlabel("Number of Items per Transaction")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("02_basket_size_distribution.png")
plt.show()

print("\nAverage basket size:", round(basket_sizes.mean(), 2))
print("Max basket size:", basket_sizes.max())

# ---------------------------------------------------------------
# 4. PURCHASES OVER TIME (MONTHLY TREND)
# ---------------------------------------------------------------
monthly_sales = df.set_index("Date").resample("M")["itemDescription"].count()

plt.figure(figsize=(10, 5))
monthly_sales.plot(marker="o", color="darkorange")
plt.title("Monthly Purchase Volume Over Time", fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Number of Items Purchased")
plt.tight_layout()
plt.savefig("03_monthly_trend.png")
plt.show()

# ---------------------------------------------------------------
# 5. DAY-OF-WEEK PURCHASE PATTERN
# ---------------------------------------------------------------
df["DayOfWeek"] = df["Date"].dt.day_name()
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
day_counts = df["DayOfWeek"].value_counts().reindex(day_order)

plt.figure(figsize=(8, 5))
sns.barplot(x=day_counts.index, y=day_counts.values, hue=day_counts.index,
            palette="mako", legend=False)
plt.title("Purchases by Day of Week", fontsize=14, fontweight="bold")
plt.xlabel("Day")
plt.ylabel("Number of Items Purchased")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("04_day_of_week.png")
plt.show()

# ---------------------------------------------------------------
# 6. PREP FOR APRIORI: BUILD ONE-HOT ENCODED BASKET TABLE
# ---------------------------------------------------------------
# To keep runtime fast, restrict to the top N items
N_TOP_ITEMS = 50
top_n_items = df["itemDescription"].value_counts().head(N_TOP_ITEMS).index
df_filtered = df[df["itemDescription"].isin(top_n_items)]

transactions = df_filtered.groupby("TransactionID")["itemDescription"].apply(list).tolist()

te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)
basket_df = pd.DataFrame(te_array, columns=te.columns_)

# ---------------------------------------------------------------
# 7. APRIORI - FREQUENT ITEMSETS & ASSOCIATION RULES
# ---------------------------------------------------------------
frequent_itemsets = apriori(basket_df, min_support=0.005, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
rules = rules.sort_values("lift", ascending=False)

print("\nTop 10 Association Rules by Lift:")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))

# ---------------------------------------------------------------
# 8. ITEM CO-OCCURRENCE HEATMAP (TOP 15 ITEMS)
# ---------------------------------------------------------------
top_15_items = df["itemDescription"].value_counts().head(15).index
co_matrix = basket_df[[c for c in top_15_items if c in basket_df.columns]]
co_occurrence = co_matrix.T.dot(co_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(co_occurrence, annot=True, fmt="d", cmap="YlGnBu")
plt.title("Item Co-occurrence Heatmap (Top 15 Items)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("05_co_occurrence_heatmap.png")
plt.show()

# ---------------------------------------------------------------
# 9. TOP ASSOCIATION RULES: SUPPORT vs CONFIDENCE (sized/colored by LIFT)
# ---------------------------------------------------------------
plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    rules["support"], rules["confidence"],
    c=rules["lift"], cmap="plasma", s=80, edgecolor="black"
)
plt.colorbar(scatter, label="Lift")
plt.title("Association Rules: Support vs Confidence (colored by Lift)", fontsize=14, fontweight="bold")
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.tight_layout()
plt.savefig("06_rules_scatter.png")
plt.show()

print("\nAll visualizations saved as PNG files in the current directory.")
