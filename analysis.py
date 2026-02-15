from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd

# -----------------------------
# Load dataset (Correct way)
# -----------------------------
transactions = []

with open("groceries.csv", "r") as file:
    for line in file:
        items = line.strip().split(",")
        transactions.append(items)

print("Total Transactions:", len(transactions))
print("Sample Transaction:", transactions[0])

# -----------------------------
# One-hot encoding
# -----------------------------
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)

df = pd.DataFrame(te_array, columns=te.columns_)

print("Dataset shape:", df.shape)

# -----------------------------
# Apriori
# -----------------------------
frequent_itemsets = apriori(df, min_support=0.02, use_colnames=True)

print("Frequent Itemsets Found:", frequent_itemsets.shape[0])

# -----------------------------
# Association Rules
# -----------------------------
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
rules = rules.sort_values(by="confidence", ascending=False)

print("\nTop 10 Rules:\n")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10))

rules.to_csv("association_rules.csv", index=False)
print("\n✅ Rules saved to association_rules.csv")

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_products(cart_items):
    cart_items = set(cart_items)

    filtered_rules = rules[rules["antecedents"].apply(lambda x: cart_items.issubset(x))]

    if filtered_rules.empty:
        return "No recommendation found."

    return filtered_rules.sort_values(by="lift", ascending=False).head(5)[
        ["antecedents", "consequents", "confidence", "lift"]
    ]

# Test
print("\n🛒 Example Recommendation:")
print(recommend_products(["milk", "bread"]))
