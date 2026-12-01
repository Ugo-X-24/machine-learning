"""
Simple Customer Grouping (no installs needed - pure Python)

Reads shop_customers.csv (kept in the same folder as this script) with columns:
    customer_id, age, gender, annual_income_k, spending_score,
    visits_per_month, avg_basket_value, loyalty_years

Writes:
    customer_groups.csv   - one row per customer with their group
    customer_groups.js    - the same results, read by index.html
Run it, then open index.html in your browser.
"""

import csv
import json
import os

# ---------- Settings you can change ----------
FOLDER = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(FOLDER, "shop_customers.csv")
OUTPUT_FILE = os.path.join(FOLDER, "customer_groups.csv")
JS_FILE = os.path.join(FOLDER, "customer_groups.js")
HIGH_INCOME = 60       # annual income (in thousands) at or above this = high income
HIGH_SCORE = 60        # spending score at or above this = big spender
LOW_SCORE = 40         # spending score below this = low spender
LOYAL_YEARS = 5        # customers for this many years or more get a Loyal tag
# ---------------------------------------------


def load_customers():
    """Return a list of customer dictionaries from the CSV file."""
    if not os.path.exists(INPUT_FILE):
        raise SystemExit(f"Could not find {INPUT_FILE}. "
                         "Put shop_customers.csv next to this script.")
    customers = []
    with open(INPUT_FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            customers.append({
                "customer_id": row["customer_id"].strip(),
                "age": int(float(row["age"])),
                "gender": row["gender"].strip(),
                "income": float(row["annual_income_k"]),
                "score": float(row["spending_score"]),
                "visits": float(row["visits_per_month"]),
                "basket": float(row["avg_basket_value"]),
                "years": float(row["loyalty_years"]),
            })
    return customers


def group_customer(c):
    """Decide which group a customer belongs to."""
    rich = c["income"] >= HIGH_INCOME
    if rich and c["score"] >= HIGH_SCORE:
        return "VIP"                 # high income, high spending
    if not rich and c["score"] >= HIGH_SCORE:
        return "Enthusiast"          # modest income, loves to spend
    if rich and c["score"] < LOW_SCORE:
        return "Potential"           # high income, spends little - room to grow
    if not rich and c["score"] < LOW_SCORE:
        return "Budget"              # modest income, spends little
    return "Regular"                 # everyone in the middle


def main():
    customers = load_customers()

    results = []
    for c in customers:
        c["group"] = group_customer(c)
        c["loyal"] = c["years"] >= LOYAL_YEARS
        results.append(c)

    # Show the results
    print(f"{'Customer':<10}{'Income':>8}{'Score':>7}{'Visits':>8}{'Basket':>9}  Group")
    print("-" * 52)
    for c in sorted(results, key=lambda c: (c["group"], c["customer_id"])):
        print(f"{c['customer_id']:<10}{c['income']:>8}{c['score']:>7}"
              f"{c['visits']:>8}{c['basket']:>9}  {c['group']}")

    # Count customers in each group
    print("\nCustomers per group:")
    counts = {}
    for c in results:
        counts[c["group"]] = counts.get(c["group"], 0) + 1
    for group, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {group}: {count}")

    # Save to a file you can open in Excel
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["customer_id", "age", "gender", "annual_income_k",
                         "spending_score", "visits_per_month",
                         "avg_basket_value", "loyalty_years", "group"])
        for c in results:
            writer.writerow([c["customer_id"], c["age"], c["gender"], c["income"],
                             c["score"], c["visits"], c["basket"], c["years"],
                             c["group"]])
    print(f"\nSaved to {OUTPUT_FILE}")

    # Save the same data for the web page (index.html)
    settings = {"HIGH_INCOME": HIGH_INCOME, "HIGH_SCORE": HIGH_SCORE,
                "LOW_SCORE": LOW_SCORE, "LOYAL_YEARS": LOYAL_YEARS}
    with open(JS_FILE, "w", encoding="utf-8") as f:
        f.write("const SETTINGS = " + json.dumps(settings) + ";\n")
        f.write("const CUSTOMERS = " + json.dumps(results) + ";\n")
    print(f"Saved to {JS_FILE}  (open index.html to see the page)")


main()
