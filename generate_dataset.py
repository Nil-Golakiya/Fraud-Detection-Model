import pandas as pd
import random
import string

# --- Configuration ---
countries = ["India","USA","UK","France","Germany","Japan","Brazil","Australia"]
num_rows = 1000

# --- Synthetic Data Generation ---
def random_email(idx):
    return f"user{idx}@example.com"

data = []
for i in range(1, num_rows+1):
    order_id = f"ORD{str(i).zfill(4)}"
    email = random_email(i)
    billing_country = random.choice(countries)
    shipping_country = random.choice(countries)
    amount = round(random.uniform(20, 500), 2)
    is_first_time = random.choice([0, 1])
    payment_avs = random.choice(["pass", "fail"])
    payment_cvv = random.choice(["pass", "fail"])
    recent_orders = random.randint(0, 10)
    chargeback = random.choices([0,1], weights=[0.60,0.40])[0]

    row = [
        order_id, email, billing_country, shipping_country,
        amount, is_first_time, payment_avs, payment_cvv,
        recent_orders, chargeback
    ]
    data.append(row)

# --- Create DataFrame ---
columns = [
    "order_id","customer_email","billing_country","shipping_country",
    "amount","is_first_time_buyer","payment_avs_result",
    "payment_cvv_result","num_orders_last_7_days","chargeback_flag"
]
df = pd.DataFrame(data, columns=columns)

# --- Save CSV ---
output_file = "fraud_detection_synthetic_dataset.csv"
df.to_csv(output_file, index=False)
print(f"CSV file generated: {output_file}")