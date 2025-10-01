import pandas as pd
from faker import Faker
import random
from datetime import datetime, timedelta

def generate_medical_store_data(num_records=50000, num_unique_customers=5000):
    fake = Faker('en_GB') # Using en_GB for UK context

    # --- Create a pool of unique customers first ---
    customer_pool = []
    for i in range(num_unique_customers):
        customer_pool.append({
            "customer_id": f"CUST{i:05d}", # Unique customer ID (e.g., CUST00001)
            "customer_name": fake.name(),
            "customer_email": fake.email(),
        })
    # ------------------------------------------------

    products = {
        "Paracetamol 500mg": {"category": "Pain Relief", "base_price": 2.50, "prescription_needed": False},
        "Ibuprofen 200mg": {"category": "Pain Relief", "base_price": 3.20, "prescription_needed": False},
        "Amoxicillin 250mg": {"category": "Antibiotics", "base_price": 15.00, "prescription_needed": True},
        "Ventolin Inhaler": {"category": "Respiratory", "base_price": 12.00, "prescription_needed": True},
        "Multivitamin Tablets": {"category": "Supplements", "base_price": 8.00, "prescription_needed": False},
        "Vitamin C Tablets": {"category": "Supplements", "base_price": 6.50, "prescription_needed": False},
        "Bandages (Assorted)": {"category": "First Aid", "base_price": 4.00, "prescription_needed": False},
        "Antiseptic Wipes": {"category": "First Aid", "base_price": 3.50, "prescription_needed": False},
        "Cough Syrup (Adult)": {"category": "Cough & Cold", "base_price": 7.80, "prescription_needed": False},
        "Sudafed Decongestant": {"category": "Cough & Cold", "base_price": 6.20, "prescription_needed": False},
        "Nurofen for Children": {"category": "Paediatric", "base_price": 5.50, "prescription_needed": False},
        "Laxatives (Gentle)": {"category": "Digestive Health", "base_price": 9.00, "prescription_needed": False},
        "Blood Pressure Monitor": {"category": "Medical Devices", "base_price": 45.00, "prescription_needed": False},
        "Thermometer (Digital)": {"category": "Medical Devices", "base_price": 15.00, "prescription_needed": False},
        "Glucose Test Strips": {"category": "Diabetes Care", "base_price": 25.00, "prescription_needed": True},
        "Insulin Syringes": {"category": "Diabetes Care", "base_price": 18.00, "prescription_needed": True},
        "Zinc Supplements": {"category": "Supplements", "base_price": 10.50, "prescription_needed": False},
        "Probiotic Capsules": {"category": "Digestive Health", "base_price": 22.00, "prescription_needed": False},
    }

    data = []
    start_date = datetime.now() - timedelta(days=730) # 2 years of data

    for _ in range(num_records):
        product_name = random.choice(list(products.keys()))
        product_info = products[product_name]
        category = product_info["category"]
        price = round(random.uniform(product_info["base_price"] * 0.9, product_info["base_price"] * 1.1), 2)
        quantity = random.randint(1, 3)
        prescription_needed = product_info["prescription_needed"]
        
        transaction_date = fake.date_time_between(start_date=start_date, end_date='now')
        expiry_date = transaction_date + timedelta(days=random.randint(365, 1095))
        
        # Select a random customer from the pre-generated pool
        customer = random.choice(customer_pool)
        customer_id = customer["customer_id"]
        customer_name = customer["customer_name"]
        customer_email = customer["customer_email"]
        
        transaction_id = fake.uuid4()

        # *** NEW: Add a random stock level for each item ***
        stock_remaining = random.randint(0, 150)

        data.append({
            "transaction_id": transaction_id,
            "date": transaction_date,
            "product_name": product_name,
            "category": category,
            "price": price,
            "quantity": quantity,
            "total_sale": round(price * quantity, 2),
            "prescription_needed": prescription_needed,
            "expiry_date": expiry_date,
            "customer_id": customer_id,
            "customer_name": customer_name,
            "customer_email": customer_email,
            "store_location": random.choice(["Central London", "Manchester North", "Birmingham East", "Glasgow West"]),
            "payment_method": random.choice(["Credit Card", "Cash", "Online Payment", "Insurance"]),
            "stock_remaining": stock_remaining  # *** Add the new column to the data ***
        })

    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    print("Generating simulated medical store data with stock levels...")
    simulated_df = generate_medical_store_data(num_records=50000, num_unique_customers=5000)
    
    # *** IMPORTANT: Use a new file name for the updated data ***
    output_file = "simulated_medical_store_data_updated.csv"
    simulated_df.to_csv(output_file, index=False)
    print(f"Simulated data with stock levels saved to {output_file} with {len(simulated_df)} records.")

