from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load both Excel sheets
print("Loading Excel sheets...")

df1 = pd.read_excel(RAW_FILE, sheet_name="Year 2009-2010")
df2 = pd.read_excel(RAW_FILE, sheet_name="Year 2010-2011")

df = pd.concat([df1, df2], ignore_index=True)

print("Original rows:", len(df))

# 2. Remove exact duplicate rows
df = df.drop_duplicates().copy()
print("Rows after removing duplicates:", len(df))

# 3. Convert data types
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# 4. Remove invalid essential values
df = df.dropna(subset=["InvoiceDate", "Quantity", "Price"]).copy()

# 5. Exclude negative prices
df = df[df["Price"] >= 0].copy()

# 6. Calculate transaction revenue
df["Sales"] = df["Quantity"] * df["Price"]

# 7. Classify sales and returns
df["Transaction_Type"] = "Sale"
df.loc[df["Quantity"] < 0, "Transaction_Type"] = "Return"

# 8. Save cleaned transaction data
cleaned_file = OUTPUT_DIR / "cleaned_transactions.csv"
df.to_csv(cleaned_file, index=False)

# 9. Create monthly sales summary
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly = df.groupby("Month").agg(
    Gross_Sales=("Sales", lambda x: x[df.loc[x.index, "Quantity"] > 0].sum()),
    Returns_Value=("Sales", lambda x: abs(x[df.loc[x.index, "Quantity"] < 0].sum())),
    Net_Sales=("Sales", "sum"),
    Transaction_Rows=("Invoice", "count")
).reset_index()

monthly_file = OUTPUT_DIR / "monthly_sales.csv"
monthly.to_csv(monthly_file, index=False)

# 10. Display results
print("\nCleaning completed successfully!")
print("Final transaction rows:", len(df))
print("Date range:", df["InvoiceDate"].min(), "to", df["InvoiceDate"].max())
print("\nTransaction types:")
print(df["Transaction_Type"].value_counts())
print("\nMonthly sales preview:")
print(monthly.head(10).to_string(index=False))

print("\nSaved files:")
print(cleaned_file)
print(monthly_file)
