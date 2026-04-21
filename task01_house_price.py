import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 1. DYNAMIC PATH SETUP
script_dir = os.path.dirname(__file__)
file_path = os.path.join(script_dir, 'house_price.csv')

# 2. LOAD DATA
try:
    df = pd.read_csv(file_path)
    print("Level 5: House Price Dataset Loaded Successfully!")
    
    # Clean column names for consistency
    df.columns = df.columns.str.strip().str.lower()
except FileNotFoundError:
    print(f"Error: Could not find 'house_price.csv' at {file_path}")
    sys.exit()

# 3. IDENTIFY PRICE-DRIVING FACTORS (Correlation)
# Filter for numeric columns to perform mathematical correlation
numeric_df = df.select_dtypes(include=['number'])
correlation_matrix = numeric_df.corr()

# 4. ANOMALY DETECTION (Outlier Analysis using IQR)
# We find houses that are priced significantly higher or lower than the norm
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

anomalies = df[(df['price'] < lower_bound) | (df['price'] > upper_bound)]

print("\n--- Statistical Report ---")
print(f"Total Properties: {len(df)}")
print(f"Number of Price Anomalies Detected: {len(anomalies)}")
print(f"Percentage of Outliers: {(len(anomalies)/len(df))*100:.2f}%")

# 5. VISUALIZATION
plt.figure(figsize=(16, 6))

# Subplot 1: Price Distribution with KDE
plt.subplot(1, 2, 1)
sns.histplot(df['price'], kde=True, color='teal')
plt.title('Distribution of House Prices')

# Subplot 2: Relationship Analysis (Price vs Living Area)
plt.subplot(1, 2, 2)
sns.scatterplot(x='sqft_living', y='price', data=df, alpha=0.4, color='darkblue')
plt.title('Impact of Living Area on Price')

plt.tight_layout()
plt.show()

# Heatmap for Feature Correlation
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu', fmt=".2f")
plt.title('Feature Correlation: Identifying Price Drivers')
plt.show()

# 6. PREDICTIVE INSIGHT
top_driver = correlation_matrix['price'].sort_values(ascending=False).index[1]
print(f"\n--- Predictive Insight ---")
print(f"The strongest statistical driver for house price is: '{top_driver}'")