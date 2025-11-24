
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
# from sklearn.linear_model import LinearDiscriminantAnalysis as LDA, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn import metrics
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import warnings

# Suppress all warnings
warnings.filterwarnings("ignore")

# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

# Load the dataset
df = pd.read_csv('Bank_Transaction_Fraud_Detection.csv')
df.head()

df.info()

df.shape

df.duplicated().sum()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 2 - Data Preprocessing</strong></h2>
</div>
"""

# Checking for missing values
print("Missing NULL values in the dataset:")
print(df.isnull().sum())
print("-"*80)
print("Missing N/A values in the dataset:")
print(df.isna().sum())

styled_desc = (
    desc.sort_values(by=['type', 'null'])
    .style
    .background_gradient(cmap='Purples')
    .bar(subset=['mean'], color='#b19cd9')   # lavender
    .bar(subset=['max'], color='#6a0dad')    # deep purple
    .bar(subset=['min'], color='#d8bfd8')    # thistle
)

styled_desc

# Get a list of categorical columns in the dataframe
categorical_columns = df.select_dtypes(include=['object']).columns

# Check the unique values and their counts for each categorical column
for col in categorical_columns:
    print(f"Column: {col}")
    print("-" * 25)
    print(f"Unique values: {df[col].nunique()}")
    print(f"Unique values sample: {df[col].unique()[:10]}")  # Display a sample of unique values
    print("-" * 50)

# If a column has only one unique value, it won't be useful for prediction.
single_value_columns = [col for col in df.columns if df[col].nunique() == 1]
print("Columns with only one unique value:", single_value_columns)

# Dropping columns with one unique value
df = df.drop(columns=single_value_columns)

# Checking columns after dropping one unique columns
df.columns

# Drop the columns which are not useful for the model evaluation
df = df.drop(columns=['Customer_Contact', 'Customer_Email', 'Customer_Name', 'Customer_ID', 'Transaction_ID', 'Merchant_ID'])
print(df.shape)

# Checking columns after dropping not useful columns
df.columns

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 3 - Exploratory Data Analysis (EDA)</strong></h2>
</div>

<div style="
    background: linear-gradient(45deg,
        #d6eaf8,
        #f2f4f4 20%,
        #ffe5b4 40%,
        #ffffcc 60%,
        #d1f2eb 80%,
        #f3e5f5 100%
    );
    padding: 20px;
    margin: 20px 0;
    border-radius: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    font-family: Arial, sans-serif;
    color: #333;
    text-align: center;
">
    <h3><strong>EDA for Numerical Columns</strong></h3>
</div>
"""

# For numerical columns, we'll fill missing values with the median of each column
numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())

print(numerical_columns)

# Create a figure with 2 subplots in a horizontal row
fig, axes = plt.subplots(1, 2, figsize=(15, 6))  # 1 row, 2 columns

# KDE plot with purple fill
sns.kdeplot(df["Is_Fraud"], fill=True, color='#6a0dad', ax=axes[0])
axes[0].set_title('Target Variable Distribution', color='#6a0dad')
axes[0].set_xlabel('Is_Fraud', color='#6a0dad')
axes[0].set_ylabel('Density', color='#6a0dad')

# Count plot with purple bars
sns.countplot(x='Is_Fraud', data=df, ax=axes[1], palette=['#d8bfd8', '#6a0dad'])
axes[1].set_title('Fraudulent Transactions Count', color='#6a0dad')
axes[1].set_xlabel('Is_Fraud', color='#6a0dad')
axes[1].set_ylabel('Count', color='#6a0dad')

# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

for col in numerical_columns:
    plt.figure(figsize=(10, 6))

    sns.boxplot(
        x=df[col],
        color='#9370DB',  # Medium purple fill
        boxprops=dict(color='#6a0dad'),     # Box edge
        whiskerprops=dict(color='#6a0dad'), # Whiskers
        capprops=dict(color='#6a0dad'),     # Caps
        medianprops=dict(color='black'),    # Median line
        flierprops=dict(markerfacecolor='#ba55d3', marker='o', markersize=5, linestyle='none')  # Outliers
    )

    plt.title(f'Distribution of {col}', color='#6a0dad')
    plt.xlabel(col, color='#6a0dad')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8,
        #f2f4f4 20%,
        #ffe5b4 40%,
        #ffffcc 60%,
        #d1f2eb 80%,
        #f3e5f5 100%
    );
    padding: 20px;
    margin: 20px 0;
    border-radius: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    font-family: Arial, sans-serif;
    color: #333;
    text-align: center;
">
    <h3><strong>EDA for Categorical Columns</strong></h3>
</div>

"""

# For categorical columns, we'll fill missing values with the mode (most frequent category)
categorical_columns = df.select_dtypes(include=['object']).columns
for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print(categorical_columns)

# Create a figure with 2 subplots in a horizontal row
fig, axes = plt.subplots(1, 2, figsize=(20, 6))

# Histogram for the 'Age' column with purple tones
sns.histplot(df['Age'], kde=True, ax=axes[0], color='#9370DB')  # Medium purple
axes[0].set_title('Age Distribution', color='#6a0dad')
axes[0].set_xlabel('Age', color='#6a0dad')
axes[0].set_ylabel('Frequency', color='#6a0dad')

# Count plot for the 'Gender' column with purple palette
sns.countplot(x='Gender', data=df, ax=axes[1], palette=['#d8bfd8', '#6a0dad'])  # Light & deep purple
axes[1].set_title('Gender Distribution', color='#6a0dad')
axes[1].set_xlabel('Gender', color='#6a0dad')
axes[1].set_ylabel('Count', color='#6a0dad')

# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

# Number of charts per row
num_cols = 3
num_rows = 2  # Adjust as needed

# Create subplots
fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, num_rows * 6))
axes = axes.flatten()

# Define a purple color palette
purple_palette = ['#d8bfd8', '#dda0dd', '#ba55d3', '#9370db', '#8a2be2', '#6a0dad', '#4b0082']

ax_index = 0
for col in categorical_columns:
    unique_values = df[col].nunique()
    if unique_values < 10:
        value_counts = df[col].value_counts()
        labels = value_counts.index
        sizes = value_counts.values

        ax = axes[ax_index]
        # Use purple palette (sliced to match number of unique values)
        ax.pie(
            sizes,
            labels=labels,
            autopct='%1.1f%%',
            colors=purple_palette[:len(labels)],
            startangle=140
        )
        ax.set_title(f'{col} Distribution', color='#6a0dad')  # Purple title
        ax_index += 1

# Turn off unused subplots
for i in range(ax_index, len(axes)):
    axes[i].axis('off')

# Final layout adjustments
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# Filter categorical columns with less than 20 unique values
categorical_cols = df.select_dtypes(include=['object']).columns
categorical_cols = [col for col in categorical_cols if df[col].nunique() < 20]

# Set the number of charts per row and rows
num_cols = 3  # Number of charts per row
num_rows = 2  # Number of rows

# Calculate the total number of subplots needed
total_plots = len(categorical_cols)

# Create a figure with the appropriate number of rows and columns
plt.figure(figsize=(15, 5 * num_rows))

# Plot the count plots for the filtered categorical columns
for i, col in enumerate(categorical_cols):
    plt.subplot(num_rows, num_cols, i + 1)
    sns.countplot(data=df, x=col, hue='Is_Fraud')
    plt.title(f'Fraud by {col}')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Calculate churn rate by categories
print("\Fraud Rate by Categories:")
for col in categorical_cols:
    print(f"\n{col} Analysis:")
    print(df.groupby(col)['Is_Fraud'].mean().round(3) * 100)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 4 - Convert Date Time Columns to Numerical Columns</strong></h2>
</div>

Convert 'Transaction_Date' and 'Transaction_Time' to datetime
"""

df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'], format='%d-%m-%Y')
df['Transaction_Time'] = pd.to_datetime(df['Transaction_Time'], format='%H:%M:%S')

# Extract new features from 'Transaction_Date' and 'Transaction_Time'
df['Transaction_Day'] = df['Transaction_Date'].dt.day
df['Transaction_Month'] = df['Transaction_Date'].dt.month
df['Transaction_Year'] = df['Transaction_Date'].dt.year
df['Transaction_Hour'] = df['Transaction_Time'].dt.hour
df['Transaction_Minute'] = df['Transaction_Time'].dt.minute
df['Transaction_Second'] = df['Transaction_Time'].dt.second

# Drop 'Transaction_Date' and 'Transaction_Time' columns after feature extraction
df = df.drop(columns=['Transaction_Date', 'Transaction_Time'])

# If a column has only one unique value, it won't be useful for prediction.
single_value_cols = [col for col in df.columns if df[col].nunique() == 1]
print("Columns with only one unique value:", single_value_columns)

# Dropping columns with one unique value
df = df.drop(columns=single_value_cols)

# For numerical columns, updating after conversion
numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
print("Numerical Columns ::", numerical_columns)
print("-"*50)
# For categorical columns, updating after conversion
categorical_columns = df.select_dtypes(include=['object']).columns
print("Categorical Columns ::", categorical_columns)

df.head()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 5 - Encode Categorical Features</strong></h2>
</div>
"""

# Initializing the LabelEncoder
label_encoder = LabelEncoder()

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

df.head()

df.info()

df.nunique()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 6 - EDA after Label Encoder</strong></h2>
</div>
"""

import matplotlib.pyplot as plt
import seaborn as sns

# Filter numerical columns with less than 20 unique values
numerical_features = df.select_dtypes(include=['float64', 'int64']).columns
numerical_features = [col for col in numerical_features if df[col].nunique() < 200]

# Set the number of charts per row
num_cols = 2  # Number of charts per row

# Calculate the number of rows needed based on the number of features
num_rows = (len(numerical_features) + num_cols - 1) // num_cols  # Ensures enough rows

# Create a figure with the appropriate number of rows and columns
plt.figure(figsize=(15, 5 * num_rows))

# Define a purple color palette
purple_palette = ['#d8bfd8', '#6a0dad']  # Light purple and dark purple for hue='Is_Fraud'

# Plot the histograms for the filtered numerical columns
for i, feature in enumerate(numerical_features):
    plt.subplot(num_rows, num_cols, i + 1)
    sns.histplot(data=df, x=feature, hue='Is_Fraud', bins=30, palette=purple_palette)
    plt.title(f'{feature} Distribution by Churn Status', color='#6a0dad')  # Purple title
    plt.xlabel(feature, color='#6a0dad')  # Purple x-axis labels
    plt.ylabel('Frequency', color='#6a0dad')  # Purple y-axis labels
    plt.xticks(color='#6a0dad')  # Purple x-tick labels
    plt.yticks(color='#6a0dad')  # Purple y-tick labels

plt.tight_layout()
plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 7 - Visualize Fraud Patterns and Distribution of Features</strong></h2>
</div>
"""

import matplotlib.pyplot as plt
import seaborn as sns

# Create a figure with 2 subplots in a horizontal row
fig, axes = plt.subplots(1, 2, figsize=(15, 6))  # 1 row, 2 columns

# KDE plot for the 'Is_Fraud' column (on the first subplot)
sns.kdeplot(df["Is_Fraud"], fill=True, ax=axes[0], color='#6a0dad')  # Purple KDE curve
axes[0].set_title('Target Variable Distribution', color='#6a0dad')  # Purple title
axes[0].set_xlabel('Is_Fraud', color='#6a0dad')  # Purple x-axis label
axes[0].set_ylabel('Density', color='#6a0dad')  # Purple y-axis label

# Count plot for the 'Is_Fraud' column (on the second subplot)
sns.countplot(x='Is_Fraud', data=df, ax=axes[1], palette=['#d8bfd8', '#6a0dad'])  # Purple color palette
axes[1].set_title('Fraudulent Transactions Count', color='#6a0dad')  # Purple title
axes[1].set_xlabel('Is_Fraud', color='#6a0dad')  # Purple x-axis label
axes[1].set_ylabel('Count', color='#6a0dad')  # Purple y-axis label

# Adjust layout to prevent overlap
plt.tight_layout()

# Show the plot
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# Visualize fraud transactions based on 'Transaction_Amount'
plt.figure(figsize=(12, 6))
sns.boxplot(x='Is_Fraud', y='Transaction_Amount', data=df, palette=['#d8bfd8', '#6a0dad'])  # Purple palette
plt.title("Transaction Amount vs Fraud/Non-Fraud", color='#6a0dad')  # Purple title
plt.xlabel('Fraud/Non-Fraud', color='#6a0dad')  # Purple x-axis label
plt.ylabel('Transaction Amount', color='#6a0dad')  # Purple y-axis label
plt.xticks(color='#6a0dad')  # Purple x-tick labels
plt.yticks(color='#6a0dad')  # Purple y-tick labels

# Show the plot
plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 8 - Plot Correlation Matrix to Understand Feature Relationships</strong></h2>
</div>
"""

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(14, 10))

# Calculate the correlation matrix
correlation_matrix = df.corr()

# Create a heatmap with a purple color palette
sns.heatmap(correlation_matrix, annot=True, cmap='Purples', fmt=".2f", linewidths=0.5)

# Add title and adjust label colors to purple
plt.title("Correlation Matrix", color='#6a0dad')  # Purple title
plt.xticks(color='#6a0dad')  # Purple x-tick labels
plt.yticks(color='#6a0dad')  # Purple y-tick labels

# Show the plot
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# Calculate correlation matrix for numerical columns
correlation_matrix = df.corr()

# Extract correlation with 'Is_Fraud' and drop 'Is_Fraud' itself
correlation_price = correlation_matrix['Is_Fraud'].sort_values(ascending=False).drop('Is_Fraud')

# Plot the heatmap for the correlation with 'Is_Fraud'
plt.figure(figsize=(8, 5))
sns.heatmap(correlation_price.to_frame(), annot=True, cmap='Purples', fmt='.2f', linewidths=0.5)

# Adjust title and labels to purple theme
plt.title('Correlation with Is_Fraud', color='#6a0dad')  # Purple title
plt.xticks(color='#6a0dad')  # Purple x-tick labels
plt.yticks(color='#6a0dad')  # Purple y-tick labels

# Show the plot
plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 9 - Feature Importance using Random Forest</strong></h2>
</div>
"""

rf = RandomForestClassifier(n_estimators=100, random_state=42)
X = df.drop(columns=['Is_Fraud'])
y = df['Is_Fraud']

print("Shape for X Dataframe: ", X.shape)
print("Columns for X Dataframe: ", X.columns)
print("-"*50)
print("Shape for y Dataframe: ", y.shape)

# Train the model
rf.fit(X, y)

# Get feature importances
feature_importances = pd.DataFrame(rf.feature_importances_, index=X.columns, columns=['importance'])
feature_importances = feature_importances.sort_values('importance', ascending=False)

# Plot feature importances with purple theme
plt.figure(figsize=(12, 8))
feature_importances.head(20).plot(
    kind='bar',
    figsize=(10, 6),
    color='#9370DB'  # Medium purple
)
plt.title("Top 20 Feature Importances", color='#6a0dad')  # Purple title
plt.xlabel("Features", color='#6a0dad')
plt.ylabel("Importance", color='#6a0dad')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 10 - Select Only Important Features</strong></h2>
</div>
"""

# Select features with importance greater than a threshold (e.g., 0.01)
important_features = feature_importances[feature_importances['importance'] > 0.01].index
X = df[important_features]
print("Shape for X Dataframe: ", X.shape)
print("Columns for X Dataframe: ", X.columns)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 11 - Perform PCA (Principal Component Analysis)</strong></h2>
</div>
"""

# If the number of features is large, PCA can help reduce dimensions
pca = PCA(n_components=2)  # Reducing to 2 components for visualization
X_pca = pca.fit_transform(X)

# Plot PCA results with purple theme
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='Purples', edgecolor='k', alpha=0.7)
plt.title("PCA of Important Features", color='#6a0dad')  # Purple title
plt.xlabel("Principal Component 1", color='#6a0dad')
plt.ylabel("Principal Component 2", color='#6a0dad')
cbar = plt.colorbar(scatter)
cbar.set_label('Fraud (1) vs Non-Fraud (0)', color='#6a0dad')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 12 - Train-test Split</strong></h2>
</div>
"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 13 - Feature Scaling</strong></h2>
</div>
"""

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 14 - Model Training and Evaluation</strong></h2>
</div>
"""

# Define models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'XGBoost': xgb.XGBClassifier(),
    'LightGBM': lgb.LGBMClassifier(),
    'CatBoost': cb.CatBoostClassifier(silent=True),
    'AdaBoost': AdaBoostClassifier(),
    'Bagging': BaggingClassifier(),
    'KNN': KNeighborsClassifier()
    # 'SVM (RBF)': SVC(kernel='rbf', probability=True),
    # 'SVM (Linear)': LinearSVC(),
    # 'GaussianNB': GaussianNB()
    # 'LDA': LDA(),
    # 'QDA': QuadraticDiscriminantAnalysis(),
    # 'Ridge Classifier': RidgeClassifier(),
}

# Define reduced parameter grids
param_grids = {
    'Logistic Regression': {
        'C': [0.1, 1],
        'solver': ['liblinear'],
        'penalty': ['l2']
    },
    'Decision Tree': {
        'max_depth': [5, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    },
    'Random Forest': {
        'n_estimators': [50, 100],
        'max_depth': [10],
        'min_samples_split': [2],
        'min_samples_leaf': [1]
    },
    'Gradient Boosting': {
        'n_estimators': [100],
        'learning_rate': [0.1],
        'max_depth': [5]
    },
    'XGBoost': {
        'n_estimators': [100],
        'learning_rate': [0.1],
        'max_depth': [5],
        'subsample': [0.8, 1.0]
    },
    'SVM (RBF)': {
        'C': [1, 10],
        'gamma': ['scale', 'auto']
    },
    'SVM (Linear)': {
        'C': [1, 10],
    },
    'LightGBM': {
        'n_estimators': [100],
        'learning_rate': [0.1],
        'max_depth': [3, 5],
    },
    'CatBoost': {
        'iterations': [100],
        'learning_rate': [0.1],
        'depth': [3, 5]
    },
    'KNN': {
        'n_neighbors': [3],
        'weights': ['uniform', 'distance']
    },
    'AdaBoost': {
        'n_estimators': [100],
        'learning_rate': [0.01, 0.1]
    },
    'Bagging': {
        'n_estimators': [100],
        'max_samples': [0.8, 1.0]
    },
    'LDA': {},
    'QDA': {},
    'Ridge Classifier': {
        'alpha': [0.1, 1]
    },
    'GaussianNB': {}
}

# Initialize an empty dictionary to store results
model_results = {}

# Handle class imbalance by computing class weights for each model that supports it
class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print("class_weight_dict: ", class_weight_dict)

# Handle SMOTE for class imbalance
smote = SMOTE(sampling_strategy='auto', random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

# Evaluate models with GridSearchCV
for model_name, model in models.items():
    print(f"Training model with GridSearchCV: {model_name}")

    # Get the parameter grid for the model
    param_grid = param_grids[model_name]

    # Modify model to include class weights where applicable
    if model_name in ['Logistic Regression', 'Random Forest', 'SVM (RBF)', 'SVM (Linear)']:
        # Assign class weights for models that support it
        if model_name == 'Logistic Regression':
            model = LogisticRegression(class_weight='balanced')
        elif model_name == 'Random Forest':
            model = RandomForestClassifier(class_weight='balanced')
        elif model_name in ['SVM (RBF)', 'SVM (Linear)']:
            model = SVC(probability=True, class_weight='balanced') if model_name == 'SVM (RBF)' else LinearSVC(class_weight='balanced')

    # Perform GridSearchCV with parallelism
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)

    # Fit the model with the best parameters using the resampled data
    grid_search.fit(X_train_smote, y_train_smote)

    # Get the best model and its parameters
    best_model = grid_search.best_estimator_
    print(f"Best parameters for {model_name}: {grid_search.best_params_}")

    # Predict on both train and test sets
    y_train_pred = best_model.predict(X_train_smote)
    y_test_pred = best_model.predict(X_test_scaled)

    # Store the results
    model_results[model_name] = {
        'train_accuracy': best_model.score(X_train_smote, y_train_smote),
        'test_accuracy': best_model.score(X_test_scaled, y_test),
        'y_test': y_test,
        'y_test_pred': y_test_pred,
        'classification_report': classification_report(y_test, y_test_pred),
        'roc_auc': roc_auc_score(y_test, best_model.predict_proba(X_test_scaled)[:, 1])
    }

    # Print results after all models are evaluated
    print("\nModel Evaluation Results:")
    print(f"Model: {model_results[model_name]}\n")
    print(f"Train Accuracy: {model_results[model_name]['train_accuracy']:.4f}")
    print(f"Test Accuracy: {model_results[model_name]['test_accuracy']:.4f}")
    print(f"ROC AUC: {model_results[model_name]['roc_auc']:.4f}\n")
    print(f"Classification Report:\n{model_results[model_name]['classification_report']}")
    print("-" * 80)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 15 - Displaying Evaluation Results for All Models</strong></h2>
</div>

"""

# # Print results after all models are evaluated
# print("\nModel Evaluation Results:")
# print(f"Model: {model_results[model_name]}\n")
# print(f"Train Accuracy: {model_results[model_name]['train_accuracy']:.4f}")
# print(f"Test Accuracy: {model_results[model_name]['test_accuracy']:.4f}")
# print(f"ROC AUC: {model_results[model_name]['roc_auc']:.4f}\n")
# print(f"Classification Report:\n{model_results[model_name]['classification_report']}")
# print("-" * 80)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8 0%,
        #d6eaf8 10%,
        #f2f4f4 10%,
        #f2f4f4 20%,
        #ffe5b4 20%,
        #ffe5b4 30%,
        #ffffcc 30%,
        #ffffcc 40%,
        #d1f2eb 40%,
        #d1f2eb 50%,
        #f3e5f5 50%,
        #f3e5f5 60%,
        #ffe4e1 60%,
        #ffe4e1 70%
    );
    color: #333;
    padding: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    border-radius: 10px;
">
    <h2><strong>Stage 16 - Plotting the Train Vs Test Accuracy Chart</strong></h2>
</div>
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Set global plot style to include purple tones
sns.set(style="whitegrid", palette="Purples")

# Initialize a list to store results for all models
results_list = []

# Iterate through the models to collect results and plot confusion matrix and ROC curve
for model_name, model in model_results.items():
    y_test_pred = model['y_test_pred']
    y_test = model['y_test']

    train_accuracy = model['train_accuracy']
    test_accuracy = model['test_accuracy']
    roc_auc = model['roc_auc']

    clf_report = classification_report(y_test, y_test_pred)

    print("-" * 40)
    print(f"Model: {model_name}")
    print("-" * 40)
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print("Classification Report:")
    print(clf_report)
    print("-" * 80)

    cm = confusion_matrix(y_test, y_test_pred)

    fpr, tpr, _ = roc_curve(y_test, y_test_pred)
    roc_auc_value = auc(fpr, tpr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curve in purple
    ax1.plot(fpr, tpr, color='#6a0dad', lw=2, label=f'ROC curve (area = {roc_auc_value:.2f})')
    ax1.plot([0, 1], [0, 1], color='lightgray', linestyle='--')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title(f'ROC Curve for {model_name}', color='#6a0dad')
    ax1.legend(loc='lower right')

    # Confusion Matrix with purple colormap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=['Predicted Negative', 'Predicted Positive'],
                yticklabels=['Actual Negative', 'Actual Positive'], ax=ax2, cbar=False)
    ax2.set_title(f'Confusion Matrix for {model_name}', color='#6a0dad')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')

    plt.tight_layout()
    plt.show()

    results_list.append({
        'Model': model_name,
        'Train Accuracy': f"{train_accuracy:.4f}",
        'Test Accuracy': f"{test_accuracy:.4f}",
        'ROC AUC': f"{roc_auc:.4f}",
        'Classification Report': clf_report
    })

results_df = pd.DataFrame(results_list)

print("-" * 80)

"""<div style="
    background: linear-gradient(45deg,
        #d6eaf8,
        #f2f4f4 20%,
        #ffe5b4 40%,
        #ffffcc 60%,
        #d1f2eb 80%,
        #f3e5f5 100%
    );
    padding: 20px;
    margin: 20px 0;
    border-radius: 10px;
    box-shadow: 5px 5px 15px rgba(0, 0, 0, 0.3);
    font-family: Arial, sans-serif;
    color: #333;
    text-align: left;
">
    <h2><strong>Stage 17 - Final Conclusion</strong></h2>
</div>

### Conclusion:

1. **High Test Accuracy**: The model achieved a high test accuracy, indicating that it correctly predicted most instances in the test set. This is a promising result for the overall performance of the model.
   
2. **ROC AUC**: The **ROC AUC** is nearly 0.5, which is close to random guessing. This suggests that the model struggles to distinguish between the two classes effectively. The low ROC AUC indicates poor discriminative power, especially for class 1.

3. **Class Imbalance**: The classification report highlights a significant class imbalance.
   - **Class 0** (majority class) has a high precision of **0.95** and recall of **1.00**, with an **F1-score of 0.97**, indicating that the model performs very well on class 0.
   - **Class 1** (minority class) has very low precision (**0.02**) and recall (**0.00**), with an **F1-score of 0.00**, indicating that the model struggles severely to identify the minority class (class 1).
   
4. **Impact of Class Imbalance**: The poor performance on class 1 suggests that the model may be biased towards predicting the majority class (class 0), and thus failing to identify the minority class. This is supported by the low recall and precision for class 1.

5. **Model Improvement Suggestions**:
   - **Address Class Imbalance**: Techniques such as resampling (SMOTE), class weights adjustment, or using more balanced metrics like **F1-score** for class 1 can help improve the model's ability to detect the minority class.
   - **Model Tuning**: Exploring other models or hyperparameters to better balance accuracy across both classes may improve performance.

7. **Final Remarks**: While the model shows strong performance in terms of overall accuracy, it is heavily biased towards the majority class, which makes it unreliable for detecting the minority class. Addressing the class imbalance should be a priority for improving model performance in real-world scenarios.

#### Final Remarks:

1. The model demonstrates strong overall accuracy, indicating its ability to correctly predict the majority of instances within the dataset.
   
2. There is a noticeable discrepancy between training and testing accuracy, which may suggest some degree of overfitting, although the difference is not extreme.

3. The ROC AUC score is close to random guessing, indicating that the model struggles with distinguishing between the two classes, especially for the minority class.

4. Class imbalance is a significant issue, as the model shows excellent performance on the majority class but fails to effectively identify the minority class.

5. Precision and recall for the majority class are very high, showcasing that the model can accurately predict this class without many false positives or negatives.

6. The performance for the minority class is poor, with the model having difficulty detecting and correctly predicting instances of this class.

7. The model's inability to perform well on the minority class suggests a bias toward the majority class, which reduces its overall usefulness in cases where detecting the minority class is important.

8. There is an imbalance between the precision and recall of the two classes, with the model being much more sensitive to the majority class.

9. Improvements to the model should focus on addressing class imbalance, such as through resampling techniques, class weighting, or exploring alternative models that are more adept at handling skewed distributions.

10. The current model, while performing well on the majority class, needs further optimization and tuning to ensure it can reliably detect the minority class and be more robust across all categories.
"""