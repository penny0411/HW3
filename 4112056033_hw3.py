import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.metrics import mean_squared_error, r2_score
import scipy.stats as stats

# Set aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei'] # For Chinese display
plt.rcParams['axes.unicode_minus'] = False

# 1. Data Understanding & Preparation
print("Loading data...")
df = pd.read_csv('adult.csv')

# Handle missing values '?' as per draft
df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)

# Encoding categorical variables
le = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# We will predict 'hours.per.week' using Multiple Linear Regression
target = 'hours.per.week'
X = df.drop(columns=[target])
y = df[target]

# 2. Feature Selection
print("Performing Feature Selection...")
# Select top 10 features using SelectKBest
selector = SelectKBest(score_func=f_regression, k=10)
X_new = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]
print(f"Selected Features: {list(selected_features)}")

# 3. Data Splitting & Scaling
X_train, X_test, y_train, y_test = train_test_split(X_new, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Modeling
print("Training Multiple Linear Regression model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# 5. Evaluation
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 6. Visualization: Prediction Plot with Confidence Intervals
# Since we have many samples, we'll plot a subset or a regression plot
plt.figure(figsize=(10, 6))

# Subsample for clearer plot
subset_indices = np.random.choice(len(y_test), 200, replace=False)
y_test_sub = y_test.iloc[subset_indices]
y_pred_sub = y_pred[subset_indices]

# Plotting
sns.regplot(x=y_test_sub, y=y_pred_sub, ci=95, 
            scatter_kws={'alpha':0.5, 'color':'#4C72B0'}, 
            line_kws={'color':'#C44E52', 'lw':2})

plt.title('Multiple Linear Regression: Actual vs Predicted (Hours per Week)\nwith 95% Confidence Interval', fontsize=14)
plt.xlabel('Actual Hours per Week', fontsize=12)
plt.ylabel('Predicted Hours per Week', fontsize=12)
plt.savefig('prediction_plot.png', dpi=300, bbox_inches='tight')
print("Saved prediction_plot.png")

# Residual Plot
plt.figure(figsize=(10, 6))
residuals = y_test - y_pred
sns.histplot(residuals, kde=True, color='#55A868')
plt.title('Residuals Distribution', fontsize=14)
plt.xlabel('Residual', fontsize=12)
plt.savefig('residuals_plot.png', dpi=300, bbox_inches='tight')

# Coefficients visualization
coef_df = pd.DataFrame({'Feature': selected_features, 'Coefficient': model.coef_})
coef_df = coef_df.sort_values(by='Coefficient', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Coefficient', y='Feature', data=coef_df, palette='viridis')
plt.title('Feature Coefficients (Importance)', fontsize=14)
plt.savefig('coefficients_plot.png', dpi=300, bbox_inches='tight')

print("All plots generated.")
