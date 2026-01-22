# Importing Necessary Libraries
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Function to Evaluate Model Performance
def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"R2 Score: {r2_score(y_test, y_pred)}")
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred)}")
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred)}")

# Importing House Pridiction Dataset
df = pd.read_csv('Dataset/Housing.csv')
print(df.head())

# Data Preprocessing 
ordinal_encoder = OrdinalEncoder(categories=[['unfurnished', 'semi-furnished', 'furnished']])
df['furnishingstatus'] = ordinal_encoder.fit_transform(df[['furnishingstatus']])
print(df.head())
le = LabelEncoder()
to_encoding = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in to_encoding:
    df[col] = le.fit_transform(df[col])
scaler = StandardScaler()
df['area'] = scaler.fit_transform(df[['area']])
print(df['area'].head())

# Splitting the dataset to Taining and Testing Sets
model_1 = LinearRegression()
model_2 = DecisionTreeRegressor()
X = df[['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement',
        'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus']]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# Evaluating Both Models
print("Evaluating Linear Regression Model:")
evaluate_model(model_1, X_train, y_train, X_test, y_test)
print("\nEvaluating Decision Tree Regressor Model:")
evaluate_model(model_2, X_train, y_train, X_test, y_test)