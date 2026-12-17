import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Dataset Load Karein (Apni CSV file ka sahi naam yahan likhein)
df = pd.read_csv('/content/usa_house_price_prediction_sample.csv')

# 2. Features (X) aur Target (y) alag karein
# 'property_id' sirf ek ID hai, isliye usay model se hata denge
X = df.drop(columns=['property_id', 'house_price_usd'])
y = df['house_price_usd']

# 3. Categorical aur Numerical columns ki pehchan karein
categorical_cols = ['state', 'city']
numerical_cols = [
    'area_sqft',
    'bedrooms',
    'bathrooms',
    'house_age_years',
    'garage_spaces',
    'distance_to_city_center_miles',
    'school_rating_1_to_10',
    'neighborhood_safety_rating_1_to_10',
]

# 4. Data Preprocessing Setup
# KNN distance par kaam karta hai, isliye numerical data ko scale karna zaroori hai
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ]
)

# 5. KNN Pipeline Banayein (n_neighbors=5 default hai, aap isay change kar sakte hain)
knn_model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('regressor', KNeighborsRegressor(n_neighbors=5, weights='distance')),
    ]
)

# 6. Data ko Training (80%) aur Testing (20%) mein divide karein
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Model ko Train karein
knn_model.fit(X_train, y_train)

# 8. Test Data par Predictions karein
y_pred = knn_model.predict(X_test)

# 9. Model ki Accuracy / Performance check karein
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f'Mean Absolute Error (MAE): ${mae:,.2f}')
print(f'Root Mean Squared Error (RMSE): ${rmse:,.2f}')
print(f'R2 Score (Accuracy): {r2:.4f}')

# 10. Kisi naye ghar ki price predict karne ki misaal:
new_house = pd.DataFrame([{
    'state': 'California',
    'city': 'Los Angeles',
    'area_sqft': 2000,
    'bedrooms': 3,
    'bathrooms': 2.0,
    'house_age_years': 15,
    'garage_spaces': 2,
    'distance_to_city_center_miles': 10.5,
    'school_rating_1_to_10': 8.0,
    'neighborhood_safety_rating_1_to_10': 7.5,
}])

predicted_price = knn_model.predict(new_house)
print(f'\nPredicted House Price: ${predicted_price[0]:,.2f}')
import joblib

# Model ko 'knn_housing_model.pkl' ke naam se save karein
joblib.dump(knn_model, 'knn_housing_model.pkl')
print('Model successfully saved as knn_housing_model.pkl!')
