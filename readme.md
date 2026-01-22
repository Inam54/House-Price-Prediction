# 🏠 House Price Prediction System

## 📄 Project Overview
Predict house prices based on property features such as area, number of bedrooms, furnishing status, and amenities.  
This project demonstrates a complete machine learning workflow: data preprocessing, feature engineering, model training, and evaluation using Python and scikit-learn.

## 🗂 Dataset
**Source:** Kaggle – Housing Dataset  
[Housing Dataset Link](https://www.kaggle.com/datasets/kryusufkaya/Housing)

**Description:**  
The dataset contains property attributes such as area, number of bedrooms, bathrooms, stories, mainroad, guestroom, basement, hot water heating, air conditioning, parking, furnishing status, and location preferences.  
**Target Variable:** `price`

## 🧰 Project Files
- `house_price_prediction.py` – Python script implementing Linear Regression and Decision Tree Regression models.
- `Dataset/Housing.csv` – Raw dataset (excluded from GitHub via `.gitignore`).
- `requirements.txt` – Python dependencies for the project.

## 🔧 Key Techniques Used
**Data Preprocessing:**
- Ordinal Encoding for `furnishingstatus` (unfurnished < semi-furnished < furnished)
- Label Encoding for binary categorical variables (mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea)
- Feature Scaling using `StandardScaler` for numerical features (area)

**Modeling:**
- Linear Regression
- Decision Tree Regressor
- Train-test split (80/20)

**Evaluation Metrics:**
- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

## 📊 Model Evaluation
| Model                     | R² Score | MAE    | MSE     |
|---------------------------|----------|--------|---------|
| Linear Regression         | 0.65     | 979,679.69       | 1,771,751,116,594.04     |
| Decision Tree Regressor   | 0.43     | 1,246,513.76     | 2,898,683,334,862.39     |

## 💡 Learning Outcomes
- Implemented end-to-end ML pipeline in Python
- Explored categorical encoding techniques (Ordinal, Label)
- Understood model evaluation metrics for regression
- Compared linear vs non-linear regression models
- Practiced feature scaling for better model performance

## 🚀 Future Improvements
- Feature selection and importance analysis
- Hyperparameter tuning for Decision Tree
- Try ensemble models (Random Forest, Gradient Boosting)
- Model deployment with Flask or FastAPI

## 🛠 Tech Stack
- Python
- pandas, NumPy
- scikit-learn

## 📁 Project Structure
House-Price-Prediction/
├── Dataset/
│ └── Housing.csv
├── house_price_prediction.py
├── requirements.txt
└── README.md


## 👤 Author
**Inam Ur Rehman**  
BS Computer Engineering (ITU)  
Focus: Machine Learning | Deep Learning | AI Engineering