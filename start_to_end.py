import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn import metrics
from xgboost import XGBRegressor

price_data_set = fetch_california_housing()
print(price_data_set)

house_price_Dataframe = pd.DataFrame(price_data_set.data, columns= price_data_set.feature_names )
print(house_price_Dataframe.head())

house_price_Dataframe["price"] = price_data_set.target
print(house_price_Dataframe.head())
print("Number of Rows and Columns ",house_price_Dataframe.shape)

missing_value = house_price_Dataframe.isnull().sum()
print(missing_value)

corelation = house_price_Dataframe.corr()
print(corelation)

sns.heatmap(corelation, cbar=True, square=True,  annot=True, annot_kws={'size':8}, fmt='.1f', cmap='Blues')
plt.show()


X = house_price_Dataframe.drop(['price'], axis=1)
Y = house_price_Dataframe['price']

X_train, X_test , Y_train, Y_test = train_test_split(X, Y , test_size=0.2, random_state= 2)
print(X_train.shape, X_test.shape)


model = XGBRegressor()

model.fit(X_train,Y_train)

pred_Train = model.predict(X_train)
print(pred_Train)

r2 = metrics.r2_score(Y_train, pred_Train)
mae = metrics.mean_absolute_error(Y_train, pred_Train)
print("R Squared Eror for training data:",r2)
print("Mean Absolute Eror for training data :",mae)


pred_Test = model.predict(X_test)
print(pred_Test)
r2 = metrics.r2_score(Y_test, pred_Test)
mae = metrics.mean_absolute_error(Y_test, pred_Test)
print("R Squared Eror for testin data :",r2)
print("Mean Absolute Eror for testin data :",mae)


plt.scatter(Y_train, pred_Train )
plt.title("Actual price vs Predicted price")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")

plt.show()




