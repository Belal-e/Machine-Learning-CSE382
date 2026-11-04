import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

#Data location
datapath = r'data\Raw_data\H2.csv'

#preprocess data
cleaned_data, columns = clean(datapath)
target = 'ADR'

#print(cleaned_data)
#Fit and transform the training data
trans = Transformer(columns)
transformed_data = trans.fit_transform(cleaned_data)

print(transformed_data.shape)


#Correlation between features and ARD for regression

ARD_Column = transformed_data

correlation = []
#drop ADR column
All_Features = transformed_data.drop("ADR",axis='columns')
for i in All_Features:
    feature_value = All_Features[i] #this gets all values column wise in feature

    if not pd.api.types.is_numeric_dtype(feature_value):
        feature_value = feature_value.astype("category").cat.codes   # label encoding
    correlation.append((i,abs(ARD_Column.corr(feature_value))))

correlation.sort(key=lambda pair: pair[1], reverse=True)

feature_name = [name for name, value in correlation]
values = [value for name, value in correlation]


plt.figure(figsize=(8, max(6, len(feature_name) * 0.3)))
plt.barh(feature_name[::-1], values[::-1])
plt.xlabel("|correlation| with ADR")
plt.tight_layout()
plt.show()


#try information gain
info_gain = mutual_info_regression(All_Features,ARD_Column)

print(info_gain)









