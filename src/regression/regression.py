import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from src.preprocessing.cleaner import clean
from src.preprocessing.splitter import split_data
from src.preprocessing.transformer import Transformer


'''
Regression Model is trained when making an object
Models will return output according to data (Right now it just says Score)
'''
class Regression:
    #important features according to correlation not used right now because it reduces accuracy
    filtered_features = ['ReservedRoomType','AssignedRoomType','Children','Adults','ReservationStatusYear','ArrivalDateYear','MarketSegment','Agent']

    def __init__(self, x_train: pd.DataFrame, y_train, columns):
        self.transformer = Transformer(columns)
        x_train_transformed = self.transformer.fit_transform(x_train)

        self.linear_regression_model = LinearRegression()
        self.linear_regression_model.fit(x_train_transformed, y_train)
        self.KNN_regression_model =  KNeighborsRegressor(n_neighbors=25)
        self.KNN_regression_model.fit(x_train_transformed,y_train)
        self.DecisionTreeRegressor_model =  DecisionTreeRegressor(max_depth=25, random_state=42)
        self.DecisionTreeRegressor_model.fit(x_train_transformed,y_train)
        
    
    
    
    def Linear_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.linear_regression_model.predict(x_val_t)
        print(f"Score: {self.linear_regression_model.score(x_val_t, y_val)}")
        return prediction

    def KNN_Regression(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.KNN_regression_model.predict(x_val_t)
        print(f"Score: {self.KNN_regression_model.score(x_val_t, y_val)}")
        return prediction

    def DecisionTreeRegressor(self, val_Data: pd.DataFrame, y_val):
        if 'ADR' in val_Data.columns:
            val_Data = val_Data.drop(columns='ADR')
        x_val_t = self.transformer.transform(val_Data)
        prediction = self.DecisionTreeRegressor_model.predict(x_val_t)
        print(f"Score: {self.DecisionTreeRegressor_model.score(x_val_t, y_val)}")
        return prediction
        
        
        




#--------------------------------------------Testing Regression-------------------------------------------------


#Data location
datapath = r'data\Raw_data\H2.csv'

#preprocess data
cleaned_data, columns = clean(datapath)
target = 'ADR'

#split data
x_train, x_val, y_train, y_val = split_data(cleaned_data, target, test_size = 0.2)


#Fit and transform the training data
'''
trans = Transformer(columns)
x_train_transformed = trans.fit_transform(x_train)
x_val_transformed = trans.transform(x_val)
'''
model = Regression(x_train,y_train,columns)
model.Linear_Regression(x_val,y_val)
model.KNN_Regression(x_val,y_val)
model.DecisionTreeRegressor(x_val,y_val)