import pandas as pd 
import numpy as np 
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#1. Load the dataset 
housing=pd.read_csv("housing.csv")


#2. Create a stratified shuffle split 
housing['income_cat'] = pd.cut(housing["median_income"], bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],labels=[1, 2, 3, 4, 5])

split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)


for train_index,test_index in split.split(housing,housing['income_cat']):
    strat_train_set=housing.loc[train_index].drop('income_cat', axis=1)      #we will work on this 
    strat_test_set=housing.loc[test_index].drop('income_cat',axis=1)        #set aside for testing 


#we will work on copy of training data 

housing=strat_train_set.copy()

# 3. Separate predictors and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# print(housing,housing_labels)


#4.list the numerical and categorical column

num_attribs=housing.drop("ocean_proximity",axis=1).columns.tolist()   #.columns.tolist() will convert the num_attribs to list 
cat_attribs = ["ocean_proximity"]

# 5. Pipelines
# Numerical pipeline
num_pipeline=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler()),
])

# Numerical pipeline
cat_pipeline=Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])


#Full pipeline 
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs)
])

#6. Transform the data 
housing_prepared=full_pipeline.fit_transform(housing)

# housing prepared is now numpy array ready for training 
print(housing_prepared.shape)


#7.train the model 
#Linear Regression 

lin_reg=LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmses=-cross_val_score(lin_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error", cv=10)
# print("Linear Regression RMSE:", lin_rmse)
print("Linear Regression CV Scores:")
print(pd.Series(lin_rmses).describe())

# Decision Tree
tree_reg = DecisionTreeRegressor(random_state=42)
tree_reg.fit(housing_prepared, housing_labels)
tree_preds = tree_reg.predict(housing_prepared)
# tree_rmse =root_mean_squared_error(housing_labels, tree_preds)
tree_rmses = -cross_val_score( tree_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)  #cv 10 means we need 10 sets 
# print("Decision Tree CV RMSEs:", tree_rmses)
print("Decision Tree CV Scores:")
print(pd.Series(tree_rmses).describe())


#RandomForest Regressor
forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(housing_prepared, housing_labels)
forest_preds = forest_reg.predict(housing_prepared)
forest_rmses= -cross_val_score(forest_reg,housing_prepared,housing_labels, scoring="neg_root_mean_squared_error", cv=10)
print("Random Forest CV Scores:")
print(pd.Series(forest_rmses).describe())
# print("Random Forest RMSE:", forest_rmse)




