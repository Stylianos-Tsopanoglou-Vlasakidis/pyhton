#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression as mutual_info
from sklearn.feature_selection import SequentialFeatureSelector

import warnings
warnings.filterwarnings('ignore')


# In[2]:


# Load dataset

X_train = pd.read_csv(r"C:\Users\stelios tsopanoglou\OneDrive\Documents\data\data_labeled\X_train.csv")
X_test = pd.read_csv(r"C:\Users\stelios tsopanoglou\OneDrive\Documents\data\data_labeled\X_test.csv")

y_train = pd.read_csv(r"C:\Users\stelios tsopanoglou\OneDrive\Documents\data\data_labeled\y_train.csv", header=None)
y_train = y_train.rename(columns={0:"target"})

y_test = pd.read_csv(r"C:\Users\stelios tsopanoglou\OneDrive\Documents\data\data_labeled\y_test.csv", header=None)
y_test = y_test.rename(columns={0:"target"})

display(X_train.head(3))
display(y_train.head(3))
display(X_test.head(3))
display(y_test.head(3))


# In[3]:


print("X_train")
display(X_train.info())
print("X_train")
display(X_test.info())
print("X_train")
display(y_train.info())
print("X_train")
display(y_test.info())


# In[4]:


X_train_categorical = X_train.select_dtypes(include='object')
print(X_train_categorical.columns)
X_train_categorical.head(5)


# In[5]:


print(X_train["sarsaparilla"].unique())
print(X_train["smurfberry liquor"].unique())
print(X_train["smurfin donuts"].unique())


# In[6]:


levels_mapping = {'Very low':0, 'Low':1, 'Moderate':2,'High':3,'Very high':4}
X_train["sarsaparilla"]=X_train["sarsaparilla"].map(levels_mapping)
X_train["smurfberry liquor"]=X_train["smurfberry liquor"].map(levels_mapping)
X_train["smurfin donuts"]=X_train["smurfin donuts"].map(levels_mapping)

X_test["sarsaparilla"]=X_test["sarsaparilla"].map(levels_mapping)
X_test["smurfberry liquor"]=X_test["smurfberry liquor"].map(levels_mapping)
X_test["smurfin donuts"]=X_test["smurfin donuts"].map(levels_mapping)


# In[7]:


print(X_train["profession"].unique())


# In[8]:


dummies_train = pd.get_dummies(X_train["profession"],dtype=int,prefix="job",prefix_sep=" - ")
dummies_test = pd.get_dummies(X_test["profession"],dtype=int,prefix="job",prefix_sep=" - ")

if not("job - craftsmanship" in X_train.columns): # Check if dummies are not already added
    X_train = pd.concat([X_train, dummies_train], axis=1)
    X_test = pd.concat([X_test, dummies_test], axis=1)


# In[9]:


# Dropping the categorical fields (everyone of them were converted into numericals)
X_train_categorical = X_train.select_dtypes(include='object')
for categorical_col in X_train_categorical.columns:
    print(categorical_col)
    X_train=X_train.drop(columns=categorical_col)
    X_test=X_test.drop(columns=categorical_col)
X_train
    


# In[10]:


X_train.describe(percentiles=[0.05,0.95])


# In[11]:


##outlier_report = {}

##for col in X_train.columns:
   ## min_val = X_train[col].min()
   ## max_val = X_train[col].max()
    ##p5 = X_train[col].quantile(0.05)
   # p95 = X_train[col].quantile(0.95)
  #  std = X_train[col].std()

   # diff_high = max_val - p95
   # diff_low = p5 - min_val

 #   high_outlier = diff_high > 2 * std
   # low_outlier = abs(diff_low) > 2 * std

    #outlier_report[col] = {
        #"diff_high": diff_high,
        #"diff_low": diff_low,
       # "std": std,
       # "high_outlier": high_outlier,
       # "low_outlier": low_outlier
   # }

#report_df = pd.DataFrame(outlier_report).T
#print(report_df)


# In[12]:


# Standardize predictor variables
scX = StandardScaler()
scX.fit(X_train)
X_train = pd.DataFrame(scX.transform(X_train), columns=X_train.columns)
X_test = pd.DataFrame(scX.transform(X_test), columns=X_test.columns)

# Here we choose to standardize the target as well (not always useful)
scy = StandardScaler()
scy.fit(y_train)
y_train = pd.DataFrame(scy.transform(y_train), columns=y_train.columns)
y_test = pd.DataFrame(scy.transform(y_test), columns=y_test.columns)


# In[13]:


model = MLPRegressor(hidden_layer_sizes=(16,), max_iter=25, random_state=42)


# In[14]:


def evaluate_feature_selection(X_train, X_test, y_train, y_test, model, selected_features):
    
    # train model
    model.fit(X_train[selected_features].values, y_train.values.ravel())
    
    # evaluate model
    y_pred = model.predict(X_test[selected_features].values) 
    rmse = np.sqrt(np.mean((y_pred-y_test.values.ravel() )**2))
    
    print(f"selected features: ")
    for i,feature in enumerate(selected_features):
        print(f"- {feature}")
    print("----------------------------------")
    print(f"RMSE basic MLP: {rmse:5.3f}")


# In[15]:


evaluate_feature_selection(X_train, X_test, y_train, y_test, model, X_train.columns)


# In[16]:


# number of features to select
n_features = 5

# correlation between each feature and the target
corr = X_train.corrwith(y_train["target"])

# feature selection
selected_features =  ["hemoglobin", "cholesterol", "vitamin D", "blood pressure", "age"]

###################
## TODO: based on correlation with the target, provide a list of the selected features names
    
# evaluation
model = MLPRegressor(hidden_layer_sizes=(16), max_iter=25)
evaluate_feature_selection(X_train, X_test, y_train, y_test, model, selected_features)


# In[17]:


#mutual information filter 
# number of features to select
n_features = 5

# mutual information between each feature and the target
mi = pd.Series(mutual_info(X_train.values, y_train.values.ravel()), index=X_train.columns)

# feature selection 
# feature selection
selected_features =  ["hemoglobin", "cholesterol", "vitamin D", "blood pressure", "age"]

##  based on mutual info with the target, provide a list of selected features names
    
# evaluation
model = MLPRegressor(hidden_layer_sizes=(16), max_iter=25)
evaluate_feature_selection(X_train, X_test, y_train, y_test, model, selected_features)


# In[30]:


#Maximum relevance and minimum redundancy

# compute correlation matrix for training features
corr_matrix = X_train.corr(numeric_only=True)

# plot the heatmap

plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, cmap="YlGnBu", annot=True, fmt=".2f")
plt.title("Correlation Heatmap of Features", fontsize=14)
plt.show()


# In[33]:


# number of features to select
n_features = 5

# relevance of features using mutual information with the target
mi = pd.Series(mutual_info(X_train.values, y_train.values.ravel()), index=X_train.columns)
ranked_features =  list(mi.sort_values(ascending=False).index)

# redundancy between variables will be assessed through correlations
corr = X_train.corr()

# define a correlation threhold above which two features are considered redundant
corr_threshold = 0.6
# initialize the list of selected features
selected_features = []

# iterate through the features, starting with the most relevant ones first
for feature in ranked_features:
    n_selected = len(selected_features)
    if n_selected==n_features:
        break # stop if we reach the desired number of features
    elif n_selected==0:
        selected_features.append(feature)
    else:
        feature_is_redundant = False
        # iterate through the already selected features and check for redundancy
        for selected_feature in selected_features:
            if np.abs(corr[feature][selected_feature])>corr_threshold:
                feature_is_redundant = True
                break
        if not feature_is_redundant:
            selected_features.append(feature)

            
# evaluation
model = MLPRegressor(hidden_layer_sizes=(16), max_iter=25)           
evaluate_feature_selection(X_train, X_test, y_train, y_test, model, selected_features)     


# In[34]:


#linear regression

from sklearn.base import BaseEstimator

class MyLinearRegressor(BaseEstimator):
    def __init__(self, add_bias=True):
        super().__init__()
        self.add_bias = add_bias
        
    def fit(self, X, y):
        if self.add_bias:
            X = np.concatenate((X, np.ones((X.shape[0], 1))), axis=-1)    # Bias added as last column 
        self.coeffs = np.linalg.inv(X.T@X)@X.T@y
        self.bias =self.coeffs[-1,0] if self.add_bias else 0
        self.coeffs = self.coeffs [:-1] if self.add_bias else self.coeffs
        
        return self
        
    
    def predict(self, X):
        ###################
        # INSERT CODE HERE:
        # Use the result of the fit function to return the
        # predicted target vector
        ###################
        
        y = X@self.coeffs +self.bias
        return y
        
        
    def fit_predict(self, X, y):
        return self.fit(X, y).predict(X)
    
    def score(self, X, y_true):
        y = self.predict(X)
        return compute_rmse(y, y_true)


# In[ ]:




