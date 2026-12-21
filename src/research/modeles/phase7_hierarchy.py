"""Serializable hierarchical draw and conditional winner classifier."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def logistic(weight=None):
    return Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),
                     ('model',LogisticRegression(C=.03,class_weight=weight,max_iter=1000,random_state=42))])

class HierarchicalClassifier:
    def __init__(self,weight=None):
        self.weight=weight;self.draw=logistic(weight);self.winner=logistic(weight);self.classes_=np.array([0,1,2])
    def fit(self,X,y):
        y=np.asarray(y);self.draw.fit(X,(y==1).astype(int));dec=y!=1;self.winner.fit(X[dec],y[dec]);return self
    def calibrate(self,X,y):
        y=np.asarray(y);draw=CalibratedClassifierCV(FrozenEstimator(self.draw),method='sigmoid');draw.fit(X,(y==1).astype(int))
        dec=y!=1;winner=CalibratedClassifierCV(FrozenEstimator(self.winner),method='sigmoid');winner.fit(X[dec],y[dec])
        result=HierarchicalClassifier(self.weight);result.draw=draw;result.winner=winner;return result
    def predict_proba(self,X):
        draw=self.draw.predict_proba(X)[:,1];dec=self.winner.predict_proba(X)
        return np.column_stack([(1-draw)*dec[:,0],draw,(1-draw)*dec[:,1]])
