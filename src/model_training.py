import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,classification_report,confusion_matrix
from sklearn.dummy import DummyClassifier
FEATURE_COLUMNS=None

def train_models(frame,feature_cols,seed=20261029):
 X=frame[feature_cols].replace([np.inf,-np.inf],np.nan); y=frame['label'].astype(str); groups=frame['subject'].astype(str) if 'subject' in frame.columns else frame['recording'].astype(str)
 if y.nunique()<2: raise ValueError('Need at least two quality classes to train classifiers')
 splitter=GroupShuffleSplit(n_splits=1,test_size=0.35,random_state=seed)
 tr,te=next(splitter.split(X,y,groups))
 if y.iloc[tr].nunique()<2:
  raise ValueError('Subject-wise split left fewer than two classes in training. Add more independent subjects or revise the subject holdout; random window splitting is intentionally disabled to prevent leakage.')
 models={'SVM':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),SVC(class_weight='balanced',probability=True,random_state=seed)),
 'RandomForest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=250,class_weight='balanced',random_state=seed,n_jobs=-1,min_samples_leaf=2)),
 'ExtraTrees':make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(n_estimators=250,class_weight='balanced',random_state=seed,n_jobs=-1,min_samples_leaf=2)),
 'GradientBoosting':make_pipeline(SimpleImputer(strategy='median'),GradientBoostingClassifier(random_state=seed))}
 results=[]; fitted={}
 for name,model in models.items():
  model.fit(X.iloc[tr],y.iloc[tr]); pred=model.predict(X.iloc[te]); fitted[name]=model
  results.append({'model':name,'accuracy':accuracy_score(y.iloc[te],pred),'balanced_accuracy':balanced_accuracy_score(y.iloc[te],pred),'macro_f1':f1_score(y.iloc[te],pred,average='macro',zero_division=0),'n_train':len(tr),'n_test':len(te),'classification_report':classification_report(y.iloc[te],pred,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y.iloc[te],pred,labels=['GOOD','MODERATE','POOR']).tolist(),'test_indices':te.tolist(),'predictions':pred.tolist()})
 dummy=DummyClassifier(strategy='most_frequent').fit(X.iloc[tr],y.iloc[tr]); dp=dummy.predict(X.iloc[te])
 results.append({'model':'MajorityBaseline','accuracy':accuracy_score(y.iloc[te],dp),'balanced_accuracy':balanced_accuracy_score(y.iloc[te],dp),'macro_f1':f1_score(y.iloc[te],dp,average='macro',zero_division=0),'n_train':len(tr),'n_test':len(te),'classification_report':classification_report(y.iloc[te],dp,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y.iloc[te],dp,labels=['GOOD','MODERATE','POOR']).tolist(),'test_indices':te.tolist(),'predictions':dp.tolist()})
 return fitted,results,tr,te
