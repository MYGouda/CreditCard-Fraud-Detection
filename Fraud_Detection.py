import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,roc_curve, auc
import seaborn as sns
import matplotlib.pyplot as plt

#Load Data
df=pd.read_csv("C:/MyWorkingDir/CreditCard_fraud_Detection/creditcard.csv")
print(df.head())
print(df.info())

#Checking for missing data
print(df.isnull().any())

#Selecting Features 
X= df.drop(columns='Class')
y= df['Class']

#Splitting Data
X_train, X_test, y_train, y_test= train_test_split(X,y , test_size=0.2, random_state=42, stratify=y)

#Scaling features
Scaler=StandardScaler()
X_train= Scaler.fit_transform(X_train)
X_test= Scaler.transform(X_test)

#training model
rf_model= RandomForestClassifier(n_estimators=100,random_state=42, class_weight='balanced')
rf_model.fit(X_train,y_train)

#prediction
y_pred= rf_model.predict(X_test)
y_prob=rf_model.predict_proba(X_test)[:,1]

#Evaluating
print(f'Model Accuracy: {accuracy_score(y_test,y_pred):.4f}')
print(f'Classification Report \n {classification_report(y_test,y_pred)}')

#plotting confusion matrix
cm=confusion_matrix(y_test,y_pred)

sns.heatmap(cm,cmap='Blues', annot=True, fmt='d',
             xticklabels=['Not Fraud','Fraud'], yticklabels=['Not Fraud','Fraud'])
plt.title('Confusion Matrix of Fraud Detection')
plt.xlabel('Prediction')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('Confusion Matrix of Fraud Detection.png')
plt.show()

#ROC_AUC 
fpr, tpr, _= roc_curve(y_test,y_prob)
roc_auc=auc(fpr,tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("ROC Curve.png")
plt.show()