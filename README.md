# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1.Import the necessary python packages using import statements.

2.Read the given csv file using read_csv() method and print the number of contents to be displayed using df.head().

3.Split the dataset using train_test_split.

4.Calculate Y_Pred and accuracy.

5.Print all the outputs. 

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: ROHITH J
RegisterNumber: 212224230232
*/
```
```
import pandas as pd
import chardet
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

file = ("spam.csv")

with open(file, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

data = pd.read_csv(file, encoding=result['encoding'])

print(data.head())

x = data["v2"].values
y = data["v1"].values

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

cv = CountVectorizer()

x_train = cv.fit_transform(x_train)
x_test = cv.transform(x_test)

svc = SVC()

svc.fit(x_train, y_train)

y_pred = svc.predict(x_test)

print("\nPREDICTED VALUES:\n")
print(y_pred[:10])

accuracy = accuracy_score(y_test, y_pred)

print("\nACCURACY SCORE:")
print(accuracy)

report = classification_report(y_test, y_pred)

print("\nCLASSIFICATION REPORT:\n")
print(report)

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:\n")
print(cm)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['ham', 'spam'],
    yticklabels=['ham', 'spam']
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")

plt.show()

new_message = ["Congratulations! You won a free iPhone"]

new_message_vector = cv.transform(new_message)

prediction = svc.predict(new_message_vector)

print("\nNEW MESSAGE PREDICTION:")
print(prediction)
```
## Output:

<img width="632" height="468" alt="image" src="https://github.com/user-attachments/assets/14795e29-1d83-4cf9-b8af-c60df5df56b0" />


<img width="655" height="457" alt="image" src="https://github.com/user-attachments/assets/d033ccdc-a3aa-4f29-a5a6-72f276d1b6ae" />


## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
