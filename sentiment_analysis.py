import pandas as pd
import numpy as np
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download("stopwords")

data = pd.read_csv("imdb.csv")

stop_words=set(stopwords.words('english'))

def clean_text(text):

    text=text.lower()

    text = re.sub(r'[^a-zA-Z\s]',"",text)

    words=text.split()

    words=[word for word in words if word not in stop_words]

    return" ".join(words)

data['review']=data['review'].apply(clean_text)

#converting into machine language
vectorizer = TfidfVectorizer(max_features=5000)
X= vectorizer.fit_transform(data['review']).toarray()
y=data['sentiment']

#split data
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print("Training data:",X_train.shape)
print("Testing data:",X_test.shape)

#create model
model=LogisticRegression()
model.fit(X_train,y_train)

print("Model Training Completed")

#Predict Sentiments
y_pred=model.predict(X_test)

#Accuracy
accuracy=accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)

user_review=input("Enter a movie review:")
use_review=clean_text(user_review)
user_review_vector=vectorizer.transform([user_review])
prediction=model.predict(user_review_vector)
print("Predicted Sentiment:",prediction[0])