import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

model = load_model('rnn_imdb_model.h5')

import re

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    encoded_review = [word_index[word] + 3 if word in word_index else 2 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

def predict_sentiment(text):
  preprocessed_text=preprocess_text(text)
  prediction=model.predict(preprocessed_text, verbose=0)
  sentiment='positive' if prediction[0][0] > 0.5 else 'negative'
  return sentiment, prediction[0][0]

import streamlit as st

st.title('IMDB Movie Review Sentiment Analysis')

user_input = st.text_area('Enter Movie Review')

if st.button('classfyee'):
    preprocessed_input=preprocess_text(user_input)
    prediction=model.predict(preprocessed_input, verbose=0)
    sentiment='positive' if prediction[0][0] > 0.5 else 'negative'
    
    ##displai result in green for positive and red for negative
    if sentiment == 'positive':
        st.success(f'Sentiment: {sentiment}, Score: {prediction[0][0]:.4f}')
    else:
        st.error(f'Sentiment: {sentiment}, Score: {prediction[0][0]:.4f}')