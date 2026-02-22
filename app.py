import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import streamlit as st

# load the model
model=load_model('next_word_lstm.h5')


# load the tokenizer
with open('tokenizer.pickle','rb') as handle:
    tokenizer=pickle.load(handle)


def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]  # Ensure the sequence length matches max_sequence_len-1
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None


st.title('Next word prediction using LSTM')
input=st.text_input('Enter the sequence of words ')
if st.button('Predict next word'):
    max_sequence_len=model.input_shape[1]+1
    next_word=predict_next_word(model,tokenizer,input,max_sequence_len)
    st.write(f"Predicted next word : {next_word}")



# now copy and paste this comand in terminal-
# python3 -m streamlit run app.py