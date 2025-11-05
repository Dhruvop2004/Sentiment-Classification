import streamlit as st
import spacy
from bs4 import BeautifulSoup
import joblib

Model=joblib.load('Model.joblib')
tfidf=joblib.load('tfidf.joblib')
nlp=spacy.load('en_core_web_sm')


# Preprocessing the data

# removing htlm tags
import bs4
from bs4 import BeautifulSoup

def remove_htmltags(text):
    soup=BeautifulSoup(text,'html.parser')
    return soup.get_text(separator="",strip=True)

# reomving punctations
import string
exclude=string.punctuation

def remove_punctuations(text):
    for word in exclude:
        text=text.replace(word,"")
    return text    
    
# usingn lemitization token stopword in this 
import spacy

def Tokenization(text):
    cols=nlp(text)
    Token=[] 
    for token in cols:
        if token.like_url:
            Token.append('url')
        elif token.like_num:
            Token.append('num')
        elif token.is_alpha and not token.is_stop:
            Token.append(token.lemma_)
    return " ".join(Token)                

def preprocess(text):
    if not isinstance(text,str):
        return ""
    text=text.lower()
    text=remove_htmltags(text)
    text=remove_punctuations(text)
    return Tokenization(text)

st.set_page_config(page_title="FeelSense",page_icon='📊',layout='centered',initial_sidebar_state='collapsed')
st.title('FeelSense')
st.write('FeelSense: Smart Sentiment Classification')

user_input=st.text_area("Enter your Text",height=150)

if st.button('Predict'):
        if user_input.strip() == "":
           
           st.warning("Please Enter a message to classify")
        else:
               with st.spinner("Processing..."):         
                    pre_processed_text=preprocess(user_input)
                    tfidf_vec=tfidf.transform([pre_processed_text])
                    Prediction=Model.predict(tfidf_vec)[0]

                    if Prediction ==0:
                      st.warning('This Review is Negative.')
                      st.balloons()
                    else:
                     st.success('This Review is Postive.')
                     st.snow()




st.markdown("==================================")            
st.caption("Analyzing text to uncover human sentiment.")
