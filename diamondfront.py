import streamlit as st
import pandas as pd
import numpy as np



st.set_page_config(page_title="Diamond Price Predictor", layout="centered")
st.title('Diamond Price Prediction')
st.markdown('enter the values below')

@st.cache_data
def load_data():
    diamond=pd.read_csv('Diamond Price Prediction.csv')
    
    from sklearn.preprocessing import LabelEncoder
    l=LabelEncoder()
    diamond['Color']=l.fit_transform(diamond['Color'])
    diamond['Cut(Quality)']=l.fit_transform(diamond['Cut(Quality)'])
    diamond['Clarity']=l.fit_transform(diamond['Clarity'])
    return diamond
diamond=load_data()    


x=diamond.drop(columns='Price(in US dollars)',axis=1)
y=diamond['Price(in US dollars)']

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
# model=LinearRegressor()
model=RandomForestRegressor()
# model=DecisionTreeRegressor()
model.fit(x_train,y_train)

Carat = st.number_input("weight of Daimond",min_value=0.2,max_value=5.0,value=1.0,step=0.01)

Cut = st.selectbox("Cut(Quality)", ['Ideal', 'Premium', 'Good', 'Very Good', 'Fair'])

Color=st.selectbox('Color',['E', 'I', 'J', 'H', 'F', 'G', 'D'])

Clarity=st.selectbox('Clarity',['SI2', 'SI1', 'VS1', 'VS2', 'VVS2', 'VVS1', 'I1', 'IF'])

Depth=st.number_input('Depth',min_value=43.0,max_value=79.0,value=61.5,step=0.1)

Table=st.number_input('Table',min_value=43.0,max_value=79.0,value=57.0,step=0.1)

X=st.number_input('X(length)',min_value=0.0,max_value=10.4,value=6.0,step=0.01)

Y=st.number_input('Y(length)',min_value=0.0,max_value=58.9,value=10.0,step=1.0)

Z=st.number_input('Z(length)',min_value=0.0,max_value=31.8,value=6.5,step=0.01)

Cut_map = {'Ideal':2,'Premium':3,'Good':1,'Very Good':4,'Fair':0}
Color_map= {'E':1,'I':5,'J':6,'H':4,'F':2,'G':3,'D':0}
Clarity_map = {'SI2':3,'SI1':2,'VS1':4,'VS2':5,'VVS2':7,'VVS1':6,'I1':0,'IF':1}

if st.button('Predict Price'):
    input_data = np.array([[Carat,Cut_map[Cut],Color_map[Color],Clarity_map[Clarity],Depth,Table,X,Y,Z]])
    prediction = model.predict(input_data)
    st.success(f"Estimated Selling Price: {prediction[0]:.2f} dollars")
    
y_predict=model.predict(x_test)    
from sklearn.metrics import r2_score
r2=r2_score(y_test,y_predict)

st.write(f"Model R² Score on Test Data: {r2:.4f}")



