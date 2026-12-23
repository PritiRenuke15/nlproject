import pandas as pandas
from sklearn.linear_model import LinearRegression

# create sample dataset 
data ={
    'Hours':[2,3,4,5,6],
    'Marks':[40,50,60,70,80]
    }

    df=pd.DataFrame(data)

    #prepare
    x=df[['Hours']]
    y=df['Marks']

    #train model
    model=LinearRegression()
    model.fit(x,y)

    prediction =model.predict([[7]])

    print("Predicted Marks:", prediction[0])

    