from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/synthetic_social_posts.csv')
v=TfidfVectorizer(stop_words='english',ngram_range=(1,2),min_df=3,max_features=300)
X=v.fit_transform(df.text); y=df.sentiment_score
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
m=LinearRegression().fit(Xtr,ytr); pred=m.predict(Xte)
pd.DataFrame({'metric':['MAE','R2'],'value':[mean_absolute_error(yte,pred),r2_score(yte,pred)]}).to_csv(ROOT/'results/text_model_metrics.csv',index=False)

reg=LinearRegression().fit(df[['inflation_rate','unemployment_rate','policy_rate']],y)
pd.DataFrame({'variable':['intercept','inflation_rate','unemployment_rate','policy_rate'],
'coefficient':[reg.intercept_,*reg.coef_]}).to_csv(ROOT/'results/social_science_regression.csv',index=False)
print('Analysis completed.')
