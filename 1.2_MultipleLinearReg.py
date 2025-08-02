import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv ("50_Startups.csv")

X= df.iloc[:,:-1].values
Y= df.iloc[:,-1].values
le_X = LabelEncoder()
X[:,3]= le_X.fit_transform(X[:,3])
onehotEn = ColumnTransformer(transformers=[('encoder', OneHotEncoder(drop='first'), [3])], remainder='passthrough')
X = np.array(onehotEn.fit_transform(X))

sc = StandardScaler()
X = sc.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

argumentaion_factor = 2
argumented_X = X_train.copy()
argumented_Y = Y_train.copy()
np.random.seed(0)
for _ in range (argumentaion_factor-1):
    noise = np.random.normal(0, 0.01, X_train.shape)
    new_X = X_train + noise
    argumented_X = np.vstack ((argumented_X, new_X))
    argumented_Y = np.concatenate ((argumented_Y, Y_train), axis=0)
X_train_argumented = argumented_X
Y_train_argumented = argumented_Y

reg = LinearRegression()
scores = cross_val_score(reg, X_train_argumented, Y_train_argumented, cv=5, scoring='r2')
print (f'Cross-Validation R2 Scores: {scores}')
print (f'Average R2 : {np.mean(scores)}')
reg.fit(X_train_argumented,Y_train_argumented)
Y_pred = reg.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print (f'Mean Squared Error: {mse}')
print (f'R^2 Score: {r2}')