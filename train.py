from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

TARGET = 'Concrete compressive strength'

df = fetch_ucirepo(id=165).data.original
d28 = df[df['Age'] == 28].drop(columns=['Age']).reset_index(drop=True)

X = d28.drop(columns=[TARGET])
y = d28[TARGET]

groups = X.astype(str).agg('|'.join, axis=1)

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("train:", len(X_train), "test:", len(X_test))

model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("R2:", round(r2_score(y_test, pred), 3))
print("MAE:", round(mean_absolute_error(y_test, pred), 2), "MPa")