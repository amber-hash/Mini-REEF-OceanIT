from ucimlrepo import fetch_ucirepo

df = fetch_ucirepo(id=165).data.original
target_col = 'Concrete compressive strength'

X = df.drop(columns=[target_col])
y = df[target_col]

print("rows, features:", X.shape)
print()
print("strength (MPa):")
print(y.describe())
print()
print("mixes with zero fly ash:", (X['Fly Ash'] == 0).sum())
print("mixes with zero slag:", (X['Blast Furnace Slag'] == 0).sum())
print()

recipe_cols = [c for c in X.columns if c != 'Age']
print("unique recipes:", X[recipe_cols].drop_duplicates().shape[0], "out of", len(X), "rows")