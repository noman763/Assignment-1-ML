import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle  # Ye line add karni thi

# 1. Data load karein
df = pd.read_csv('heart.csv') 

# Khali rows khatam karein
df = df.dropna() 

# Target column (Confirm kar lein ke naam yahi hai)
target_column = 'Heart Disease Status' 

# 2. Features aur Target alag karein
X = df.drop(target_column, axis=1)
y = df[target_column]

# 3. Text data ko numbers mein badlein (Encoding)
X = pd.get_dummies(X, drop_first=True)

# 4. Columns ki list save karein (Flask ke liye zaroori hai)
model_columns = list(X.columns)
with open('model_columns.pkl', 'wb') as f:
    pickle.dump(model_columns, f)

# 5. Train karein
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# 6. Save Model
with open('tabular_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print(f"Zabardast! Model {len(model_columns)} features ke saath save ho gaya.")
print("model_columns.pkl aur tabular_model.pkl dono files ban gayi hain.")