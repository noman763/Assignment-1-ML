from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
from PIL import Image

app = Flask(__name__)

# 1. Models aur Columns load karein
# Note: Paths sahi rakhein agar folders alag hain
tab_model = pickle.load(open('tabular_task/tabular_model.pkl', 'rb'))
model_cols = pickle.load(open('tabular_task/model_columns.pkl', 'rb'))
img_model = pickle.load(open('image_task/image_model.pkl', 'rb'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict_tab", methods=["POST"])
def predict_tab():
    try:
        # User ke form se data lein
        data = request.form.to_dict()
        
        # Data ko DataFrame mein convert karein
        df_input = pd.DataFrame([data])
        
        # Sab values ko numeric (float) mein convert karein
        df_input = df_input.apply(pd.to_numeric, errors='coerce')

        # Dummy variables create karein (Same as training)
        df_encoded = pd.get_dummies(df_input)

        # Missing columns (jo training mein thay par yahan nahi) unhe 0 kar dein
        for col in model_cols:
            if col not in df_encoded.columns:
                df_encoded[col] = 0

        # Columns ki sequence bilkul model_cols wali rakhein
        df_final = df_encoded[model_cols]

        # Prediction
        pred = tab_model.predict(df_final)[0]
        
        # Result string
        # Agar model ne target 0/1 train kiya hai:
        result = "High Risk of Heart Disease" if str(pred) == "1" or pred == 1 else "Healthy / Low Risk"
        
        return render_template("index.html", result=f"Tabular Analysis: {result}")
    
    except Exception as e:
        return render_template("index.html", result=f"Tabular Error: {str(e)}")

@app.route("/predict_img", methods=["POST"])
def predict_img():
    try:
        file = request.files['file']
        if not file:
            return render_template("index.html", result="No file uploaded")

        # Image preprocessing
        img = Image.open(file).convert('L').resize((64, 64))
        img_flat = np.array(img).flatten().reshape(1, -1)
        
        # Prediction
        pred = img_model.predict(img_flat)[0]
        
        # Aapke mapping ke mutabiq: 0=Cat, 1=Dog (check train_img.py logic)
        result = "DOG" if pred == 1 else "CAT"
        
        return render_template("index.html", result=f"Image Prediction: {result}")
    
    except Exception as e:
        return render_template("index.html", result=f"Image Error: {str(e)}")

if __name__ == "__main__":
    # Aapka specified port 5002
    app.run(debug=True, port=5002)