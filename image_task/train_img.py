import os
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
import pickle

def load_images(base_path):
    features, labels = [], []
    train_dir = os.path.join(base_path, 'training')
    
    print(f"Reading images from: {train_dir}")
    
    # Folder ke andar ki files ki list
    all_files = os.listdir(train_dir)
    
    # Sirf pehli 500 images uthayein taake process fast ho
    for img_name in all_files[:500]:
        try:
            # Label check: Agar file name mein 'cat' hai toh 0, warna 1 (dog)
            if 'cat' in img_name.lower():
                label = 0
            elif 'dog' in img_name.lower():
                label = 1
            else:
                continue # Agar naam mein cat/dog nahi hai toh chor dein

            img_path = os.path.join(train_dir, img_name)
            
            # Image ko process karein
            img = Image.open(img_path).convert('L').resize((64, 64))
            features.append(np.array(img).flatten())
            labels.append(label)
            
        except Exception as e:
            continue
                
    return np.array(features), np.array(labels)

# 1. Data load karein
X, y = load_images('Data')

if len(X) == 0:
    print("Error: Koi images load nahi huin! Check karein ke images ke naam mein 'cat' ya 'dog' likha hai?")
else:
    print(f"Total images loaded: {len(X)}")
    
    # 2. Train Logistic Regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # 3. Save Model
    pickle.dump(model, open('image_model.pkl', 'wb'))
    print("Mubarak ho! 'image_model.pkl' tayyar hai.")