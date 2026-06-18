import os
import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

class MyRandomForest:
    def __init__(self, n_estimators=10, max_depth=6, max_features='sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.trees = []
        self.selected_features_per_tree = []

    def fit(self, X, y):
        from sklearn.tree import DecisionTreeClassifier
        self.trees = []
        self.selected_features_per_tree = []
        n_samples, n_features = X.shape
        
        if self.max_features == 'sqrt':
            num_sub_features = int(np.sqrt(n_features))
        else:
            num_sub_features = n_features

        for i in range(self.n_estimators):
            random_row_idx = np.random.choice(n_samples, size=n_samples, replace=True)
            X_bootstrap = X.iloc[random_row_idx].reset_index(drop=True)
            y_bootstrap = y.iloc[random_row_idx].reset_index(drop=True)
            
            all_cols = list(X.columns)
            random_cols = np.random.choice(all_cols, size=num_sub_features, replace=False)
            X_bootstrap_subset = X_bootstrap[random_cols]
          
            tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=i, class_weight='balanced')
            tree.fit(X_bootstrap_subset, y_bootstrap)
            
            self.trees.append(tree)
            self.selected_features_per_tree.append(random_cols)

    def predict(self, X):
        tree_predictions = []
        for i in range(self.n_estimators):
            tree = self.trees[i]
            features_used = self.selected_features_per_tree[i]
            
            X_subset = X[features_used]
            pred = tree.predict(X_subset)
            tree_predictions.append(pred)

        tree_predictions = np.array(tree_predictions)
        
        final_predictions = []
        for sample_idx in range(X.shape[0]):
            votes = tree_predictions[:, sample_idx]
            majority_vote = np.bincount(votes).argmax()
            final_predictions.append(majority_vote)

        return np.array(final_predictions)

base_dir = os.path.dirname(os.path.abspath(__file__))
scaler_path = os.path.join(base_dir, 'fraud_scaler.pkl')
model_path = os.path.join(base_dir, 'fraud_model.pkl')

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)

with open(model_path, 'rb') as f:
    model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict_fraud():
    try:
        data = request.json
        features = ['amt', 'city_pop', 'lat', 'long', 'gender']
        input_data = pd.DataFrame([[
            float(data['amt']),
            float(data['city_pop']),
            float(data['lat']),
            float(data['long']),
            int(data['gender'])
        ]], columns=features)
        
        scaled_input = scaler.transform(input_data)
        scaled_df = pd.DataFrame(scaled_input, columns=features)
        
        prediction = model.predict(scaled_df)[0]
        
        return jsonify({
            'status': 'success', 
            'prediction': int(prediction)
        })
    except Exception as e:
        return jsonify({
            'status': 'error', 
            'message': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)