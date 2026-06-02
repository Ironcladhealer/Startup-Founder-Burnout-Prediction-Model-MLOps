import os
from pathlib import Path
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def train_pipeline():
    print("🚀 Step 1: Loading Dataset...")
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    data_path = repo_root / "data" / "startup_founder_burnout_2026.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {data_path}")
        
    df = pd.read_csv(data_path)
    
    print("🛡️ Step 2: Removing Target Leaks & Separating Features...")
    target = 'Startup_Failure_Flag'
    # Drop columns that give away the answer or are tied directly to the target
    data_leaks = [
        'Shutdown_Probability', 'Shutdown_Risk', 
        'Founder_Burnout_Flag', 'Burnout_Level', 'Burnout_Score'
    ]
    
    X = df.drop(columns=[target] + data_leaks)
    y = df[target]
    
    print("📝 Step 3: Handling Categorical Features natively...")
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # Cast all string columns to pandas 'category' type
    for col in categorical_cols:
        X[col] = X[col].astype('category')
        
    # Split into Train and Test sets (80% train, 20% test) using stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("🏋️ Step 4: Training XGBoost Classifier...")
    # 'hist' tree method is required for native categorical support
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        random_state=42,
        enable_categorical=True,
        tree_method='hist'
    )
    
    model.fit(X_train, y_train)
    
    print("📊 Step 5: Evaluating Model...")
    predictions = model.predict(X_test)
    print(f"✅ Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, predictions))
    
    print("💾 Step 6: Serializing Model and Metadata...")
    model_dir = repo_root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "xgboost_model.json"
    model.save_model(str(model_path))
    print(f"🎉 Training complete! Model saved to '{model_path}'")

if __name__ == "__main__":
    train_pipeline()