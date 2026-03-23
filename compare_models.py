import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

# Configure seaborn theme and matplotlib parameters for high-quality visuals
# Using 'whitegrid' for better readability of metric scores
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Inter', 'Roboto', 'Arial']

def load_and_preprocess_data():
    """
    Loads the Breast Cancer Wisconsin dataset, performs a train-test split, 
    and applies feature scaling.
    """
    # Standard binary classification dataset provided by Scikit-Learn
    # Target: 0 = Malignant, 1 = Benign
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    
    print(f"--- Data Loading ---")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Target Labels: {data.target_names}\n")
    
    # Split: 80% for training, 20% for testing to prevent overfitting
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features: Essential for many models, ensures feature parity
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Trains Random Forest, AdaBoost, and XGBoost models and evaluates 
    their performance across multiple core metrics.
    """
    # Model definition with standard robust hyperparameters
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100, 
            learning_rate=0.1, 
            random_state=42, 
            use_label_encoder=False, 
            eval_metric='logloss'
        )
    }
    
    results = []
    
    print(f"--- Model Training and Evaluation ---")
    for name, model in models.items():
        print(f"Training: {name}...")
        model.fit(X_train, y_train)
        
        # Predictive analytics: discrete labels and continuous probabilities
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Metric consolidation for side-by-side comparison
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        }
        results.append(metrics)
        
        # Detailed diagnostic output for each model
        print(f"Classification Report for {name}:")
        print(classification_report(y_test, y_pred))
        print("-" * 35)
        
    return pd.DataFrame(results)

def plot_comparison(results_df):
    """
    Generates and saves a multi-metric bar chart comparing model performance.
    """
    # Melt dataframe for easy multi-series visualization with Seaborn
    melted_df = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(12, 7))
    ax = sns.barplot(data=melted_df, x="Metric", y="Score", hue="Model", palette="viridis")
    
    # Chart styling and labeling
    plt.title("Classification Performance Comparison", fontsize=16, fontweight='bold', pad=20)
    plt.ylim(0, 1.15)
    plt.ylabel("Value (0-1)", fontsize=11)
    
    # Precision labeling on bars for exact numerical comparison
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9, fontweight='semibold')
        
    plt.legend(title="Ensemble Model", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Output persistence
    save_path = 'performance_comparison.png'
    plt.savefig(save_path, dpi=300)
    print(f"\nComparative visualization saved as: {save_path}")

def main():
    # 1. Load and scale data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # 2. Execute Training/Evaluation pipeline
    results_df = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # 3. Output Summary Table
    print("\nFinal Comparative Summary:")
    print(results_df.to_string(index=False))
    
    # 4. Highlight the top-performing model automatically
    best_acc_model = results_df.loc[results_df["Accuracy"].idxmax(), "Model"]
    print(f"\nOptimal Accuracy achieved by: {best_acc_model}")
    
    # 5. Generate Visual Performance Report
    plot_comparison(results_df)

if __name__ == "__main__":
    main()
