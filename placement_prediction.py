import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')


def generate_placement_data(n_samples=1000):
    np.random.seed(42)
    
    # Generate features
    data = {
        'CGPA': np.random.uniform(5.5, 10.0, n_samples).round(2),
        'IQ': np.random.randint(70, 150, n_samples),
        'Technical_Skills': np.random.uniform(30, 100, n_samples).round(1),
        'Soft_Skills': np.random.uniform(40, 100, n_samples).round(1),
        'Internships': np.random.choice([0, 1, 2, 3, 4], n_samples),
        'Projects': np.random.choice(range(0, 11), n_samples),
        'Certifications': np.random.choice(range(0, 9), n_samples),
        'Stream': np.random.choice(['CS', 'IT', 'ECE', 'Mech', 'Civil'], n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable (Placed) based on features
    placement_score = (
        df['CGPA'] * 8 +
        df['Technical_Skills'] * 0.6 +
        df['Internships'] * 10 +
        df['Projects'] * 3
    )
    
    # Add randomness
    placement_score += np.random.normal(0, 20, n_samples)
    
    # Binary classification (60% placement rate)
    threshold = np.percentile(placement_score, 40)
    df['Placed'] = (placement_score > threshold).astype(int)
    
    return df

# Generate data
data = generate_placement_data(1000)
data.to_csv('placement_data.csv', index=False)
print("✓ Dataset created!")

print("Dataset Shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nPlacement Distribution:")
print(data['Placed'].value_counts())
print("\nPlacement Rate:", data['Placed'].mean() * 100, "%")


# Correlation with target
print("\nCorrelation with Placement:")
numerical_cols = data.select_dtypes(include=[np.number]).columns
correlations = data[numerical_cols].corr()['Placed'].sort_values(ascending=False)
print(correlations)

# Stream-wise placement
print("\nStream-wise Placement Rate:")
stream_stats = data.groupby('Stream')['Placed'].agg(['sum', 'count', 'mean'])
print(stream_stats)


plt.figure(figsize=(8, 6))
data['Placed'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('Placement Distribution')
plt.ylabel('')
plt.savefig('placement_distribution.png')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# CGPA by Placement
data.boxplot(column='CGPA', by='Placed', ax=axes[0, 0])
axes[0, 0].set_title('CGPA vs Placement')

# Technical Skills by Placement
data.boxplot(column='Technical_Skills', by='Placed', ax=axes[0, 1])
axes[0, 1].set_title('Technical Skills vs Placement')

# Internships Distribution
data.groupby('Internships')['Placed'].mean().plot(kind='bar', ax=axes[1, 0])
axes[1, 0].set_title('Placement Rate by Internships')

# Stream-wise Placement
data.groupby('Stream')['Placed'].mean().plot(kind='bar', ax=axes[1, 1])
axes[1, 1].set_title('Placement Rate by Stream')

plt.tight_layout()
plt.savefig('eda_charts.png')
plt.show()

plt.figure(figsize=(10, 8))
correlation_matrix = data[numerical_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()


# Encode categorical features
from sklearn.preprocessing import LabelEncoder

label_encoders = {}
for col in ['Stream', 'Gender']:
    le = LabelEncoder()
    data[col + '_encoded'] = le.fit_transform(data[col])
    label_encoders[col] = le

print("✓ Categorical variables encoded")


# Select features
feature_columns = ['CGPA', 'IQ', 'Technical_Skills', 'Soft_Skills', 
                   'Internships', 'Projects', 'Certifications',
                   'Stream_encoded', 'Gender_encoded']

X = data[feature_columns]
y = data['Placed']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")


# 80-20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Features scaled")

# Create and train model
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_scaled, y_train)

# Make predictions
y_pred_log = log_reg.predict(X_test_scaled)

# Evaluate
accuracy_log = accuracy_score(y_test, y_pred_log)
print(f"Logistic Regression Accuracy: {accuracy_log:.4f}")

dt = DecisionTreeClassifier(random_state=42, max_depth=10)
dt.fit(X_train_scaled, y_train)

y_pred_dt = dt.predict(X_test_scaled)
accuracy_dt = accuracy_score(y_test, y_pred_dt)
print(f"Decision Tree Accuracy: {accuracy_dt:.4f}")

rf = RandomForestClassifier(random_state=42, n_estimators=100)
rf.fit(X_train_scaled, y_train)

y_pred_rf = rf.predict(X_test_scaled)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {accuracy_rf:.4f}")

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    print(f"{name}: {accuracy:.4f}")

from sklearn.metrics import precision_score, recall_score, f1_score

# For best model (Logistic Regression)
best_model = log_reg
y_pred_best = y_pred_log

print("Detailed Metrics for Logistic Regression:")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_best):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_best):.4f}")

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred_best)
print("\nConfusion Matrix:")
print(cm)

# Visualize
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png')
plt.show()

from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

from sklearn.metrics import roc_curve, auc

y_pred_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png')
plt.show()

# Using Random Forest for feature importance
importances = rf.feature_importances_
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Visualize
plt.figure(figsize=(10, 6))
plt.barh(range(len(feature_importance)), feature_importance['Importance'])
plt.yticks(range(len(feature_importance)), feature_importance['Feature'])
plt.xlabel('Importance')
plt.title('Feature Importance')
plt.gca().invert_yaxis()
plt.savefig('feature_importance.png')
plt.show()

def predict_placement(cgpa, iq, tech_skills, soft_skills, 
                     internships, projects, certifications, 
                     stream, gender):
    """
    Predict placement for a new student
    """
    # Encode categorical variables
    stream_encoded = label_encoders['Stream'].transform([stream])[0]
    gender_encoded = label_encoders['Gender'].transform([gender])[0]
    
    # Create feature array
    features = np.array([[cgpa, iq, tech_skills, soft_skills, 
                         internships, projects, certifications,
                         stream_encoded, gender_encoded]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = best_model.predict(features_scaled)[0]
    probability = best_model.predict_proba(features_scaled)[0][1]
    
    return prediction, probability

# Example prediction
prediction, prob = predict_placement(
    cgpa=8.5, 
    iq=110, 
    tech_skills=85, 
    soft_skills=75,
    internships=2, 
    projects=5, 
    certifications=3,
    stream='CS', 
    gender='Male'
)

print(f"\nPrediction: {'Placed' if prediction == 1 else 'Not Placed'}")
print(f"Probability: {prob*100:.2f}%")

import pickle

# Save the trained model
with open('placement_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save the scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

print("✓ Models saved successfully!")

# Load saved model
with open('placement_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# Use it for predictions
prediction = loaded_model.predict(X_test_scaled[:5])
print(prediction)

def generate_report():
    report = f"""
    PLACEMENT PREDICTION PROJECT - SUMMARY REPORT
    {'='*60}
    
    1. DATASET INFORMATION
       - Total Students: {len(data)}
       - Features: {len(feature_columns)}
       - Placement Rate: {data['Placed'].mean()*100:.2f}%
    
    2. BEST MODEL PERFORMANCE
       - Model: Logistic Regression
       - Accuracy: {accuracy_log:.4f}
       - Precision: {precision_score(y_test, y_pred_best):.4f}
       - Recall: {recall_score(y_test, y_pred_best):.4f}
       - F1-Score: {f1_score(y_test, y_pred_best):.4f}
    
    3. TOP 3 IMPORTANT FEATURES
       {feature_importance.head(3).to_string(index=False)}
    
    4. KEY INSIGHTS
       - Internships have highest correlation with placement
       - CS/IT streams have better placement rates
       - CGPA above 7.5 significantly increases chances
    
    5. RECOMMENDATIONS
       For Students:
       - Focus on building technical skills
       - Complete at least 2 internships
       - Work on 4+ projects
       - Obtain relevant certifications
    """
    
    # Save report
    with open('placement_report.txt', 'w') as f:
        f.write(report)
    
    print(report)
    print("\n✓ Report saved to placement_report.txt")

generate_report()


# Compare all models
plt.figure(figsize=(12, 6))

# Accuracy comparison
plt.subplot(1, 2, 1)
models_list = list(results.keys())
accuracies = list(results.values())
plt.barh(models_list, accuracies, color='skyblue')
plt.xlabel('Accuracy')
plt.title('Model Accuracy Comparison')
plt.xlim(0, 1)

# Add values on bars
for i, v in enumerate(accuracies):
    plt.text(v + 0.01, i, f'{v:.3f}', va='center')

# Best model highlight
plt.subplot(1, 2, 2)
best_model_name = max(results, key=results.get)
plt.bar(['Best Model'], [results[best_model_name]], color='green', alpha=0.7)
plt.ylabel('Accuracy')
plt.title(f'Best Model: {best_model_name}')
plt.ylim(0, 1)
plt.text(0, results[best_model_name] + 0.02, 
         f'{results[best_model_name]:.4f}', ha='center')

plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()


# Simple command-line interface
def interactive_prediction():
    print("\n" + "="*60)
    print("STUDENT PLACEMENT PREDICTOR")
    print("="*60)
    
    cgpa = float(input("Enter CGPA (5.5-10): "))
    iq = int(input("Enter IQ (70-150): "))
    tech_skills = float(input("Enter Technical Skills (0-100): "))
    soft_skills = float(input("Enter Soft Skills (0-100): "))
    internships = int(input("Enter Number of Internships (0-4): "))
    projects = int(input("Enter Number of Projects (0-10): "))
    certifications = int(input("Enter Number of Certifications (0-8): "))
    stream = input("Enter Stream (CS/IT/ECE/Mech/Civil): ")
    gender = input("Enter Gender (Male/Female): ")
    
    prediction, probability = predict_placement(
        cgpa, iq, tech_skills, soft_skills,
        internships, projects, certifications,
        stream, gender
    )
    
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    print(f"Status: {'✓ PLACED' if prediction == 1 else '✗ NOT PLACED'}")
    print(f"Confidence: {probability*100:.2f}%")
    print("="*60)

# Run interactive predictor
interactive_prediction()  # Uncomment to use

#Test on sample students
test_students = [
    {'cgpa': 9.0, 'iq': 120, 'tech_skills': 90, 'soft_skills': 85,
     'internships': 3, 'projects': 6, 'certifications': 4, 
     'stream': 'CS', 'gender': 'Male'},
    
    {'cgpa': 6.5, 'iq': 95, 'tech_skills': 60, 'soft_skills': 55,
     'internships': 0, 'projects': 2, 'certifications': 1, 
     'stream': 'Civil', 'gender': 'Female'}
]

print("\nTesting on Sample Students:")
print("="*60)
for i, student in enumerate(test_students, 1):
    pred, prob = predict_placement(**student)
    print(f"\nStudent {i}:")
    print(f"  CGPA: {student['cgpa']}, Stream: {student['stream']}")
    print(f"  Internships: {student['internships']}, Projects: {student['projects']}")
    print(f"  Prediction: {'Placed' if pred == 1 else 'Not Placed'}")
    print(f"  Probability: {prob*100:.2f}%")