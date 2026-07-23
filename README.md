@"
# 🎓 Student Placement Prediction System

A comprehensive machine learning project that predicts student placement outcomes based on academic performance, skills, internships, and projects.

## 📊 Project Overview

This project uses multiple ML algorithms to predict whether a student will be placed in a company. It includes data analysis, visualization, and model comparison.

## ✨ Features

- **Multiple ML Models**: Logistic Regression, Random Forest, SVM, Decision Tree, Gradient Boosting, KNN, Naive Bayes
- **Best Accuracy**: 78% with Logistic Regression
- **Comprehensive Visualizations**: 7+ charts and graphs
- **Feature Importance Analysis**: Identifies key factors affecting placement
- **Interactive Predictions**: Test with custom student profiles

## 📁 Project Files

- `placement_prediction.py` - Main ML script
- `placement_data.csv` - Dataset (1000 students)
- `placement_model.pkl` - Trained model
- `scaler.pkl` - Feature scaler
- `label_encoders.pkl` - Categorical encoders
- `placement_report.txt` - Auto-generated summary report
- Various PNG files - Visualizations and charts

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/Placement_Predictor.git
cd Placement_Predictor

# Install dependencies
pip install -r requirements.txt
```

## 💻 Usage

```bash
# Run the main script
python placement_prediction.py
```

## 📟 Sample Terminal Output

```
✓ Dataset created!
Dataset Shape: (1000, 10)

Placement Distribution:
Placed
1    600
0    400
Name: count, dtype: int64

Placement Rate: 60.0 %

Correlation with Placement:
Placed              1.000000
Internships         0.354731
Technical_Skills    0.343528
CGPA                0.271864
Projects            0.243386
Certifications      0.015618
Soft_Skills         0.012037
IQ                 -0.018612

Logistic Regression Accuracy: 0.7800
Decision Tree Accuracy: 0.6850
Random Forest Accuracy: 0.7400
Gradient Boosting: 0.7400
SVM: 0.7550
KNN: 0.7250
Naive Bayes: 0.7650

Detailed Metrics for Logistic Regression:
Accuracy:  0.7800
Precision: 0.8393
Recall:    0.7833
F1-Score:  0.8103

Confusion Matrix:
[[62 18]
 [26 94]]

============================================================
STUDENT PLACEMENT PREDICTOR
============================================================
Enter CGPA (5.5-10): 8.1
Enter IQ (70-150): 110
Enter Technical Skills (0-100): 80
Enter Soft Skills (0-100): 70
Enter Number of Internships (0-4): 1
Enter Number of Projects (0-10): 4
Enter Number of Certifications (0-8): 6
Enter Stream (CS/IT/ECE/Mech/Civil): CS
Enter Gender (Male/Female): Female

============================================================
PREDICTION RESULT
============================================================
Status: ✓ PLACED
Confidence: 62.84%
============================================================
```

## 📈 Results

- **Best Model**: Logistic Regression
- **Accuracy**: 78.00%
- **Precision**: 83.93%
- **Recall**: 78.33%
- **F1-Score**: 81.03%

## 🎯 Key Findings

- **Top Predictors**: Internships, Technical Skills, CGPA
- **CS Stream**: Highest placement rate at 64.3%
- **Internships**: Strongest correlation (0.35) with placement
- **CGPA Threshold**: 7.5+ significantly increases chances

## 📊 Dataset Features

- CGPA (5.5 - 10.0)
- IQ Score (70 - 150)
- Technical Skills (0 - 100)
- Soft Skills (0 - 100)
- Internships (0 - 4)
- Projects (0 - 10)
- Certifications (0 - 8)
- Stream (CS, IT, ECE, Mechanical, Civil)
- Gender (Male, Female)

## 🤖 Models Used & Accuracy

| Rank | Model | Accuracy |
|------|-------|----------|
| 1 ⭐ | Logistic Regression | 78.00% |
| 2 | Naive Bayes | 76.50% |
| 3 | SVM | 75.50% |
| 4 | Random Forest | 74.00% |
| 4 | Gradient Boosting | 74.00% |
| 5 | KNN | 72.50% |
| 6 | Decision Tree | 68.50% |

## 📸 Visualizations

| Chart | Description |
|-------|-------------|
| ![Placement Distribution](Figure_1.png) | Placement Distribution (Pie Chart) |
| ![Feature Bar Chart](Figure_2.png) | Feature-wise Bar Chart |
| ![Correlation Heatmap](Figure_3.png) | Feature Correlation Heatmap |
| ![Confusion Matrix](Figure_4.png) | Confusion Matrix |
| ![ROC Curve](Figure_5.png) | ROC Curve |
| ![Feature Importance](Figure_6.png) | Feature Importance (Horizontal Bar) |
| ![Prediction Summary](Figure_7.png) | Prediction Summary |

*(Place `Figure_1.png` – `Figure_7.png` in the repo root, or update the paths above to match your `outputs/` folder.)*

## 💡 Recommendations

**For Students:**
- Maintain CGPA above 7.5
- Complete 2+ internships
- Work on 4+ technical projects
- Obtain relevant certifications

**For Institutions:**
- Enhance technical skills training
- Facilitate internship opportunities
- Encourage project-based learning

## 🛠️ Technologies Used

- Python 3.x
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn

## 📝 License

This project is open source and available for educational purposes.

## 👤 Author

Created as a machine learning placement prediction project.

## 🙏 Acknowledgments

Dataset generated for educational and demonstration purposes.