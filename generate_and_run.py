import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, ConfusionMatrixDisplay)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── GENERATE DATASET ───────────────────────────────────────────────────────
n = 900
attendance = np.random.randint(40, 100, n)
study_hours = np.clip(np.random.exponential(4, n), 0.5, 12).round(1)
assignments = np.random.randint(0, 11, n)  # out of 10
internal_marks = np.clip(
    attendance * 0.3 + study_hours * 4 + assignments * 1.5 + np.random.normal(0, 8, n),
    0, 100).round(1)

# risk score → final result
risk_score = (
    (100 - attendance) * 0.4 +
    (10 - study_hours) * 2 +
    (10 - assignments) * 1.5 +
    (60 - internal_marks) * 0.3
)

# Risk level
risk_level = np.where(risk_score > 35, 'High Risk',
             np.where(risk_score > 15, 'Medium Risk', 'Low Risk'))

final_result = np.where(risk_score > 30, 'Fail', 'Pass')

df = pd.DataFrame({
    'attendance': attendance,
    'study_hours': study_hours,
    'assignments_completed': assignments,
    'internal_marks': internal_marks,
    'risk_level': risk_level,
    'final_result': final_result
})
df.to_csv('data/student_performance.csv', index=False)
print("✅ Dataset saved")
print(df['final_result'].value_counts())
print(df['risk_level'].value_counts())

# ─── MODEL ──────────────────────────────────────────────────────────────────
le = LabelEncoder()
df['result_encoded'] = le.fit_transform(df['final_result'])  # 0=Fail, 1=Pass
features = ['attendance','study_hours','assignments_completed','internal_marks']
X = df[features]
y = df['result_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print(f"\n📊 Logistic Regression Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
print(f"📊 Decision Tree Accuracy:       {accuracy_score(y_test, dt_pred):.4f}")
print(classification_report(y_test, dt_pred, target_names=['Fail','Pass']))

# ─── VISUALIZATIONS ─────────────────────────────────────────────────────────
plt.style.use('dark_background')
colors = ['#FF6B6B','#4ECDC4','#FFE66D','#A8E6CF','#FF8B94','#74B9FF']

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.patch.set_facecolor('#0D0D1A')
fig.suptitle('🎓 Student Performance Risk Analytics', fontsize=22, fontweight='bold',
             color='white', y=1.01)

# 1. Study hours vs internal marks
ax = axes[0, 0]
for res, col in zip(['Pass','Fail'], [colors[1], colors[0]]):
    mask = df['final_result'] == res
    ax.scatter(df[mask]['study_hours'], df[mask]['internal_marks'],
               c=col, alpha=0.5, s=20, label=res, edgecolors='none')
ax.set_facecolor('#12122A')
ax.set_title('📚 Study Hours vs Internal Marks', color='white', fontsize=13, pad=10)
ax.set_xlabel('Study Hours/day', color='#8B949E')
ax.set_ylabel('Internal Marks', color='#8B949E')
ax.tick_params(colors='#8B949E')
for spine in ax.spines.values(): spine.set_color('#1E1E3A')
ax.legend(facecolor='#1E1E3A', edgecolor='#1E1E3A', labelcolor='white', fontsize=10)

# 2. Attendance vs result
ax = axes[0, 1]
pass_att = df[df['final_result']=='Pass']['attendance']
fail_att = df[df['final_result']=='Fail']['attendance']
ax.hist(pass_att, bins=20, alpha=0.7, color=colors[1], label='Pass', edgecolor=colors[1], linewidth=0.5)
ax.hist(fail_att, bins=20, alpha=0.7, color=colors[0], label='Fail', edgecolor=colors[0], linewidth=0.5)
ax.set_facecolor('#12122A')
ax.set_title('📅 Attendance Distribution by Result', color='white', fontsize=13, pad=10)
ax.set_xlabel('Attendance (%)', color='#8B949E')
ax.set_ylabel('Count', color='#8B949E')
ax.tick_params(colors='#8B949E')
for spine in ax.spines.values(): spine.set_color('#1E1E3A')
ax.legend(facecolor='#1E1E3A', edgecolor='#1E1E3A', labelcolor='white', fontsize=10)
ax.axvline(75, color='#FFE66D', linestyle='--', linewidth=1.5, label='75% mark')

# 3. Risk level pie
ax = axes[0, 2]
risk_counts = df['risk_level'].value_counts()
wedge_colors = [colors[0], colors[2], colors[1]]
wedges, texts, autotexts = ax.pie(
    risk_counts.values, labels=risk_counts.index,
    colors=wedge_colors, autopct='%1.1f%%', startangle=90,
    textprops={'color': 'white', 'fontsize': 11})
for at in autotexts: at.set_fontweight('bold')
ax.set_facecolor('#12122A')
ax.set_title('⚠️ Risk Level Distribution', color='white', fontsize=13, pad=10)

# 4. Confusion matrix - Decision Tree
ax = axes[1, 0]
cm = confusion_matrix(y_test, dt_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Fail','Pass'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_facecolor('#12122A')
ax.set_title(f'🔲 Decision Tree Confusion Matrix\nAccuracy: {accuracy_score(y_test, dt_pred):.2%}',
             color='white', fontsize=12, pad=10)
ax.tick_params(colors='#8B949E')
for spine in ax.spines.values(): spine.set_color('#1E1E3A')
ax.xaxis.label.set_color('#8B949E')
ax.yaxis.label.set_color('#8B949E')

# 5. Assignments vs marks
ax = axes[1, 1]
assign_marks = df.groupby('assignments_completed')['internal_marks'].mean()
ax.bar(assign_marks.index, assign_marks.values, color=colors[5], alpha=0.85,
       edgecolor='#74B9FF', linewidth=0.5)
ax.set_facecolor('#12122A')
ax.set_title('📝 Assignments Completed vs Avg Marks', color='white', fontsize=13, pad=10)
ax.set_xlabel('Assignments Completed (out of 10)', color='#8B949E')
ax.set_ylabel('Avg Internal Marks', color='#8B949E')
ax.tick_params(colors='#8B949E')
for spine in ax.spines.values(): spine.set_color('#1E1E3A')

# 6. Feature importance (DT)
ax = axes[1, 2]
fi = pd.Series(dt.feature_importances_, index=features).sort_values()
bar_colors_fi = [colors[1] if v > 0.2 else colors[3] for v in fi.values]
ax.barh(fi.index, fi.values, color=bar_colors_fi, alpha=0.85)
ax.set_facecolor('#12122A')
ax.set_title('🔍 Feature Importance (Decision Tree)', color='white', fontsize=13, pad=10)
ax.set_xlabel('Importance Score', color='#8B949E')
ax.tick_params(colors='#8B949E')
for spine in ax.spines.values(): spine.set_color('#1E1E3A')

plt.tight_layout(pad=2.5)
plt.savefig('outputs/student_risk_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0D0D1A')
plt.close()
print("✅ Dashboard saved")

metrics = {
    'LR_Accuracy': round(accuracy_score(y_test, lr_pred),4),
    'DT_Accuracy': round(accuracy_score(y_test, dt_pred),4),
    'Pass_count': int((df['final_result']=='Pass').sum()),
    'Fail_count': int((df['final_result']=='Fail').sum()),
    'High_risk_count': int((df['risk_level']=='High Risk').sum())
}
pd.Series(metrics).to_csv('outputs/model_metrics.csv', header=False)
print("✅ Metrics saved:", metrics)
