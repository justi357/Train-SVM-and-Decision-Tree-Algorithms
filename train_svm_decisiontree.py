'''
#TRAINING SVM CLASSIFIER:
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X, y = datasets.load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Accuracy: {acc:.4f}')

import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt

# prepare dataframe (uses existing X and y)
features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df = pd.DataFrame(X, columns=features)
df['target'] = y

sns.set(style='whitegrid')

# 1) Class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df, palette='pastel')
plt.title('Class distribution')
plt.xlabel('Class')
plt.tight_layout()
plt.show()

# 2) Histograms (feature distributions)
df[features].hist(bins=15, figsize=(10,6), layout=(2,2), color='tab:blue', edgecolor='white')
plt.suptitle('Feature distributions', y=1.02)
plt.tight_layout()
plt.show()

# 3) Boxplots by class (to see spread and outliers)
plt.figure(figsize=(12,8))
for i, feat in enumerate(features, 1):
    plt.subplot(2,2,i)
    sns.boxplot(x='target', y=feat, data=df, palette='Set2')
    plt.title(f'{feat} by class')
plt.tight_layout()
plt.show()

# 4) Pairwise relationships (pairplot)
sns.pairplot(df, vars=features, hue='target', corner=True, plot_kws={'s':40, 'alpha':0.7})
plt.suptitle('Pairwise relationships (colored by class)', y=1.02)
plt.show()

# 5) Correlation heatmap
corr = df[features].corr()
plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Feature correlation matrix')
plt.tight_layout()
plt.show()

# 6) 2D PCA projection to inspect class separation
pca = PCA(n_components=2, random_state=42)
pc = pca.fit_transform(X)
df_pc = pd.DataFrame(pc, columns=['PC1','PC2'])
df_pc['target'] = y

plt.figure(figsize=(7,6))
sns.scatterplot(data=df_pc, x='PC1', y='PC2', hue='target', palette='deep', s=60, alpha=0.8)
plt.title(f'PCA (2 components) - explained variance: {pca.explained_variance_ratio_.sum():.2f}')
plt.axhline(0, color='gray', lw=0.5)
plt.axvline(0, color='gray', lw=0.5)
plt.legend(title='Class')
plt.tight_layout()
plt.show()
'''
#TRAINING DECISION TREE CLASSIFIER:
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load example dataset (Iris: replace with your data if needed)
iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
features = iris.feature_names

# Split data
X = df[features].values
y = df['target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Train Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# 1) KDE overlays per feature by class
plt.figure(figsize=(12, 8))
for i, feat in enumerate(features, 1):
    plt.subplot(2, 2, i)
    for cls in sorted(df['target'].unique()):
        sns.kdeplot(df.loc[df['target'] == cls, feat], label=f'class {cls}', fill=True, alpha=0.4)
    plt.title(f'KDE of {feat} by class')
    plt.xlabel(feat)
plt.tight_layout()
plt.show()

# 2) Violin plots
plt.figure(figsize=(12, 8))
for i, feat in enumerate(features, 1):
    plt.subplot(2, 2, i)
    sns.violinplot(x='target', y=feat, data=df, palette='Set3', inner='quartile')
    plt.title(f'Violin: {feat} by class')
plt.tight_layout()
plt.show()

# 3) Pairwise scatter with KDE on diagonal
g = sns.PairGrid(df, vars=features, hue='target', corner=True, height=2.4)
g.map_lower(sns.scatterplot, s=20, alpha=0.7)
g.map_diag(sns.kdeplot, fill=True, alpha=0.5)
g.add_legend(title='Class')
plt.suptitle('Pairwise scatter + KDE diagonal', y=1.02)
plt.show()

# 4) t-SNE 2D projection
tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
X_tsne = tsne.fit_transform(X)
df_tsne = pd.DataFrame(X_tsne, columns=['TSNE1', 'TSNE2'])
df_tsne['target'] = y

plt.figure(figsize=(7,6))
sns.scatterplot(data=df_tsne, x='TSNE1', y='TSNE2', hue='target', palette='tab10', s=60, alpha=0.85)
plt.title('t-SNE (2D)')
plt.tight_layout()
plt.show()

# 5) Confusion matrix
cm = confusion_matrix(y_test, dt_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Decision Tree Confusion Matrix')
plt.tight_layout()
plt.show()

# 6) Feature importances: Decision Tree
importances = dt_model.feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=True)

plt.figure(figsize=(6,4))
feat_imp.plot(kind='barh', color='teal')
plt.title('Decision Tree Feature Importances')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

# 7) Correlation clustermap
sns.clustermap(df[features].corr(), annot=True, cmap='coolwarm', center=0, figsize=(6,6))
plt.suptitle('Feature Correlation (clustered)', y=1.05)
plt.show()