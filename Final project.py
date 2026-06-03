
#Data loading
import pandas as pd
from sklearn.decomposition import PCA

df = pd.read_csv("Kaggle_AMR_Dataset.csv")

print(df.shape)
print(df.columns)
print(df.head())

##################################

###Data Cleaning




#Removing non_useful columns

df = df.drop(columns=[
    "Isolate_ID",
    "biosample",
    "bioproject",
    "taxonomy"
], errors="ignore")


df = df.fillna(0)

#Convert Categorical Columns

df = pd.get_dummies(df, drop_first=True)

#Separate Features and Target

X = df.drop("total_resistance_classes", axis=1)

y = df["total_resistance_classes"]


#Final Dataset

print(X.shape)
print(y.shape)


#############################

#EDA

#Resistance distribution

import matplotlib.pyplot as plt

plt.hist(y)

plt.title("Distribution of Resistance Classes")

plt.xlabel("Resistance Classes")
plt.ylabel("Frequency")

plt.show()


#Correlation Heatmap

import seaborn as sns

plt.figure(figsize=(10,8))

sns.heatmap(X.corr())

plt.title("Feature Correlation Heatmap")

plt.show()

#Top Resistance Gene Frequencies



#cleaning
gene_cols = [col for col in df.columns if col.startswith("gene_")]

print(len(gene_cols))
print(gene_cols[:10])


for col in gene_cols[:10]:
    print(col, df[col].unique())


gene_cols = [col for col in df.columns if col.startswith("gene_")]

constant_cols = [col for col in gene_cols if df[col].nunique() == 1]

print("Constant gene columns:", len(constant_cols))

df = df.drop(columns=constant_cols)

print(df.shape)

#plotting

gene_cols = [col for col in df.columns if col.startswith("gene_")]

print("Total gene columns:", len(gene_cols))

gene_counts = df[gene_cols].sum().sort_values(ascending=False)

print("gene counts:",gene_counts)

import matplotlib.pyplot as plt

top_genes = gene_counts.head(10)

plt.figure(figsize=(10,5))
top_genes.plot(kind="bar")

plt.title("Top Resistance Genes (After Cleaning)")
plt.xlabel("Gene")
plt.ylabel("Number of Isolates")

plt.xticks(rotation=45)
plt.tight_layout()

plt.show()




#Total AMR genes vs Resistance classes

plt.scatter(X["total_amr_genes"], y)

plt.xlabel("Total AMR Genes")
plt.ylabel("Resistance Classes")

plt.title("AMR Genes vs Resistance Level")

plt.show()




#PCA and feature selection

#Step 1 — Prepare X and y

X = df.drop(columns=["total_resistance_classes"])
y = df["total_resistance_classes"]

print(X.shape)

#Step 2 — Remove Low-Variance Features

from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.01)

X_var = selector.fit_transform(X)

print("Original shape:", X.shape)
print("After variance threshold:", X_var.shape)


#Step 3 — Standardize Features

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_var)

#from sklearn.decomposition import PCA

pca = PCA(n_components=10)

X_pca = pca.fit_transform(X_scaled)

print(X_pca.shape)


#Step 5 — Check Explained Variance

import numpy as np

print(pca.explained_variance_ratio_)
print("Total explained variance:", np.sum(pca.explained_variance_ratio_))


#Plot PCA variance

import matplotlib.pyplot as plt

plt.plot(np.cumsum(pca.explained_variance_ratio_))

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")

plt.title("PCA Explained Variance")

plt.show()


#############################

#regression:

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)


#confusion matrix

import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Resistance Classes")
plt.ylabel("Predicted Resistance Classes")
plt.title("Actual vs Predicted Resistance Classes")
plt.show()



################################################

#Antibiotic Recommendation Simulation

#Step 1 — Create Risk Categories from Predictions

def resistance_risk(pred):
    if pred <= 22:
        return "Low"
    elif pred <= 23.5:
        return "Moderate"
    else:
        return "High"

#Map Resistance Level to Antibiotic Recommendation

def recommend_antibiotic(pred):
    if pred <= 22:
        return {
            "risk_level": "Low",
            "recommendation": "Standard first-line antibiotics may be considered.",
            "avoid": "No major restrictions in this simulation."
        }
    elif pred <= 23.5:
        return {
            "risk_level": "Moderate",
            "recommendation": "Use caution; consider second-line or combination therapy.",
            "avoid": "Avoid relying only on standard first-line antibiotics."
        }
    else:
        return {
            "risk_level": "High",
            "recommendation": "Consider reserve or specialist-guided antibiotic therapy.",
            "avoid": "Avoid standard empirical antibiotics due to high predicted resistance burden."
        }


#Step 3 — Generate Recommendations for Test Samples

recommendations = []

for i, pred in enumerate(y_pred):
    result = recommend_antibiotic(pred)
    recommendations.append({
        "Sample": i,
        "Actual_Resistance": y_test.iloc[i] if hasattr(y_test, "iloc") else list(y_test)[i],
        "Predicted_Resistance": round(pred, 2),
        "Risk_Level": result["risk_level"],
        "Recommendation": result["recommendation"],
        "Avoid": result["avoid"]
    })


#Step 4 — Convert to a Table


import pandas as pd

rec_df = pd.DataFrame(recommendations)
print(rec_df)



import matplotlib.pyplot as plt

rec_df["Risk_Level"].value_counts().plot(kind="bar")
plt.title("Predicted Resistance Risk Levels")
plt.xlabel("Risk Level")
plt.ylabel("Number of Test Samples")
plt.show()

pd.set_option("display.max_colwidth", None)
print(rec_df.to_string(index=False))


#Feature impotance


from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import matplotlib.pyplot as plt

# Use cleaned features before PCA
X_full = df.drop(columns=["total_resistance_classes"])
y_full = df["total_resistance_classes"]

model_full = RandomForestRegressor(n_estimators=200, random_state=42)
model_full.fit(X_full, y_full)

importances = pd.Series(model_full.feature_importances_, index=X_full.columns)
top_importances = importances.sort_values(ascending=False).head(10)

print(top_importances)

plt.figure(figsize=(10,5))
top_importances.sort_values().plot(kind="barh")
plt.title("Top 10 Important Features for Resistance Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()