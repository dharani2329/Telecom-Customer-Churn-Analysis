import pandas as pd

from sklearn.metrics import accuracy_score

df = pd.read_csv("Telcom-Customer-Churn.csv")

print(df.head())

print(df.shape)

print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== CHURN DISTRIBUTION =====")
print(df["Churn"].value_counts())

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce")
print(df["TotalCharges"].dtype)

print("\n===== NUMERIC SUMMARY =====")

print(
    df[
        ["tenure",
         "MonthlyCharges",
         "TotalCharges"]
    ].describe()
)

print("\n===== CHURN BY CONTRACT =====")

print(
    pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== CHURN BY INTERNET SERVICE =====")

print(
    pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== TOTALCHARGES MISSING =====")

print(df["TotalCharges"].isnull().sum())
print(
    df[df["TotalCharges"].isnull()]
)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df = df.dropna()
print("\n===== TENURE BY CHURN =====")

print(
    df.groupby("Churn")["tenure"].describe()
)
print("\n===== MONTHLY CHARGES BY CHURN =====")

print(
    df.groupby("Churn")["MonthlyCharges"].describe()
)
print("\n===== CHURN BY PAYMENT METHOD =====")

print(
    pd.crosstab(
        df["PaymentMethod"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== CHURN BY TECH SUPPORT =====")

print(
    pd.crosstab(
        df["TechSupport"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== CHURN BY ONLINE SECURITY =====")

print(
    pd.crosstab(
        df["OnlineSecurity"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== CHURN BY ONLINE BACKUP =====")
print(pd.crosstab(df["OnlineBackup"], df["Churn"], normalize="index") * 100)

print("\n===== CHURN BY DEVICE PROTECTION =====")
print(pd.crosstab(df["DeviceProtection"], df["Churn"], normalize="index") * 100)

print("\n===== CHURN BY SENIOR CITIZEN =====")

print(
    pd.crosstab(
        df["SeniorCitizen"],
        df["Churn"],
        normalize="index"
    ) * 100
)

print("\n===== CHURN BY PARTNER =====")

print(
    pd.crosstab(
        df["Partner"],
        df["Churn"],
        normalize="index"
    ) * 100
)
df.to_csv("telecom_churn_cleaned.csv", index=False)

churn_rate = (
    df["Churn"]
    .value_counts(normalize=True)["Yes"]
    * 100
)

print(f"Churn Rate: {churn_rate:.2f}%")

df.to_csv(
    "telecom_churn_cleaned.csv",
    index=False
)

print("Dataset exported successfully!")

summary = {
    "Total Customers": len(df),
    "Churned Customers": len(df[df["Churn"] == "Yes"]),
    "Retained Customers": len(df[df["Churn"] == "No"]),
    "Churn Rate (%)": round(churn_rate, 2),
    "Average Tenure": round(df["tenure"].mean(), 2),
    "Average Monthly Charges": round(df["MonthlyCharges"].mean(), 2)
}

print(summary)

print(df.dtypes)

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print(df["Churn"].head())

df = df.drop("customerID", axis=1)

df_encoded = pd.get_dummies(
    df,
    drop_first=True
)

print(df_encoded.shape)

from sklearn.model_selection import train_test_split

X = df_encoded.drop("Churn", axis=1)

y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

print("Model Trained Successfully!")

y_pred = model.predict(X_test)

print(y_pred[:10])


accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"Accuracy: {accuracy:.2%}")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)