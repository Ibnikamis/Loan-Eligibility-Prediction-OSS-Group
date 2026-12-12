import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE

# Import group contributions
from data_validation import validate_dataset
from eda_improvements import display_eda_improvements


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Loan Prediction App",
    layout="wide"
)

st.title("🏦 Loan Eligibility Prediction – Streamlit App")


# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload BANK_CUSTOMER_DATA.csv",
    type=["csv"]
)


if uploaded_file is not None:

    B = pd.read_csv(uploaded_file)
    B.columns = B.columns.str.strip()


    # --------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------

    st.header("🔎 Dataset Validation")

    validation = validate_dataset(B)

    if validation["errors"]:

        st.error("Dataset validation failed!")

        for error in validation["errors"]:
            st.error(error)

        st.stop()

    if validation["warnings"]:

        st.warning("Dataset validation warnings:")

        for warning in validation["warnings"]:
            st.warning(warning)

    st.success("Dataset validation passed!")


    # --------------------------------------------------
    # DATASET PREVIEW
    # --------------------------------------------------

    st.subheader("📌 Dataset Preview")
    st.dataframe(B.head())


    # --------------------------------------------------
    # EXPLORATORY DATA ANALYSIS
    # --------------------------------------------------

    st.header("📊 Exploratory Data Analysis")


    # Loan Status Count
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.countplot(
        x="Loan_Status",
        data=B,
        ax=ax
    )

    ax.set_title("Loan Status Distribution")
    st.pyplot(fig)


    # CIBIL Score
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.histplot(
        B["Cibil_Score"],
        kde=True,
        ax=ax
    )

    ax.set_title("Distribution of CIBIL Score")
    st.pyplot(fig)


    # Income vs Loan
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.boxplot(
        x="Loan_Status",
        y="Annual_Income",
        data=B,
        ax=ax
    )

    ax.set_title("Annual Income vs Loan Status")
    st.pyplot(fig)


    # CIBIL vs Loan
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.boxplot(
        x="Loan_Status",
        y="Cibil_Score",
        data=B,
        ax=ax
    )

    ax.set_title("CIBIL Score vs Loan Status")
    st.pyplot(fig)


    # Heatmap
    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        B.corr(numeric_only=True),
        annot=True,
        cmap="YlGnBu",
        ax=ax
    )

    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)


    # --------------------------------------------------
    # MUHAMMAD'S ADDITIONAL EDA CONTRIBUTION
    # --------------------------------------------------

    display_eda_improvements(B)


    # --------------------------------------------------
    # DATA ENCODING
    # --------------------------------------------------

    for col in [
        "Gender",
        "Marital_Status",
        "Education",
        "Existing_Loan",
        "Loan_Status"
    ]:

        B[col] = B[col].astype(str).str.strip().str.title()


    # Label Encoding
    label_enc = LabelEncoder()

    for col in ["Existing_Loan", "Loan_Status"]:

        B[col] = label_enc.fit_transform(B[col])


    # One-Hot Encoding
    onehot_enc = OneHotEncoder(
        drop="first",
        sparse_output=False
    )

    onehot_df = pd.DataFrame(
        onehot_enc.fit_transform(
            B[["Gender", "Marital_Status"]]
        ),
        columns=onehot_enc.get_feature_names_out(
            ["Gender", "Marital_Status"]
        ),
        index=B.index
    )

    B = pd.concat(
        [
            B.drop(["Gender", "Marital_Status"], axis=1),
            onehot_df
        ],
        axis=1
    )


    # Ordinal Encoding for Education
    edu_order = [
        ["High School", "Graduate", "Postgraduate", "Phd"]
    ]

    ord_enc = OrdinalEncoder(
        categories=edu_order,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    B["Education"] = ord_enc.fit_transform(
        B[["Education"]]
    )


    # --------------------------------------------------
    # ALIYU'S MODEL IMPROVEMENT
    # ADDITIONAL FEATURES
    # --------------------------------------------------

    features = [
        "Annual_Income",
        "Gold_Assets",
        "Education",
        "Bank_Balance",
        "Land_Assets",
        "Cibil_Score",
        "Existing_Loan"
    ]

    X = B[features]
    y = B["Loan_Status"]


    # --------------------------------------------------
    # TRAIN-TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )


    # --------------------------------------------------
    # SMOTE
    # --------------------------------------------------

    sm = SMOTE(random_state=42)

    X_train_res, y_train_res = sm.fit_resample(
        X_train,
        y_train
    )


    # --------------------------------------------------
    # RANDOM FOREST MODEL
    # --------------------------------------------------

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=7,
        class_weight="balanced",
        random_state=42
    )

    rf_model.fit(
        X_train_res,
        y_train_res
    )


    # --------------------------------------------------
    # ALIYU'S FEATURE IMPORTANCE CONTRIBUTION
    # --------------------------------------------------

    st.header("🔍 Feature Importance")

    importance_df = pd.DataFrame(
        {
            "Feature": X.columns,
            "Importance": rf_model.feature_importances_
        }
    ).sort_values(
        by="Importance",
        ascending=False
    )


    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df,
        ax=ax
    )

    ax.set_title("Feature Importance in Loan Prediction")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")

    st.pyplot(fig)

    st.subheader("Feature Importance Values")
    st.dataframe(importance_df)


    # --------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------

    y_train_pred = rf_model.predict(X_train)
    y_test_pred = rf_model.predict(X_test)

    y_prob = rf_model.predict_proba(X_test)[:, 1]


    # --------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------

    st.header("📈 Model Performance")

    accuracy = accuracy_score(
        y_test,
        y_test_pred
    )

    precision = precision_score(
        y_test,
        y_test_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_test_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_test_pred,
        zero_division=0
    )

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    test_accuracy = accuracy_score(
        y_test,
        y_test_pred
    )


    st.write(f"**Accuracy:** {accuracy:.4f}")
    st.write(f"**Precision:** {precision:.4f}")
    st.write(f"**Recall:** {recall:.4f}")
    st.write(f"**F1 Score:** {f1:.4f}")
    st.write(f"**Training Accuracy:** {train_accuracy:.4f}")
    st.write(f"**Testing Accuracy:** {test_accuracy:.4f}")


    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_test_pred
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)


    # --------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------

    st.subheader("Classification Report")

    st.text(
        classification_report(
            y_test,
            y_test_pred,
            zero_division=0
        )
    )


    # --------------------------------------------------
    # FINAL LOAN PREDICTIONS
    # --------------------------------------------------

    st.header("📋 Final Loan Predictions")

    pred_df = X_test.copy()

    pred_df["Customer_ID"] = B.loc[
        X_test.index,
        "Customer_ID"
    ].values

    pred_df["Predicted_Loan_Status"] = y_test_pred

    pred_df["Approval_Probability"] = y_prob


    pred_df["Predicted_Loan_Status"] = (
        pred_df["Predicted_Loan_Status"]
        .map({1: "Yes", 0: "No"})
    )


    final_df = pred_df[
        [
            "Customer_ID",
            "Predicted_Loan_Status",
            "Approval_Probability"
        ]
    ].sort_values(
        by="Approval_Probability",
        ascending=False
    ).reset_index(
        drop=True
    )


    st.dataframe(final_df)


    # --------------------------------------------------
    # SUMMARY REPORT
    # --------------------------------------------------

    st.header("📘 Summary Report")

    approved = (
        final_df["Predicted_Loan_Status"] == "Yes"
    ).sum()

    rejected = (
        final_df["Predicted_Loan_Status"] == "No"
    ).sum()


    st.write(
        f"**Total Customers Evaluated:** {len(final_df)}"
    )

    st.write(
        f"**Approved Customers:** {approved}"
    )

    st.write(
        f"**Rejected Customers:** {rejected}"
    )


else:

    st.info("📂 Please upload a CSV file to begin.")      