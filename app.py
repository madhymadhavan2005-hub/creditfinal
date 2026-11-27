import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

app = Flask(__name__)
DATASET_PATH = "credit_data.csv"


def load_or_create_dataset():
    """Loads credit_data.csv or generates a realistic 1,000-row dataset if missing."""
    if not os.path.exists(DATASET_PATH):
        np.random.seed(42)
        n = 1000
        annual_income = np.round(np.random.normal(52000, 18000, n).clip(15000, 140000), 0)
        dti_ratio = np.round(np.random.uniform(10, 80, n), 1)
        credit_history = np.round(np.random.uniform(0.5, 15.0, n), 1)
        loan_amount = np.round(np.random.uniform(3000, 45000, n), 0)
        missed_payments = np.random.poisson(0.8, n).clip(0, 6)

        logit = (
            -0.000045 * (annual_income - 50000)
            + 0.065 * (dti_ratio - 38)
            - 0.22 * (credit_history - 4.0)
            + 0.00005 * (loan_amount - 15000)
            + 0.85 * missed_payments
            - 0.6
        )
        prob = 1 / (1 + np.exp(-logit))
        default = (np.random.rand(n) < prob).astype(int)

        df = pd.DataFrame({
            "annual_income": annual_income,
            "dti_ratio": dti_ratio,
            "credit_history": credit_history,
            "loan_amount": loan_amount,
            "missed_payments": missed_payments,
            "default": default
        })
        df.to_csv(DATASET_PATH, index=False)

    return pd.read_csv(DATASET_PATH)


df = load_or_create_dataset()
FEATURES = ["annual_income", "dti_ratio", "credit_history", "loan_amount", "missed_payments"]
FEATURE_LABELS = {
    "annual_income": "Annual Income",
    "dti_ratio": "Debt-to-Income (DTI)",
    "credit_history": "Credit History Length",
    "loan_amount": "Requested Loan Amount",
    "missed_payments": "Past Missed Payments"
}

X = df[FEATURES]
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred)
MODEL_METRICS = {
    "accuracy": round(accuracy_score(y_test, y_pred) * 100, 1),
    "precision": round(precision_score(y_test, y_pred) * 100, 1),
    "recall": round(recall_score(y_test, y_pred) * 100, 1),
    "tn": int(cm[0, 0]),
    "fp": int(cm[0, 1]),
    "fn": int(cm[1, 0]),
    "tp": int(cm[1, 1]),
    "dataset_rows": int(len(df)),
    "default_rate": round(df["default"].mean() * 100, 1),
    "mean_income": round(df["annual_income"].mean(), 2),
    "var_income": float(df["annual_income"].var()),
    "weights": {FEATURE_LABELS[f]: round(float(w), 3) for f, w in zip(FEATURES, model.coef_[0])},
    "bias": round(float(model.intercept_[0]), 3)
}


def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def binary_cross_entropy(y_true, y_pred_prob):
    eps = 1e-12
    p = np.clip(y_pred_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def train_gradient_descent(X_mat, y_vec, lr=0.1, epochs=200):
    """
    Runs batch gradient descent on standardized training features to minimize
    Binary Cross-Entropy J(w, b).
    """
    m, n_features = X_mat.shape
    y_arr = y_vec.to_numpy(dtype=float)
    w = np.zeros(n_features, dtype=float)
    b = 0.0

    loss_history = []
    epoch_labels = []
    step_interval = max(1, epochs // 25)

    initial_loss = binary_cross_entropy(y_arr, sigmoid(X_mat @ w + b))
    loss_history.append(round(initial_loss, 5))
    epoch_labels.append(0)

    diverged = False
    for epoch in range(1, epochs + 1):
        z = X_mat @ w + b
        y_hat = sigmoid(z)
        error = y_hat - y_arr

        grad_w = (X_mat.T @ error) / m
        grad_b = float(np.mean(error))

        w = w - lr * grad_w
        b = b - lr * grad_b

        current_loss = binary_cross_entropy(y_arr, sigmoid(X_mat @ w + b))
        if np.isnan(current_loss) or np.isinf(current_loss) or current_loss > 50:
            diverged = True
            loss_history.append(None)
            epoch_labels.append(epoch)
            break

        if epoch % step_interval == 0 or epoch == epochs:
            loss_history.append(round(current_loss, 5))
            epoch_labels.append(epoch)

    final_loss = loss_history[-1] if (loss_history and loss_history[-1] is not None) else None
    gd_preds = (sigmoid(X_test_scaled @ w + b) >= 0.5).astype(int)
    gd_acc = round(float(accuracy_score(y_test, gd_preds)) * 100, 1) if not diverged else 0.0

    return {
        "epochs": epoch_labels,
        "losses": loss_history,
        "initial_loss": round(initial_loss, 5),
        "final_loss": final_loss,
        "diverged": diverged,
        "gd_test_accuracy": gd_acc,
        "weights": {
            FEATURE_LABELS[feat]: (round(float(val), 3) if not diverged else None)
            for feat, val in zip(FEATURES, w)
        },
        "bias": (round(float(b), 3) if not diverged else None)
    }


def generate_explanations(input_row, scaled_row, prob, threshold):
    """
    Computes exact log-odds feature contributions (w_i * z_i) and policy rules
    to explain WHY the candidate is not applicable or flagged for review.
    """
    weights = model.coef_[0]
    contributions = []
    reasons = []

    for idx, feat in enumerate(FEATURES):
        contrib = float(weights[idx] * scaled_row[idx])
        contributions.append({
            "feature": FEATURE_LABELS[feat],
            "impact": round(contrib, 3)
        })

    if input_row["dti_ratio"] > 45:
        reasons.append(
            f"High Debt-to-Income Ratio ({input_row['dti_ratio']}%): Exceeds the 45% safe lending limit, leaving insufficient disposable income."
        )
    if input_row["missed_payments"] >= 2:
        reasons.append(
            f"Delinquency History ({int(input_row['missed_payments'])} missed payments): Strongest statistical driver of default risk in the trained dataset."
        )
    if input_row["annual_income"] < 32000:
        reasons.append(
            f"Low Annual Income (${input_row['annual_income']:,.0f}): Below dataset borrower median (${df['annual_income'].median():,.0f}), reducing repayment buffer."
        )
    if input_row["credit_history"] < 2.0:
        reasons.append(
            f"Thin Credit File ({input_row['credit_history']} yrs): Less than 2 years of verified credit history increases uncertainty."
        )
    if input_row["loan_amount"] > input_row["annual_income"] * 0.65:
        reasons.append(
            f"Excessive Loan-to-Income Burden: Requested loan (${input_row['loan_amount']:,.0f}) exceeds 65% of annual income."
        )

    top_risk_drivers = sorted(contributions, key=lambda x: x["impact"], reverse=True)

    if not reasons and prob >= threshold:
        top = top_risk_drivers[0]
        reasons.append(
            f"Combined Multi-Factor Risk: Overall default probability ({prob*100:.1f}%) crossed threshold ({threshold*100:.0f}%), led by {top['feature']} (+{top['impact']} log-odds)."
        )

    return contributions, reasons


@app.route("/")
def index():
    sample_rows = df.head(8).to_dict(orient="records")
    return render_template("index.html", metrics=MODEL_METRICS, sample_rows=sample_rows)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    threshold = float(data.get("threshold", 0.50))

    input_row = {
        "annual_income": float(data["annual_income"]),
        "dti_ratio": float(data["dti_ratio"]),
        "credit_history": float(data["credit_history"]),
        "loan_amount": float(data["loan_amount"]),
        "missed_payments": float(data["missed_payments"])
    }

    input_df = pd.DataFrame([input_row])
    scaled = scaler.transform(input_df)[0]

    z_score = float(np.dot(model.coef_[0], scaled) + model.intercept_[0])
    prob = float(model.predict_proba(scaler.transform(input_df))[0][1])

    contributions, reasons = generate_explanations(input_row, scaled, prob, threshold)

    if prob >= threshold:
        status = "NOT APPLICABLE (High Risk)"
        decision_code = "rejected"
    elif prob >= threshold * 0.70:
        status = "MANUAL REVIEW (Borderline)"
        decision_code = "review"
    else:
        status = "APPLICABLE / APPROVED (Low Risk)"
        decision_code = "approved"

    return jsonify({
        "probability": round(prob * 100, 1),
        "z_score": round(z_score, 3),
        "sigmoid": round(prob, 4),
        "status": status,
        "decision_code": decision_code,
        "contributions": contributions,
        "reasons": reasons
    })


@app.route("/train-gd", methods=["POST"])
def train_gd():
    data = request.json or {}
    lr = float(data.get("lr", 0.1))
    epochs = int(data.get("epochs", 200))
    lr = max(0.001, min(lr, 5.0))
    epochs = max(10, min(epochs, 1000))

    result = train_gradient_descent(X_train_scaled, y_train, lr=lr, epochs=epochs)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
