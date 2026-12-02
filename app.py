import gradio as gr
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/diabetes.csv")

cols_with_zero = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]
for col in cols_with_zero:
    if col in df.columns:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

best_k = 11
knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)


def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    dpf,
    age,
):
    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age,
        ]],
        columns=X.columns,
    )

    input_scaled = scaler.transform(input_data)
    prediction = knn_model.predict(input_scaled)[0]
    proba = knn_model.predict_proba(input_scaled)[0]

    prob_non_diabetic = proba[0] * 100
    prob_diabetic = proba[1] * 100

    risk_level = (
        "High Risk"
        if prob_diabetic >= 70
        else ("Moderate Risk" if prob_diabetic >= 45 else "Low Risk")
    )

    status = "Prediction: Diabetic" if prediction == 1 else "Prediction: Non-Diabetic"

    return (
        f"{status}\n"
        f"Risk Level: {risk_level}\n"
        f"Diabetic Probability: {prob_diabetic:.1f}% | Non-Diabetic Probability: "
        f"{prob_non_diabetic:.1f}%\n"
        f"Model Used: KNN (K={best_k})"
    )


custom_css = """
.gradio-container {
    background: linear-gradient(135deg, #f8f5ff 0%, #efe7ff 100%);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
#header-box {
    background: linear-gradient(90deg, #5b21b6 0%, #7e22ce 100%);
    color: white !important;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 14px;
    box-shadow: 0 6px 18px rgba(107, 33, 168, 0.18);
}
#header-box h1, #header-box p {
    color: white !important;
    margin: 0;
}
#header-box p {
    margin-top: 6px;
    opacity: 0.92;
}
.panel-card {
    background: #ffffff;
    border: 1.5px solid #ddd6fe;
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 4px 12px rgba(126, 34, 206, 0.06);
}
#predict-btn {
    background: linear-gradient(90deg, #6d28d9 0%, #9333ea 100%) !important;
    color: white !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}
#predict-btn:hover {
    filter: brightness(1.06);
}
"""

theme = gr.themes.Soft(primary_hue="purple", secondary_hue="violet")

with gr.Blocks() as demo:
    with gr.Column(elem_id="header-box"):
        gr.Markdown("# Diabetes Prediction System (KNN Model)")
        gr.Markdown(
            "Enter patient clinical measurements and click **Predict** to get an"
            " instant prediction using K-Nearest Neighbors."
        )

    with gr.Row():
        with gr.Column(scale=1, elem_classes="panel-card"):
            gr.Markdown("### Patient Clinical Inputs")
            with gr.Row():
                pregnancies = gr.Number(label="Pregnancies", value=1)
                glucose = gr.Number(label="Glucose", value=150)
            with gr.Row():
                blood_pressure = gr.Number(label="Blood Pressure", value=72)
                skin_thickness = gr.Number(label="Skin Thickness", value=25)
            with gr.Row():
                insulin = gr.Number(label="Insulin", value=120)
                bmi = gr.Number(label="BMI", value=34.0)
            with gr.Row():
                dpf = gr.Number(label="Diabetes Pedigree Function", value=0.45)
                age = gr.Number(label="Age", value=45)

            submit_btn = gr.Button(
                "Predict Diabetes", elem_id="predict-btn", size="lg"
            )

        with gr.Column(scale=1, elem_classes="panel-card"):
            gr.Markdown("### Prediction Result")
            output_box = gr.Textbox(
                label="Diagnosis & Probability Breakdown", lines=6, interactive=False
            )
            gr.Examples(
                examples=[
                    [1, 150, 72, 25, 120, 34.0, 0.45, 45],
                    [0, 95, 70, 20, 85, 22.5, 0.25, 26],
                    [4, 175, 80, 32, 160, 36.8, 0.75, 52],
                ],
                inputs=[
                    pregnancies,
                    glucose,
                    blood_pressure,
                    skin_thickness,
                    insulin,
                    bmi,
                    dpf,
                    age,
                ],
                label="Try Sample Cases (Click to Fill)",
            )

    submit_btn.click(
        fn=predict_diabetes,
        inputs=[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age,
        ],
        outputs=output_box,
    )

demo.launch(theme=theme, css=custom_css)