
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from io import BytesIO
from datetime import datetime

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Unknown Cleaning Product Screening",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 UNKNOWN CLEANING PRODUCT SCREENING")
st.caption(
    "Chemical Fingerprinting | Machine Learning | "
    "Physicochemical Screening"
)

DATA_PATH = Path(__file__).parent / "cleaning_products_training_demo.csv"

FEATURES = ["Mean_pH", "Mean_EC", "Mean_Density"]
TARGET = "Category"

CATEGORY_NAMES = {
    "DW": "Dishwashing Liquid",
    "LD": "Laundry Detergent",
    "FC": "Floor Cleaner",
    "GC": "Glass Cleaner"
}

# --------------------------------------------------
# LOAD DEMO DATASET AND TRAIN MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]

    if not all(col in data.columns for col in required):
        raise ValueError("Dataset columns do not match the required format.")

    data = data[required].copy()

    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()

    if data[TARGET].nunique() < 2:
        raise ValueError("Not enough categories in the dataset.")

    return data


@st.cache_resource
def train_model():
    data = load_data()

    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
    )

    model.fit(data[FEATURES], data[TARGET])

    return model


try:
    dataset = load_data()
    model = train_model()
    model_ready = True
    model_error = None

except Exception as e:
    model_ready = False
    model_error = str(e)
    dataset = None
    model = None


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Sample Analysis",
        "FTIR Analysis",
        "ML Model Evaluation",
        "Reference Screening",
        "Reports"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Dataset: Demo only")
st.sidebar.caption("Samples: 32 (expected)")
st.sidebar.caption("Categories: 4")

if not model_ready:
    st.error(
        "ML model is not available. Check the dataset file "
        "and its column names."
    )
    st.code(model_error)


# --------------------------------------------------
# SAMPLE ANALYSIS
# --------------------------------------------------

if page == "Sample Analysis":

    st.header("1. Unknown Sample Analysis")

    with st.form("sample_form"):

        sample_id = st.text_input("Sample ID", "UNKNOWN_01")

        col1, col2, col3 = st.columns(3)

        with col1:
            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0
            )

        with col2:
            ec = st.number_input(
                "Electrical Conductivity (µS/cm)",
                min_value=0.0,
                value=1000.0
            )

        with col3:
            density = st.number_input(
                "Density (g/mL)",
                min_value=0.0,
                value=1.0
            )

        submitted = st.form_submit_button("Analyse Unknown Sample")

    if submitted:

        if not model_ready:
            st.error("Model is unavailable.")

        else:

            unknown = pd.DataFrame(
                [[ph, ec, density]],
                columns=FEATURES
            )

            prediction = model.predict(unknown)[0]

            probabilities = model.predict_proba(unknown)[0]

            classes = model.classes_

            confidence = float(max(probabilities)) * 100

            result = {
                "Sample_ID": sample_id,
                "pH": ph,
                "EC": ec,
                "Density": density,
                "Predicted_Category": prediction,
                "Confidence": confidence,
                "Prediction_Type": "DEMO ONLY"
            }

            st.session_state["sample_result"] = result

            st.subheader("Prediction Result")

            st.metric(
                "Predicted Product Category",
                CATEGORY_NAMES.get(
                    prediction,
                    str(prediction)
                )
            )

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.warning(
                "DEMO ONLY: This prediction is generated using "
                "a simulated training dataset. It is not a "
                "validated identification of a real product."
            )

            probability_table = pd.DataFrame({
                "Category": [
                    CATEGORY_NAMES.get(c, str(c))
                    for c in classes
                ],
                "Probability (%)": probabilities * 100
            })

            st.subheader("Category Probability")
            st.dataframe(
                probability_table,
                use_container_width=True
            )


# --------------------------------------------------
# FTIR ANALYSIS
# --------------------------------------------------

elif page == "FTIR Analysis":

    st.header("2. FTIR Spectral Data Analysis")

    st.write(
        "Upload an FTIR CSV file containing wavenumber "
        "and intensity/absorbance values."
    )

    uploaded_ftir = st.file_uploader(
        "Upload FTIR CSV",
        type=["csv"]
    )

    if uploaded_ftir:

        try:
            ftir_data = pd.read_csv(uploaded_ftir)

            st.subheader("Uploaded Spectral Data")

            st.dataframe(
                ftir_data.head(30),
                use_container_width=True
            )

            st.write("Dataset shape:", ftir_data.shape)

            st.subheader("Numerical Summary")

            st.dataframe(
                ftir_data.describe(),
                use_container_width=True
            )

            numeric_data = ftir_data.select_dtypes(
                include=np.number
            )

            if numeric_data.shape[1] >= 2:

                st.subheader("FTIR Spectrum")

                st.line_chart(
                    numeric_data.set_index(
                        numeric_data.columns[0]
                    ).iloc[:, 0]
                )

            st.info(
                "This section displays uploaded spectral data. "
                "It does not yet perform validated FTIR library "
                "matching or chemical ingredient identification."
            )

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")


# --------------------------------------------------
# ML MODEL EVALUATION
# --------------------------------------------------

elif page == "ML Model Evaluation":

    st.header("3. Machine Learning Model Information")

    if model_ready:

        st.write("Training dataset shape:", dataset.shape)

        st.write("Input features:", FEATURES)

        st.write(
            "Categories:",
            dataset[TARGET].unique().tolist()
        )

        st.subheader("Category Distribution")

        st.bar_chart(
            dataset[TARGET].value_counts()
        )

        st.subheader("Model Information")

        st.write("Algorithm: Random Forest Classifier")
        st.write("Number of trees: 200")
        st.write("Feature scaling: StandardScaler")
        st.write("Training data: Simulated demonstration data")

        minimum_class_count = dataset[TARGET].value_counts().min()

        if minimum_class_count >= 2:

            folds = min(4, int(minimum_class_count))

            cv = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=42
            )

            evaluation_model = make_pipeline(
                StandardScaler(),
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced"
                )
            )

            scores = cross_val_score(
                evaluation_model,
                dataset[FEATURES],
                dataset[TARGET],
                cv=cv,
                scoring="accuracy"
            )

            st.subheader("Demo Cross-Validation")

            st.metric(
                "Mean CV Accuracy",
                f"{scores.mean() * 100:.2f}%"
            )

            st.write(
                "Fold scores:",
                np.round(scores * 100, 2).tolist()
            )

            st.warning(
                "These evaluation results describe only the "
                "simulated dataset. They are not evidence of "
                "real-world classification performance."
            )


# --------------------------------------------------
# REFERENCE SCREENING
# --------------------------------------------------

elif page == "Reference Screening":

    st.header("4. Reference Profile Screening")

    if model_ready:

        st.write(
            "Category-specific profiles calculated from "
            "the demonstration dataset."
        )

        reference = dataset.groupby(TARGET)[FEATURES].agg(
            ["mean", "std", "min", "max"]
        )

        st.dataframe(
            reference,
            use_container_width=True
        )

        st.warning(
            "These are demo reference profiles, not validated "
            "manufacturer specifications or regulatory limits."
        )

    result = st.session_state.get("sample_result")

    if result:

        st.subheader("Unknown Sample Screening")

        st.write(
            "Last predicted category:",
            CATEGORY_NAMES.get(
                result["Predicted_Category"],
                result["Predicted_Category"]
            )
        )

        st.info(
            "Screening status: FURTHER TESTING REQUIRED"
        )

        st.write(
            "No final Suitable / Not Suitable decision is "
            "issued because validated reference limits are "
            "not currently available."
        )

    else:

        st.info(
            "Analyse an unknown sample first to view its "
            "screening information."
        )


# --------------------------------------------------
# PDF REPORTS
# --------------------------------------------------

elif page == "Reports":

    st.header("5. Generate Screening Report")

    result = st.session_state.get("sample_result")

    if result:

        st.subheader("Sample Information")

        st.write(result)

        if st.button("Generate PDF Report"):

            buffer = BytesIO()

            pdf = canvas.Canvas(
                buffer,
                pagesize=A4
            )

            width, height = A4

            y = height - 60

            pdf.setFont("Helvetica-Bold", 16)

            pdf.drawString(
                50,
                y,
                "UNKNOWN CLEANING PRODUCT SCREENING"
            )

            y -= 45

            pdf.setFont("Helvetica", 11)

            report_lines = [
                f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Sample ID: {result['Sample_ID']}",
                f"pH: {result['pH']}",
                f"EC: {result['EC']} uS/cm",
                f"Density: {result['Density']} g/mL",
                " ",
                "DEMO ML PREDICTION",
                " ",
                "Predicted Category: " + CATEGORY_NAMES.get(
                    result["Predicted_Category"],
                    str(result["Predicted_Category"])
                ),
                f"Model Confidence: {result['Confidence']:.2f}%",
                " ",
                "SCREENING STATUS",
                "FURTHER TESTING REQUIRED",
                " ",
                "IMPORTANT LIMITATION",
                "The training dataset is simulated demonstration data.",
                "This result is not a validated product identification.",
                "No safety, quality, adulteration or regulatory conclusion",
                "can be made from this demonstration prediction.",
                " ",
                "FTIR ingredient identification is not performed."
            ]

            for line in report_lines:

                pdf.drawString(50, y, line)

                y -= 22

                if y < 60:
                    pdf.showPage()
                    y = height - 60
                    pdf.setFont("Helvetica", 11)

            pdf.save()

            buffer.seek(0)

            st.download_button(
                "Download PDF Report",
                data=buffer,
                file_name="Cleaning_Product_Screening_Report.pdf",
                mime="application/pdf"
            )

    else:

        st.info(
            "Please analyse an unknown sample before "
            "generating a report."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Research Demonstration Application | "
    "Not a certified product testing system"
)
