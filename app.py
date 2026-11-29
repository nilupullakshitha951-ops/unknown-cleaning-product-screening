
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

st.set_page_config(
    page_title="Unknown Cleaning Product Screening",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Unknown Cleaning Product Identification System")
st.subheader("Machine Learning-Based Chemical Fingerprinting")

st.info(
    "This system is designed for preliminary identification "
    "and reference-based screening of unknown cleaning products."
)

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

if "sample" not in st.session_state:
    st.session_state.sample = None

if page == "Sample Analysis":

    st.header("1. Sample Information")

    sample_id = st.text_input("Sample ID", "UNKNOWN_001")
    batch = st.text_input("Batch Number (Optional)")
    date = st.date_input("Analysis Date")

    st.header("2. Physicochemical Measurements")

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

    if st.button("Save Sample Measurements", type="primary"):

        st.session_state.sample = {
            "Sample ID": sample_id,
            "Batch": batch,
            "Date": str(date),
            "pH": ph,
            "EC (µS/cm)": ec,
            "Density (g/mL)": density
        }

        st.success("Sample measurements saved successfully.")

    if st.session_state.sample:
        st.subheader("Saved Sample")
        st.dataframe(
            pd.DataFrame([st.session_state.sample]),
            use_container_width=True
        )

elif page == "FTIR Analysis":

    st.header("3. FTIR Spectral Analysis")

    st.write(
        "Upload a CSV file containing FTIR wavenumber "
        "and intensity measurements."
    )

    ftir_file = st.file_uploader(
        "Upload FTIR CSV",
        type=["csv"]
    )

    if ftir_file is not None:
        try:
            ftir_data = pd.read_csv(ftir_file)

            st.write("Uploaded FTIR Data")
            st.dataframe(ftir_data.head(20))

            st.success(
                "FTIR file uploaded. Spectral validation "
                "and reference matching are not yet enabled."
            )

        except Exception as error:
            st.error(f"Unable to read file: {error}")

elif page == "ML Model Evaluation":

    st.header("4. Machine Learning Model Evaluation")

    st.write("Planned classification models:")

    models = [
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Support Vector Machine",
        "Random Forest"
    ]

    for model in models:
        st.write("•", model)

    st.warning(
        "Model training is not available yet. "
        "A verified, labelled training dataset is required."
    )

    st.write("Planned evaluation metrics:")
    st.write(
        "Accuracy, Precision, Recall, F1-score, "
        "Balanced Accuracy and Confusion Matrix."
    )

elif page == "Reference Screening":

    st.header("5. Reference-Based Suitability Screening")

    st.write(
        "Reference profiles for DW, LD, GC and FC "
        "must be validated before suitability decisions."
    )

    st.warning(
        "No validated reference database is currently connected."
    )

    st.info(
        "Current screening status: Further Testing Required"
    )

elif page == "Reports":

    st.header("6. Sample Analysis Report")

    if st.session_state.sample:

        st.write("Sample Information")
        st.dataframe(
            pd.DataFrame([st.session_state.sample]),
            use_container_width=True
        )

        buffer = BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)

        pdf.setTitle("Unknown Cleaning Product Report")

        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(50, 800, "Unknown Cleaning Product Report")

        pdf.setFont("Helvetica", 11)

        y = 760

        for key, value in st.session_state.sample.items():
            pdf.drawString(50, y, f"{key}: {value}")
            y -= 25

        pdf.drawString(
            50, y - 10,
            "Final Status: Further Testing Required"
        )

        pdf.drawString(
            50, y - 35,
            "No validated reference comparison or ML prediction."
        )

        pdf.save()
        buffer.seek(0)

        st.download_button(
            "Download PDF Report",
            data=buffer,
            file_name="Unknown_Product_Report.pdf",
            mime="application/pdf"
        )

    else:
        st.warning(
            "Please save sample measurements before generating a report."
        )

st.divider()

st.caption(
    "Research prototype | Unknown Cleaning Product Screening System"
)
