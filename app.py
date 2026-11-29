import streamlit as st

st.set_page_config(
    page_title="Unknown Cleaning Product Screening",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Unknown Cleaning Product Identification System")

st.subheader("Machine Learning-Based Chemical Fingerprinting")

st.write(
    "Enter the physicochemical properties of an unknown "
    "cleaning product sample for preliminary identification "
    "and reference-based screening."
)

st.divider()

st.header("1. Sample Information")

sample_id = st.text_input("Sample ID", "UNKNOWN_001")

st.header("2. Physicochemical Measurements")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0)

with col2:
    ec = st.number_input("Electrical Conductivity (µS/cm)", min_value=0.0, value=1000.0)

with col3:
    density = st.number_input("Density (g/mL)", min_value=0.0, value=1.0)

st.header("3. FTIR Data")

ftir_file = st.file_uploader(
    "Upload FTIR spectrum (CSV)",
    type=["csv"]
)

st.divider()

if st.button("Analyse Unknown Sample", type="primary"):

    st.info("Measurement data received.")

    st.write("Sample ID:", sample_id)
    st.write("pH:", ph)
    st.write("Electrical Conductivity:", ec, "µS/cm")
    st.write("Density:", density, "g/mL")

    if ftir_file is not None:
        st.success("FTIR file uploaded successfully.")
    else:
        st.warning("FTIR data not provided.")

    st.warning(
        "Machine Learning classification and suitability "
        "screening will be enabled after validated reference "
        "data and trained models are added."
    )

    st.info("Final status: Further Testing Required")
