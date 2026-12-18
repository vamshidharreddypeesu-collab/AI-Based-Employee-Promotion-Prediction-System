import streamlit as st
import pandas as pd
import joblib
import json
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Employee Promotion Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# LOAD TRAINED MODEL AND CATEGORY MAPPINGS
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("employee_promotion_model.pkl")


@st.cache_data
@st.cache_data
def load_categories():
    with open(
        r"C:\Users\vpees\Documents\bigdata assignment\category_mapping.json",
        "r"
    ) as file:
        return json.load(file)


if not os.path.exists("employee_promotion_model.pkl"):
    st.error("Model file not found.")
    st.stop()

if not os.path.exists(
    r"C:\Users\vpees\Documents\bigdata assignment\category_mapping.json"
):
    st.error("Category mapping file not found.")
    st.stop()
    
model = load_model()
categories = load_categories()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Employee Promotion AI")

st.sidebar.markdown("""
### Navigation

Employee Promotion Prediction System

This application uses a trained
Gradient Boosting machine learning model
to estimate employee promotion outcomes.
""")

st.sidebar.divider()

st.sidebar.info(
    "Developed as part of the "
    "Business Project in Big Data & AI."
)


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("Employee Promotion Prediction System")

st.markdown(
    """
    ### AI-Powered Employee Promotion Analysis

    Enter employee details below to estimate
    the likelihood of promotion using a
    Gradient Boosting machine learning model.
    """
)

st.divider()


# --------------------------------------------------
# EMPLOYEE INFORMATION FORM
# --------------------------------------------------

st.subheader("👤 Employee Information")

with st.form("employee_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        department = st.selectbox(
            "Department",
            categories["department"]
        )

        education = st.selectbox(
            "Education",
            categories["education"]
        )

        gender = st.selectbox(
            "Gender",
            categories["gender"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=65,
            value=30
        )

    with col2:

        region = st.selectbox(
            "Region",
            categories["region"]
        )

        recruitment_channel = st.selectbox(
            "Recruitment Channel",
            categories["recruitment_channel"]
        )

        length_of_service = st.number_input(
            "Length of Service (Years)",
            min_value=0,
            max_value=50,
            value=5
        )

        no_of_trainings = st.number_input(
            "Number of Trainings",
            min_value=0,
            max_value=20,
            value=1
        )

    with col3:

        previous_year_rating = st.selectbox(
            "Previous Year Rating",
            [1, 2, 3, 4, 5]
        )

        awards_won = st.selectbox(
            "Awards Won",
            ["No", "Yes"]
        )

        avg_training_score = st.slider(
            "Average Training Score",
            min_value=0,
            max_value=100,
            value=60
        )

    st.markdown("---")

    predict_button = st.form_submit_button(
        "🔍 Predict Promotion",
        use_container_width=True
    )


# --------------------------------------------------
# ENCODE CATEGORICAL INPUTS
# --------------------------------------------------

def encode_category(column, value):

    return categories[column].index(value)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    input_data = pd.DataFrame({

        "department": [
            encode_category("department", department)
        ],

        "region": [
            encode_category("region", region)
        ],

        "education": [
            encode_category("education", education)
        ],

        "gender": [
            encode_category("gender", gender)
        ],

        "recruitment_channel": [
            encode_category(
                "recruitment_channel",
                recruitment_channel
            )
        ],

        "no_of_trainings": [
            no_of_trainings
        ],

        "age": [
            age
        ],

        "previous_year_rating": [
            previous_year_rating
        ],

        "length_of_service": [
            length_of_service
        ],

        "awards_won?": [
            1 if awards_won == "Yes" else 0
        ],

        "avg_training_score": [
            avg_training_score
        ]

    })

    # Match the original training feature order
    feature_columns = [
        "department",
        "region",
        "education",
        "gender",
        "recruitment_channel",
        "no_of_trainings",
        "age",
        "previous_year_rating",
        "length_of_service",
        "awards_won?",
        "avg_training_score"
    ]

    input_data = input_data[feature_columns]

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Generate predicted probability
    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    st.subheader("📊 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == 1:

            st.success(
                "✅ Prediction: Likely to Be Promoted"
            )

        else:

            st.warning(
                "⚠️ Prediction: Unlikely to Be Promoted"
            )

    with result_col2:

        st.metric(
            label="Estimated Promotion Probability",
            value=f"{probability * 100:.2f}%"
        )

    # --------------------------------------------------
    # PROBABILITY VISUALIZATION
    # --------------------------------------------------

    st.subheader("Promotion Probability Analysis")

    probability_data = pd.DataFrame({

        "Outcome": [
            "Promotion",
            "No Promotion"
        ],

        "Probability": [
            probability,
            1 - probability
        ]

    })

    st.bar_chart(
        probability_data.set_index("Outcome")
    )

    # --------------------------------------------------
    # EMPLOYEE DETAILS
    # --------------------------------------------------

    st.subheader("Employee Details Summary")

    employee_details = pd.DataFrame({

        "Feature": [
            "Department",
            "Region",
            "Education",
            "Gender",
            "Recruitment Channel",
            "Age",
            "Number of Trainings",
            "Previous Year Rating",
            "Length of Service",
            "Awards Won",
            "Average Training Score"
        ],

        "Value": [
            department,
            region,
            education,
            gender,
            recruitment_channel,
            age,
            no_of_trainings,
            previous_year_rating,
            length_of_service,
            awards_won,
            avg_training_score
        ]

    })

    st.dataframe(
        employee_details,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "This prediction is generated by a machine learning "
        "model and should not be used as the sole basis "
        "for real employee promotion decisions."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Employee Promotion Prediction System | "
    "Business Project in Big Data & AI"
)