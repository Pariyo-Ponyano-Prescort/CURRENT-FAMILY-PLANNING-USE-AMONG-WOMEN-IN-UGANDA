
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "models" / "B38640_B36093_recommended_model.pkl"
)

FEATURE_NAMES = [
    "age",
    "marital_status",
    "school_cc",
    "wealthtertile",
    "visited_by_health_worker",
    "facility_fp_discussion",
    "partner_supportive_cc"
]

POSITIVE_CLASS = "Currently using family planning"

# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Uganda Family Planning Decision Support",
    page_icon="🏥",
    layout="centered"
)

st.title("Uganda Family Planning Decision-Support System")

st.markdown(
    """
    This application demonstrates how demographic,
    socioeconomic and healthcare-related information
    can be used to estimate current family planning use
    among women in Uganda.
    """
)

st.warning(
    "Research prototype only. Predictions are not "
    "medical advice and must not be used to deny "
    "or restrict access to reproductive health services."
)

# --------------------------------------------------
# 3. PROJECT INFORMATION
# --------------------------------------------------

with st.sidebar:
    st.header("Project Information")
    st.write("**Student:** Pariyo Ponyano Prescort")
    st.write("**Course:** Data Science Life Cycle")
    st.write("**Access Number:** B38640")
    st.write("**Registration Number:** S26M/019")

    st.divider()

    st.write("**Study:** Factors Associated with Current "
             "Family Planning Use Among Women in Uganda")
    st.write("**Data source:** PMA Uganda 2022")

# --------------------------------------------------
# 4. LOAD THE RECOMMENDED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        "The recommended model was not found. "
        "Please save the model from your project notebook "
        "inside the models folder."
    )
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

# Check that the model contains the expected predictors.
model_features = list(
    getattr(model, "feature_names_in_", [])
)

if not model_features:
    st.error(
        "The saved model does not expose its original "
        "feature names. Please save the complete fitted "
        "Scikit-learn pipeline."
    )
    st.stop()

if set(model_features) != set(FEATURE_NAMES):
    st.error(
        "The model predictors do not match the application "
        "inputs. Check the model saved in your notebook."
    )
    st.stop()

# --------------------------------------------------
# 5. DEFINE CATEGORICAL INPUTS
# --------------------------------------------------

category_options = {
    "marital_status": [
        "Currently married",
        "Living with a man (cohabiting)",
        "Divorced or separated",
        "Widowed",
        "Never in a union"
    ],

    "school_cc": [
        "Never attended school / preschool",
        "Primary 1–4",
        "Primary 5–7",
        "Secondary 1–4 (O-level)",
        "Secondary 5–6 (A-level)",
        "Technical / vocational"
    ],

    "wealthtertile": [
        "Poor",
        "Middle",
        "Rich"
    ],

    "visited_by_health_worker": [
        "Not visited by a health worker in the last 12 months",
        "Visited by a health worker in the last 12 months"
    ],

    "facility_fp_discussion": [
        "No discussion of family planning at the health facility",
        "Discussion of family planning at the health facility"
    ],

    "partner_supportive_cc": [
        "Partner not Supportive",
        "Partner Supportive",
        "Special code (-88; meaning unverified)"
    ]
}

# --------------------------------------------------
# 6. COLLECT USER INPUTS
# --------------------------------------------------

st.header("Enter Respondent Information")

st.write(
    "Provide the respondent's information using "
    "the categories below."
)

with st.form("prediction_form"):

    age_input = st.text_input(
        "Age (years)",
        placeholder="Enter age"
    )

    selected_values = {}

    for feature, options in category_options.items():

        selected_values[feature] = st.selectbox(
            feature.replace("_", " ").title(),
            ["Not recorded / unknown"] + options
        )

    submitted = st.form_submit_button(
        "Generate Estimate",
        use_container_width=True
    )

# --------------------------------------------------
# 7. GENERATE PREDICTION
# --------------------------------------------------

if submitted:

    # Validate age.
    try:
        age = float(age_input)

        if not 0 <= age <= 100:
            raise ValueError

    except (ValueError, TypeError):
        st.error("Please enter a valid age between 0 and 100.")
        st.stop()

    # Convert missing selections to None.
    row = {"age": age}

    for feature, value in selected_values.items():

        if value == "Not recorded / unknown":
            row[feature] = None
        else:
            row[feature] = value

    # Arrange inputs in the exact order expected by the model.
    X_new = pd.DataFrame(
        [row],
        columns=model_features
    )

    try:

        # Generate predicted class.
        prediction = model.predict(X_new)[0]

        # Identify the correct positive class.
        classes = list(model.classes_)

        positive_index = next(
            (
                i for i, label in enumerate(classes)
                if str(label) == POSITIVE_CLASS
            ),
            None
        )

        if positive_index is None:
            st.error(
                "The model's positive outcome class could "
                "not be identified. Check the outcome labels "
                "in the saved notebook model."
            )
            st.stop()

        # Calculate probability of current family planning use.
        probabilities = model.predict_proba(X_new)[0]

        probability = float(
            probabilities[positive_index]
        )

        # --------------------------------------------------
        # 8. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()

        st.header("Prediction Results")

        st.metric(
            "Estimated probability of current family planning use",
            f"{probability:.1%}"
        )

        if str(prediction) == POSITIVE_CLASS:

            st.success(
                "The model predicts: Currently using family planning."
            )

        else:

            st.info(
                "The model predicts: Not currently using family planning."
            )

        st.caption(
            "This is a model-based classification, not a "
            "confirmation of the respondent's actual status."
        )

        # --------------------------------------------------
        # 9. DECISION-SUPPORT RECOMMENDATIONS
        # --------------------------------------------------

        st.subheader("Decision-Support Considerations")

        st.write(
            """
            - Strengthen access to family planning information
              and reproductive health education.
            - Encourage supportive and voluntary partner
              involvement in family planning decisions.
            - Improve access to affordable contraceptive
              services through healthcare facilities.
            - Identify service-access barriers and strengthen
              community health worker engagement.
            - Ensure that every woman can access family
              planning information and services regardless
              of the model prediction.
            """
        )

        # Display the input information.
        with st.expander("Review submitted information"):
            st.dataframe(
                X_new,
                use_container_width=True
            )

    except Exception as exc:

        st.error(
            f"Unable to generate prediction: {exc}"
        )

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed by Pariyo Ponyano Prescort | "
    "Data Science Life Cycle | B38640"
)

st.caption(
    "Uganda PMA 2022 Research Project"
)
