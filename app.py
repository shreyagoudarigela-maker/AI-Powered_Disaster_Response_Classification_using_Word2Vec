
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from prediction import predict_disaster_category, predict_bulk

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Word2Vec Disaster Response Classification",
    page_icon="🌍",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.block-container {
    padding-top: 2rem;
}
.metric-card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
.hero {
    padding: 30px;
    border-radius: 15px;
    background: linear-gradient(120deg, #172554, #2563eb);
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
}
.hero p {
    color: #e0e7ff;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "word2vec_ann_artifacts")

CLASSES = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support"
]

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🌍 Disaster Response AI")

st.sidebar.markdown(
    "### Word2Vec + Optimized ANN"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Single Prediction",
        "Bulk Prediction",
        "Model Analytics",
        "About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("NLP | Word2Vec | Deep Learning")

model_type = st.sidebar.selectbox(
    "Select Word2Vec Model",
    ["CBOW", "Skip-gram"],
    help="Choose the embedding model used for classification."
)

# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>AI-Powered Disaster Response Classification</h1>
        <p>
        Word2Vec CBOW & Skip-gram Embeddings +
        Optimized Artificial Neural Network
        </p>
        <p>
        Classifying disaster-related social media messages
        into humanitarian response categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Best Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Test Accuracy", "73.23%")

    with col2:
        st.metric("Macro F1 Score", "69.55%")

    with col3:
        st.metric("Weighted F1", "72.70%")

    with col4:
        st.metric("Number of Classes", "10")

    st.markdown("---")

    st.subheader("🚀 Project Highlights")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        **Word2Vec Embeddings**
        - CBOW word embeddings
        - Skip-gram word embeddings
        - 100-dimensional sentence vectors
        - Mean pooling strategy
        """)

        st.markdown("""
        **Deep Learning**
        - Artificial Neural Networks
        - Optuna hyperparameter optimization
        - Dropout regularization
        - Multi-class classification
        """)

    with c2:
        st.markdown("""
        **Prediction Features**
        - Single message prediction
        - Bulk CSV prediction
        - Confidence scores
        - Class probability distribution
        """)

        st.markdown("""
        **Model Evaluation**
        - Accuracy
        - Macro Precision
        - Macro Recall
        - Macro F1 and Weighted F1
        - Confusion matrices
        """)

    st.markdown("---")

    st.subheader("🧠 How the System Works")

    st.markdown("""
    1. Enter a disaster-related social media message.
    2. Clean and preprocess the text.
    3. Convert words into Word2Vec embeddings.
    4. Generate a sentence vector using mean pooling.
    5. Standardize the vector.
    6. Predict the humanitarian response category using ANN.
    """)

    st.info(
        "The CBOW optimized ANN achieved 73.23% test accuracy "
        "and 69.55% test Macro F1."
    )


# --------------------------------------------------
# SINGLE PREDICTION
# --------------------------------------------------

elif page == "Single Prediction":

    st.title("🔍 Single Message Prediction")

    st.write(
        "Enter a disaster-related message to identify its "
        "humanitarian response category."
    )

    user_text = st.text_area(
    "Enter your disaster-related message",
    value="",
    height=150,
    placeholder="Example: Heavy rainfall has caused severe flooding. Several families need urgent food and shelter."
)

    if st.button("Predict Category", type="primary"):

        if not user_text.strip():
            st.warning("Please enter a message.")

        else:
            try:
                with st.spinner("Analyzing message..."):

                    result = predict_disaster_category(
                        user_text,
                        embedding_type=model_type
                    )

                st.success("Prediction completed!")

                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Category",
                        result["predicted_category"]
                    )

                with col2:
                    st.metric(
                        "Confidence Score",
                        f'{result["confidence"]:.2f}%'
                    )

                st.markdown("---")

                st.subheader("Class Probability Distribution")

                probability_df = pd.DataFrame(
                    list(result["probabilities"].items()),
                    columns=["Category", "Probability (%)"]
                ).sort_values(
                    "Probability (%)",
                    ascending=False
                )

                st.bar_chart(
                    probability_df.set_index("Category")
                )

                st.subheader("Preprocessed Message")
                st.write(result["cleaned_text"])

                st.caption(
                    f"Embedding Model: {result['embedding_type']}"
                )

                st.caption(
                    "Confidence is the model's predicted probability, "
                    "not a guarantee of correctness."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# BULK PREDICTION
# --------------------------------------------------

elif page == "Bulk Prediction":

    st.title("📂 Bulk Message Prediction")

    st.write(
        "Upload a CSV file containing disaster-related messages "
        "to classify multiple records."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.subheader("Dataset Preview")
            st.dataframe(df.head(), use_container_width=True)

            if len(df.columns) == 0:
                st.error("The uploaded CSV has no columns.")

            else:
                text_column = st.selectbox(
                    "Select the message column",
                    df.columns.tolist()
                )

                st.write(f"Total records: **{len(df)}**")

                if st.button("Run Bulk Prediction", type="primary"):

                    with st.spinner("Classifying messages..."):

                        results = predict_bulk(
                            df[text_column].fillna("").astype(str).tolist(),
                            embedding_type=model_type
                        )

                    results_df = pd.DataFrame(results)

                    st.success("Bulk prediction completed!")

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    success_count = (
                        results_df["Status"] == "Success"
                    ).sum()

                    error_count = len(results_df) - success_count

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Records", len(results_df))
                    c2.metric("Successful", int(success_count))
                    c3.metric("Errors", int(error_count))

                    st.subheader("Predicted Category Distribution")

                    successful_results = results_df[
                        results_df["Status"] == "Success"
                    ]

                    if not successful_results.empty:

                        distribution = (
                            successful_results[
                                "Predicted Category"
                            ].value_counts()
                        )

                        st.bar_chart(distribution)

                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="word2vec_bulk_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")



# --------------------------------------------------
# MODEL ANALYTICS
# --------------------------------------------------

elif page == "Model Analytics":

    st.title("📈 Model Analytics")

    st.write(
        "Compare CBOW and Skip-gram optimized ANN performance "
        "on the validation and test datasets."
    )

    st.subheader("Test Performance Comparison")

    comparison_df = pd.DataFrame({
        "Model": [
            "CBOW Optimized ANN",
            "Skip-gram Optimized ANN"
        ],
        "Test Accuracy": [73.2256, 72.4934],
        "Macro Precision": [70.7863, 71.0445],
        "Macro Recall": [68.7353, 66.9769],
        "Macro F1": [69.5515, 68.4780],
        "Weighted F1": [72.7024, 71.6045]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Performance Metrics Comparison")

    chart_df = comparison_df.set_index("Model")

    st.bar_chart(chart_df)

    st.markdown("---")

    st.subheader("Training and Evaluation Visualizations")

    chart_files = [
        ("word2vec_model_comparison.png", "Model Comparison"),
        ("word2vec_accuracy_curves.png", "Accuracy Curves"),
        ("word2vec_loss_curves.png", "Loss Curves"),
        ("cbow_confusion_matrix.png", "CBOW Confusion Matrix"),
        ("skipgram_confusion_matrix.png", "Skip-gram Confusion Matrix")
    ]

    for filename, title in chart_files:

        image_path = os.path.join(ARTIFACT_DIR, filename)

        if os.path.exists(image_path):
            st.subheader(title)
            st.image(image_path, use_container_width=True)
        else:
            st.warning(f"Visualization not found: {filename}")

    st.markdown("---")

    if model_type == "CBOW":

        st.subheader("CBOW Classification Report")

        report_df = pd.DataFrame({
            "Category": CLASSES,
            "Precision": [
                0.66, 0.80, 0.76, 0.85, 0.72,
                0.59, 0.54, 0.54, 0.80, 0.83
            ],
            "Recall": [
                0.61, 0.83, 0.83, 0.92, 0.57,
                0.52, 0.48, 0.49, 0.87, 0.75
            ],
            "F1 Score": [
                0.63, 0.81, 0.79, 0.88, 0.64,
                0.55, 0.51, 0.51, 0.83, 0.79
            ]
        })

    else:

        st.subheader("Skip-gram Classification Report")

        report_df = pd.DataFrame({
            "Category": CLASSES,
            "Precision": [
                0.66, 0.78, 0.72, 0.85, 0.78,
                0.60, 0.54, 0.58, 0.77, 0.83
            ],
            "Recall": [
                0.61, 0.81, 0.81, 0.91, 0.56,
                0.50, 0.45, 0.42, 0.90, 0.75
            ],
            "F1 Score": [
                0.63, 0.79, 0.76, 0.88, 0.65,
                0.55, 0.49, 0.48, 0.83, 0.79
            ]
        })

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Test classification report for the {model_type} optimized ANN."
    )

    st.info(
        "CBOW performs better in Macro F1 and overall accuracy, "
        "while Skip-gram has slightly higher Macro Precision."
    )


# --------------------------------------------------
# ABOUT
# --------------------------------------------------


elif page == "About":

    st.title("ℹ️ About the Project")

    st.markdown("""
    ## AI-Powered Disaster Response Classification

    This project applies Natural Language Processing and Deep Learning
    to classify disaster-related social media messages into humanitarian
    response categories.

    ### Dataset

    - Dataset: QCRI HumAID-all
    - Training samples: 53,531
    - Validation samples: 7,793
    - Testing samples: 15,160
    - Number of categories: 10

    ### Word2Vec Methodology

    Two Word2Vec architectures were developed:

    **CBOW (Continuous Bag of Words)**
    - Predicts a target word using surrounding context words.

    **Skip-gram**
    - Predicts surrounding context words using a target word.

    Both models generate 100-dimensional word embeddings.
    Mean pooling converts word embeddings into sentence vectors.

    ### Deep Learning Methodology

    - Artificial Neural Network
    - Multiple hidden layers
    - Dropout regularization
    - Adam optimizer
    - Optuna hyperparameter optimization
    - Multi-class classification

    ### Technologies Used

    - Python
    - NLP
    - Gensim
    - Word2Vec
    - TensorFlow / Keras
    - Scikit-learn
    - Optuna
    - Pandas and NumPy
    - Streamlit
    - Matplotlib and Seaborn

    ### Limitations

    - Word2Vec uses a fixed vocabulary.
    - Out-of-vocabulary words are ignored during sentence embedding.
    - Predictions depend on the quality and distribution of training data.
    - Confidence scores should not be treated as guaranteed correctness.

    ### Project Objective

    To explore how Word2Vec embeddings and optimized neural networks
    can support automated classification of disaster-related messages.
    """)

    st.markdown("---")

    st.caption(
        "AI-Powered Disaster Response Classification | "
        "Word2Vec CBOW & Skip-gram + Optimized ANN"
    )
