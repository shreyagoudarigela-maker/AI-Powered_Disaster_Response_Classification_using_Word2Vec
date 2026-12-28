# AI-Powered Disaster Response Classification using Word2Vec

## 📌 Project Description

The **AI-Powered Disaster Response Classification System** is a Natural Language Processing (NLP) and Deep Learning project that classifies disaster-related social media messages into different humanitarian response categories using **Word2Vec word embeddings and Artificial Neural Networks (ANN)**.

The project implements two Word2Vec architectures:

- **CBOW (Continuous Bag of Words)**
- **Skip-gram**

The generated word embeddings are converted into sentence-level representations and used to train optimized Artificial Neural Network models.

### Why is it useful?

During natural disasters, social media platforms contain valuable information about emergencies, affected people, rescue operations, and humanitarian needs.

This project helps categorize disaster-related messages into meaningful response categories, which can support the understanding and organization of information during emergency situations.

---

# 🚀 Live Demo

The trained Word2Vec and ANN models are integrated into an interactive Streamlit application.

**Live Application:**  
https://ai-powereddisasterresponseclassificationusingword2vec-ann.streamlit.app/

---

## 🎯 Project Objective

The main objective of this project is to develop an NLP-based classification system that categorizes disaster-related tweets into ten humanitarian response categories.

The project also aims to:

- Analyze disaster-related text data
- Perform text preprocessing and tokenization
- Generate word embeddings using Word2Vec
- Implement CBOW and Skip-gram architectures
- Generate sentence embeddings
- Standardize sentence-level representations
- Build Artificial Neural Network models
- Optimize ANN hyperparameters
- Evaluate model performance
- Compare CBOW and Skip-gram approaches
- Integrate the trained models into a Streamlit application

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **NLTK**
- **Gensim**
- **TensorFlow**
- **Keras**
- **Scikit-learn**
- **Optuna**
- **Natural Language Processing (NLP)**
- **Word2Vec**
- **Artificial Neural Networks (ANN)**
- **Google Colab**
- **Streamlit**
- **GitHub**

---

## 📸 Application Screenshots

The Streamlit application provides an interactive interface for disaster response classification using both Word2Vec models.

### 🏠 Home Page

Displays the project overview, model information, and performance summary.

![Home Page](screenshots/cbow_home1.png)
![Home Page](screenshots/cbow_home2.png)

### 🔮 Single Prediction

Allows users to enter an individual disaster-related message and generate predictions using CBOW or Skip-gram.

![Single Prediction](screenshots/cbow.sigle_pred1.png)
![Single Prediction](screenshots/cbow_single_pred2.png)
![Single Prediction](screenshots/skipgram_single_pred1.png)
![Single Prediction](screenshots/skipgram_single_pred2.png)

### 📂 Bulk Prediction

Allows users to upload a CSV file containing multiple disaster-related messages and download the prediction results.

![Bulk Prediction](screenshots/cbow_bulk_pred1.png)
![Bulk Prediction](screenshots/cbow_bulk_pred2.png)
![Bulk Prediction](screenshots/cbow_bulk_pred3.png)
![Bulk Prediction](screenshots/skipgram_bul_pred1.png)
![Bulk Prediction](screenshots/skipgram_bulk_pred2.png)
![Bulk Prediction](screenshots/skipgram_bulk_pred3.png)
### 📊 Model Analytics

Displays model performance metrics, visualizations, and comparisons between CBOW and Skip-gram.

![Model Analytics](screenshots/model_analysis_cbow_skipgram.png)
![Model Analytics](screenshots/model_analysis_cbow_skipgram2.png)
![Model Analytics](screenshots/model_analysis_cbow_skipgram3.png)
![Model Analytics](screenshots/model_analysis_cbow_skipgram4.png)
![Model Analytics](screenshots/model_analysis_cbow_skipgram5.png)

### Model analysis

Provides a comparison of the final evaluation results obtained from both Word2Vec architectures.

![Model Comparison](screenshots/classification_report_cbow.png)
![Model Comparison](screenshots/classification_report_skipgram.png)

## About
![About](screenshots/about_cbow_skipgram.png)
![About](screenshots/about_cbow_skipgram2.png)
![About](screenshots/about_cbow_skipgram3.png)


---

## 🤖 Word Embedding Models

Two Word2Vec architectures were implemented to generate word embeddings.

### 1. CBOW (Continuous Bag of Words)

CBOW predicts a target word based on its surrounding context words.

It learns word representations by using the surrounding words to predict the missing or central word.

### 2. Skip-gram

Skip-gram predicts surrounding context words based on a given target word.

It learns word representations by using the target word to predict its neighboring words.

### Word2Vec Configuration

| Parameter | Value |
|---|---:|
| Embedding Dimension | 100 |
| Context Window | 5 |
| Minimum Word Count | 2 |
| Training Epochs | 20 |
| Architectures | CBOW and Skip-gram |

Both architectures were trained separately, and their embeddings were used to generate sentence-level representations for ANN classification.

---

## 📊 Dataset

The project uses a disaster-related tweet classification dataset obtained from Hugging Face.

The dataset contains **76,484 records** divided into training, validation, and testing sets.

### Dataset Split

| Dataset | Number of Records |
|---|---:|
| Training | 53,531 |
| Validation | 7,793 |
| Testing | 15,160 |
| **Total** | **76,484** |

### Dataset Columns

| Column | Description |
|---|---|
| `tweet_text` | Disaster-related social media message |
| `class_label` | Humanitarian response category |

### Target Categories

The dataset contains ten classification categories:

1. `caution_and_advice`
2. `displaced_people_and_evacuations`
3. `infrastructure_and_utility_damage`
4. `injured_or_dead_people`
5. `missing_or_found_people`
6. `not_humanitarian`
7. `other_relevant_information`
8. `requests_or_urgent_needs`
9. `rescue_volunteering_or_donation_effort`
10. `sympathy_and_support`

---

## 🔍 Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset and identify patterns in disaster-related messages.

The EDA process included:

- Checking dataset dimensions
- Identifying missing values
- Checking duplicate records
- Analyzing class distribution
- Visualizing category frequencies
- Understanding text length distribution
- Analyzing frequently occurring words

---

## 🔄 Overall NLP and Deep Learning Workflow

The project follows the following workflow:

```text
Data Collection
       ↓
Dataset Exploration
       ↓
Text Preprocessing
       ↓
Text Tokenization
       ↓
Word2Vec Model Training
       ↓
CBOW and Skip-gram Embeddings
       ↓
Sentence Embedding Generation
       ↓
Feature Standardization
       ↓
ANN Model Building
       ↓
Hyperparameter Optimization
       ↓
Model Evaluation
       ↓
CBOW and Skip-gram Comparison
       ↓
Streamlit Deployment
```

---

## 📝 Text Preprocessing

Text preprocessing was performed to prepare the disaster-related messages for Word2Vec training and classification.

The preprocessing process included:

- Converting text into lowercase
- Removing unnecessary characters
- Cleaning text data
- Tokenizing sentences into words
- Preparing tokenized data for Word2Vec training

The processed tokens were used to train the CBOW and Skip-gram models.

---

## 🧠 Word2Vec Model Training

Word2Vec was implemented using the Gensim library.

Two separate embedding models were trained:

- CBOW Word2Vec
- Skip-gram Word2Vec

Both models generated **100-dimensional word vectors**.

The trained word embeddings were used to create sentence-level embeddings by combining the word vectors corresponding to each message.

The resulting sentence embeddings were then used as input features for the ANN models.

---

## ⚙️ Feature Standardization

The generated sentence embeddings were standardized before ANN training.

Separate standardization was performed for:

- CBOW sentence embeddings
- Skip-gram sentence embeddings

The training data was used to fit the respective scalers, and the same transformations were applied to the validation and test data.

This ensured consistent feature scaling across the datasets.

---

## 🧠 Artificial Neural Network Model Building

Two separate Artificial Neural Network models were developed using the sentence embeddings generated from Word2Vec.

### CBOW-Based ANN

The CBOW sentence embeddings were used to train an ANN model for ten-category disaster response classification.

### Skip-gram-Based ANN

The Skip-gram sentence embeddings were used to train another ANN model for the same classification task.

Both models were evaluated using the same test dataset to compare their classification performance.

---

## ⚙️ Hyperparameter Optimization

Optuna was used to optimize the ANN model hyperparameters.

The optimization process focused on finding suitable configurations to improve model performance.

The ANN models were trained and evaluated using the training and validation datasets before final testing.

---

# 📊 Final Model Comparison

The final CBOW and Skip-gram ANN models were evaluated using the following metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Weighted F1-Score

### Final Test Results

| Evaluation Metric | CBOW Optimized ANN | Skip-gram Optimized ANN |
|---|---:|---:|
| Test Accuracy | **73.23%** | 72.49% |
| Test Macro Precision | 70.79% | **71.04%** |
| Test Macro Recall | **68.74%** | 66.98% |
| Test Macro F1-Score | **69.55%** | 68.48% |
| Test Weighted F1-Score | **72.70%** | 71.60% |

### Result Analysis

- CBOW achieved higher test accuracy.
- CBOW achieved higher macro recall.
- CBOW achieved higher macro F1-score.
- CBOW achieved higher weighted F1-score.
- Skip-gram achieved slightly higher macro precision.

Based on the final test results, **CBOW achieved better overall performance across most evaluation metrics**, while Skip-gram performed slightly better in macro precision.

Both models are retained in the application for prediction and comparison.

---

# 🌐 Streamlit Deployment

The trained CBOW and Skip-gram ANN models were integrated into an interactive Streamlit web application.

The application allows users to classify individual disaster-related messages and perform bulk predictions using uploaded CSV files.

### Application Sections

1. **Home** – Displays project information and model performance.
2. **Single Prediction** – Generates predictions for individual text messages.
3. **Bulk Prediction** – Processes multiple messages from uploaded CSV files.
4. **Model Analytics** – Displays evaluation metrics and model visualizations.
5. **About** – Provides project information and technical details.

### Prediction Output

The application predicts one of the following ten humanitarian response categories:

```text
caution_and_advice
displaced_people_and_evacuations
infrastructure_and_utility_damage
injured_or_dead_people
missing_or_found_people
not_humanitarian
other_relevant_information
requests_or_urgent_needs
rescue_volunteering_or_donation_effort
sympathy_and_support
```

The application also displays the prediction confidence.

---

# 💻 How to Run the Project Locally

## 1. Clone the Repository

```bash
git clone https://github.com/shreyagoudarigela-maker/AI-Powered_Disaster_Response_Classification_using_Word2Vec.git
```

## 2. Open the Project Folder

```bash
cd AI-Powered_Disaster_Response_Classification_using_Word2Vec
```

## 3. Create a Virtual Environment

```bash
python -m venv venv
```

## 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

## 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

## 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

# 📁 Project Structure

```text
AI-Powered_Disaster_Response_Classification_using_Word2Vec/
│
├── app.py
│
├── prediction.py
│
├── test_prediction.py
│
├── requirements.txt
│
├── .gitignore
│
├── README.md
│
└── word2vec_ann_artifacts/
    │
    ├── ann_cbow.keras
    ├── ann_skipgram.keras
    │
    ├── word2vec_cbow.model
    ├── word2vec_skipgram.model
    │
    ├── scaler_cbow.pkl
    ├── scaler_skipgram.pkl
    │
    ├── label_encoder.pkl
    ├── metadata.pkl
    │
    ├── cbow_confusion_matrix.png
    ├── skipgram_confusion_matrix.png
    │
    ├── word2vec_accuracy_curves.png
    ├── word2vec_loss_curves.png
    ├── word2vec_model_comparison.png
    │
    └── word2vec_test_results.csv
```

### File Description

| File | Description |
|---|---|
| `app.py` | Streamlit application interface |
| `prediction.py` | Text preprocessing, embedding generation, and prediction functions |
| `test_prediction.py` | Prediction testing |
| `requirements.txt` | Required Python libraries |
| `ann_cbow.keras` | Trained CBOW-based ANN model |
| `ann_skipgram.keras` | Trained Skip-gram-based ANN model |
| `word2vec_cbow.model` | Trained CBOW Word2Vec model |
| `word2vec_skipgram.model` | Trained Skip-gram Word2Vec model |
| `scaler_cbow.pkl` | Standardization object for CBOW embeddings |
| `scaler_skipgram.pkl` | Standardization object for Skip-gram embeddings |
| `label_encoder.pkl` | Saved target label encoder |
| `metadata.pkl` | Saved model metadata |
| `cbow_confusion_matrix.png` | CBOW confusion matrix |
| `skipgram_confusion_matrix.png` | Skip-gram confusion matrix |
| `word2vec_accuracy_curves.png` | Model accuracy visualization |
| `word2vec_loss_curves.png` | Model loss visualization |
| `word2vec_model_comparison.png` | Model comparison visualization |
| `word2vec_test_results.csv` | Final test evaluation results |
| `README.md` | Project documentation |

---

# 🔮 Prediction Workflow

The Streamlit application follows the following prediction process:

```text
User Enters Disaster-Related Text
             ↓
       Text Preprocessing
             ↓
        Tokenization
             ↓
   Selected Word2Vec Model
       ↙             ↘
     CBOW          Skip-gram
       ↓              ↓
 Sentence Embedding Generation
       ↓              ↓
   Standardization
       ↓              ↓
    ANN Model Prediction
       ↓              ↓
 Predicted Humanitarian Category
             ↓
      Confidence Score
```

---

# 📌 Key Features

- Disaster-related text classification
- Ten humanitarian response categories
- Text preprocessing and tokenization
- Word2Vec CBOW implementation
- Word2Vec Skip-gram implementation
- 100-dimensional word embeddings
- Sentence embedding generation
- Feature standardization
- Artificial Neural Network classification
- Optuna hyperparameter optimization
- CBOW and Skip-gram model comparison
- Model performance evaluation
- Confusion matrix visualization
- Single text prediction
- Bulk CSV prediction
- Prediction confidence display
- Interactive Streamlit application

---

# 🎓 Project Information

### Project Type

**Natural Language Processing and Deep Learning Project**

### Problem Type

**Multiclass Text Classification**

### Dataset

**Disaster-Related Tweets Dataset**

### Total Records

```text
76,484
```

### Number of Classes

```text
10 Humanitarian Response Categories
```

### Word Embedding Techniques

```text
Word2Vec CBOW
Word2Vec Skip-gram
```

### Embedding Dimension

```text
100
```

### Deep Learning Model

```text
Artificial Neural Network (ANN)
```

### Hyperparameter Optimization

```text
Optuna
```

### Best Overall Model

```text
CBOW Optimized ANN
```

### Best Test Accuracy

```text
73.23%
```

### Best Test Macro F1-Score

```text
69.55%
```

### Deployment

```text
Streamlit
```

---

## 🚀 Future Improvements

- Experiment with additional Word2Vec configurations.
- Explore advanced sentence embedding techniques.
- Improve classification performance for minority categories.
- Experiment with other deep learning architectures.
- Explore transformer-based NLP models.
- Add more detailed prediction explanations.
- Improve bulk prediction analytics.
- Deploy the application on a scalable cloud platform.

---

# 📜 Conclusion

The **AI-Powered Disaster Response Classification System using Word2Vec** demonstrates the application of Natural Language Processing and Deep Learning for classifying disaster-related social media messages into humanitarian response categories.

The project involved **text preprocessing, Word2Vec CBOW and Skip-gram implementation, sentence embedding generation, feature standardization, ANN model development, Optuna hyperparameter optimization, model evaluation, and Streamlit application development**.

The comparison between CBOW and Skip-gram provided insights into how different Word2Vec architectures influence downstream classification performance.

The final application provides an interactive platform for single and bulk disaster response classification using both trained models.

# 👩‍💻 Author

**ShreyaGoudarigela**

- **GitHub:** https://github.com/shreyagoudarigela-maker/AI-Powered_Disaster_Response_Classification_using_Word2Vec
  
- **LinkedIn:** https://www.linkedin.com/in/shreya-arigela/

---
