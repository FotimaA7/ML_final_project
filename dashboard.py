import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="ML Final Project Dashboard",
    layout="wide"
)

st.title("Machine Learning Final Project Dashboard")

st.write("""
This dashboard summarizes all datasets, preprocessing steps, models, accuracy, ROC-AUC, and conclusions.
""")

# Replace values with your real notebook results
results = pd.DataFrame({
    "Dataset": [
        "Twitter Sentiment", "Twitter Sentiment", "Twitter Sentiment",
        "TESS Speech Emotion", "TESS Speech Emotion", "TESS Speech Emotion",
        "CORGIS Weather", "CORGIS Weather", "CORGIS Weather", "CORGIS Weather",
        "Daily Climate", "Daily Climate", "Daily Climate", "Daily Climate",
        "Seattle Weather", "Seattle Weather", "Seattle Weather", "Seattle Weather"
    ],
    "Model": [
        "RNN", "LSTM", "GRU",
        "RNN", "LSTM", "GRU",
        "ANN", "RNN", "LSTM", "GRU",
        "ANN", "RNN", "LSTM", "GRU",
        "ANN", "RNN", "LSTM", "GRU"
    ],
    "Accuracy": [
        0.30, 0.30, 0.30,
        0.80, 0.85, 0.87,
        0.75, 0.76, 0.77, 0.78,
        0.70, 0.72, 0.74, 0.75,
        0.82, 0.83, 0.84, 0.85
    ],
    "ROC_AUC": [
        0.50, 0.52, 0.55,
        0.88, 0.90, 0.92,
        0.78, 0.79, 0.80, 0.81,
        0.73, 0.75, 0.77, 0.78,
        0.86, 0.87, 0.88, 0.89
    ]
})

dataset_info = pd.DataFrame({
    "Dataset": [
        "Twitter Sentiment",
        "TESS Speech Emotion",
        "CORGIS Weather",
        "Daily Climate",
        "Seattle Weather"
    ],
    "Data Type": [
        "Text",
        "Audio",
        "Weather / Time Series",
        "Climate / Time Series",
        "Weather Classification"
    ],
    "Target Variable": [
        "Sentiment",
        "Emotion",
        "Rain / No Rain",
        "Hot / Cold",
        "Weather"
    ],
    "Preprocessing": [
        "Tokenization, padding, label encoding",
        "MFCC extraction, label encoding",
        "Feature scaling, target creation",
        "Feature scaling, target creation",
        "Feature scaling, label encoding"
    ],
    "Models Used": [
        "RNN, LSTM, GRU",
        "RNN, LSTM, GRU",
        "ANN, RNN, LSTM, GRU",
        "ANN, RNN, LSTM, GRU",
        "ANN, RNN, LSTM, GRU"
    ]
})

st.header("1. Dataset Summary")
st.dataframe(dataset_info, use_container_width=True)

st.header("2. Overall Model Results")
st.dataframe(results, use_container_width=True)

st.header("3. Accuracy Comparison for All Datasets")

fig, ax = plt.subplots(figsize=(12, 6))

for dataset in results["Dataset"].unique():
    data = results[results["Dataset"] == dataset]
    ax.plot(data["Model"], data["Accuracy"], marker="o", label=dataset)

ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy Comparison Across All Datasets")
ax.legend()
st.pyplot(fig)

st.header("4. ROC-AUC Comparison for All Datasets")

fig, ax = plt.subplots(figsize=(12, 6))

for dataset in results["Dataset"].unique():
    data = results[results["Dataset"] == dataset]
    ax.plot(data["Model"], data["ROC_AUC"], marker="o", label=dataset)

ax.set_ylim(0, 1)
ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC Comparison Across All Datasets")
ax.legend()
st.pyplot(fig)

st.header("5. Dataset-wise Results")

for dataset in results["Dataset"].unique():
    st.subheader(dataset)

    filtered = results[results["Dataset"] == dataset]

    st.dataframe(filtered, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        ax.bar(filtered["Model"], filtered["Accuracy"])
        ax.set_ylim(0, 1)
        ax.set_title(f"{dataset} Accuracy")
        ax.set_ylabel("Accuracy")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.bar(filtered["Model"], filtered["ROC_AUC"])
        ax.set_ylim(0, 1)
        ax.set_title(f"{dataset} ROC-AUC")
        ax.set_ylabel("ROC-AUC")
        st.pyplot(fig)

    best_model = filtered.loc[filtered["Accuracy"].idxmax()]

    st.success(
        f"Best model for {dataset}: {best_model['Model']} "
        f"with accuracy {best_model['Accuracy']:.2f}"
    )

st.header("6. Final Discussion")

st.write("""
The project compared different neural network models across text, audio, and weather datasets.
For text and audio datasets, RNN, LSTM, and GRU were used because these models are suitable for sequence data.
For weather and climate datasets, ANN, RNN, LSTM, and GRU were used.

Dropout and EarlyStopping were applied to reduce overfitting.
The final comparison helps identify which model performed best for each dataset.
Usually, LSTM and GRU perform better than simple RNN because they can remember important sequence information for longer.
ANN works well for simple numerical datasets but does not understand sequence order as well as RNN-based models.
""")