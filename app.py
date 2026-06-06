
import pandas as pd
import joblib
import streamlit as st
import warnings
from warnings import filterwarnings

filterwarnings('ignore')


# -----------------------------
# Load Dataset
# -----------------------------
def load_data():

    data = joblib.load("movie_list.pkl")

    data = pd.DataFrame(data)

    data = data.reset_index(drop=True)

    dataframe = data.copy()

    return data, dataframe


# -----------------------------
# Load Trained Models
# -----------------------------
def load_models():

    sig = joblib.load("sigmoid_kernel.pkl")

    tfv = joblib.load("tfidf_vectorizer.pkl")

    return sig, tfv


# -----------------------------
# Calling Functions
# -----------------------------
data, dataframe = load_data()

sig, tfv = load_models()


# -----------------------------
# Recommendation Function
# -----------------------------
def give_recommendations(movie_title, model, data, dataframe):

    # Create Movie Index Mapping
    indices = pd.Series(
        data.index,
        index=data['original_title']
    ).drop_duplicates()

    # Check Movie Exists
    if movie_title not in indices:

        return ["Movie not found"]

    # Get Movie Index
    idx = indices[movie_title]

    # Similarity Scores
    model_scores = list(
        enumerate(model[idx])
    )

    # Sort Scores
    model_scores_sorted = sorted(
        model_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Top 10 Movies
    model_scores_10 = model_scores_sorted[1:11]

    # Movie Indices
    movie_indices_10 = [
        i[0] for i in model_scores_10
    ]

    # Return Recommended Movies
    return dataframe.iloc[
        movie_indices_10
    ]['original_title']

# Testing
print(
    give_recommendations(
        "Avatar",
        sig,
        data,
        dataframe
    )
)


# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Simple Movie Recommender",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------
st.title("🎬 Simple Movie Recommender")


# -----------------------------
# Description
# -----------------------------
st.write(
    "Find movies similar to your favorite one"
)


# -----------------------------
# Movie List
# -----------------------------
movie_list = sorted(
    data['original_title'].unique()
)


# -----------------------------
# Select Box
# -----------------------------
selected_movie = st.selectbox(
    "Select a movie :",
    movie_list
)


# -----------------------------
# Recommendation Button
# -----------------------------
if st.button("Get Recommendations"):

    recommendations = give_recommendations(
        selected_movie,
        sig,
        data,
        dataframe
    )

    st.subheader(
        f"Movies Similar to {selected_movie}"
    )

    for index, movie in enumerate(recommendations):

        st.write(
            f"{index + 1}. {movie}"
        )


# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.markdown(
    "This app uses Content Based Filtering"
)

