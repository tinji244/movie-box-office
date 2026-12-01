# Movie Box Office Analysis & Prediction

This data science project analyzes the **TMDB 5000 Movie Dataset** to explore factors affecting box office revenue, tests genre-based revenue differences using **One-Way ANOVA**, and predicts movie revenue using Machine Learning models.

## Project Structure
- `data/` - Contains raw datasets (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`) and the cleaned dataset (`cleaned_movies.csv`).
- `notebooks/` - Jupyter Notebooks with step-by-step code and saved outputs:
  - `cleaning.ipynb` - Data merging, handling missing values, filtering invalid rows, and creating a `profit` feature.
  - `eda.ipynb` - Exploratory Data Analysis with statistical summaries and visualizations.
  - `anova.ipynb` - One-Way ANOVA hypothesis testing across the top 5 movie genres.
  - `modeling.ipynb` - Training and evaluating Linear Regression and Random Forest Regressor models.
- `src/app.py` - Interactive Streamlit web application displaying charts, ANOVA results, and live revenue predictions.

## Key Results
- **One-Way ANOVA Test (Top 5 Genres: Drama, Comedy, Action, Adventure, Horror):**
  - **F-Statistic:** `70.7894`
  - **P-Value:** `8.3627e-57` (`< 0.05`, confirming a statistically significant difference in box office revenue across genres)
- **Machine Learning Models Comparison:**
  - **Linear Regression R2 Score:** `0.6623`
  - **Random Forest Regressor R2 Score:** `0.7105` (Best performing model)

## How to Run the Project
1. Install the required Python libraries:
   ```bash
   pip install pandas scipy matplotlib seaborn scikit-learn streamlit
   ```
2. Launch the Streamlit web app:
   ```bash
   streamlit run src/app.py
   ```