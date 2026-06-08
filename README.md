# Sentiment Analysis: Decoding Twitter Emotions

Sentiment analysis on the **Twitter US Airline Sentiment** dataset — from exploratory data analysis (EDA) and text preprocessing (NLP) to sentiment classification using two approaches: **Lexicon-based (VADER)** and **Machine Learning**.

> Project for **DAB303 – Marketing Analytics**.

---

## 1. Overview

The goal is to mine public opinion on Twitter about US airlines to derive insights that guide business decisions and improve customer experience. The project answers:

- On which date did we have the maximum number of tweets?
- What is the biggest reason for negative comments?
- How is sentiment distributed across airlines and over time?
- How well do the lexicon and ML models classify sentiment?

## 2. Data

- **Source:** `Tweets.csv` (Twitter US Airline Sentiment)
- **Size:** 14,640 rows × 15 columns
- **Label (`airline_sentiment`):** `positive`, `neutral`, `negative`
- **Key columns:** `tweet_id`, `airline_sentiment`, `airline_sentiment_confidence`, `negativereason`, `airline`, `name`, `retweet_count`, `text`, `tweet_created`, `tweet_location`, `user_timezone`

**Note:** The columns `airline_sentiment_gold`, `negativereason_gold` (>99% missing) and `tweet_coord` (~93% missing) are dropped as they add no analytical value.

> ⚠️ `Tweets.csv` is **not included** in this repo. Download the dataset and update the file path in the *How to Run* section.

## 3. Project Structure

```
.
├── Sentiment_Analysis_Problem.ipynb           # Main notebook (code + analysis)
├── Sentiment_Analysis_Problem.html            # HTML export of the notebook
├── Sentiment_Analysis_Decoding_Twitter_Emotions.pptx  # Results presentation (11 slides)
├── Tweets.csv                                 # Dataset (add it yourself)
└── README.md
```

## 4. Workflow

**a. Data Overview & Pre-Processing**
Inspect structure, unique values, and null values; convert `tweet_created` to datetime; create a `tweet_date` column; handle and drop columns with excessive missing data.

**b. Exploratory Data Analysis (EDA)**
Visualizations with `matplotlib` / `seaborn`: sentiment distribution by count, sentiment per airline, airlines by negative sentiment, the relationship between negative sentiment and date, plus **word clouds** for positive and negative groups.

**c. Text Pre-Processing (NLP)**
Clean text with `re` and `nltk`: remove special characters, lowercase, remove stop-words (with a custom list of airline names appended), tokenization, and stemming.

**d. Sentiment Classification — Two Approaches**

1. **Lexicon-based (VADER)** — `nltk.sentiment.vader`: computes polarity scores (neg/neu/pos/compound), requires no training data, and works well for short social-media text.
2. **Machine Learning** — vectorize text with `CountVectorizer` / `TfidfVectorizer` / `Word2Vec` (gensim); classify with `LogisticRegression`, `RandomForest`, and `SVM`; evaluate with `StratifiedKFold` and `accuracy_score`. Labels are encoded as `negative=0`, `neutral=1`, `positive=2`.

## 5. Key Results & Insights

- **Customer Service Issues** is the leading driver of negative sentiment (~2,910 tweets, over 40% of complaints — nearly double the second-ranked reason).
- Other reasons: late flights (~25%), lost luggage (<15%).
- **Negative sentiment dominates** across most airlines and dates, peaking on **Feb 22–23**.
- Negative word cloud highlights: *delay, cancel, customer service, baggage*; positive: *thank, great, awesome*.

**Recommendations:** prioritize improving customer service, monitor sentiment trends to anticipate crises, engage positively, and pursue continuous improvement.

## 6. Requirements

- Python 3.x

```bash
pip install pandas numpy matplotlib seaborn wordcloud nltk scikit-learn gensim
```

Download the required NLTK resources (run once):

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('vader_lexicon')
```

## 7. How to Run

1. Place `Tweets.csv` in the project folder.
2. Open `Sentiment_Analysis_Problem.ipynb` (Jupyter Notebook / JupyterLab / VS Code).
3. **Update the data path** in the CSV-reading cell — replace the original absolute path:

   ```python
   data = pd.read_csv('Tweets.csv')   # instead of the original D:\... path
   ```

4. Run the cells in order from top to bottom.

## 8. Tech Stack

`pandas` · `numpy` · `matplotlib` · `seaborn` · `wordcloud` · `nltk` (VADER) · `scikit-learn` · `gensim` (Word2Vec)
