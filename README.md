# TweetPulse — Political Tweet Analysis

TweetPulse is a Python-based Natural Language Processing (NLP) and machine learning project designed to explore political discussions on social media through sentiment analysis, topic modelling and data visualization.

Developed by **Chukwu John Okike**, the project investigates how machine learning techniques can be used to identify discussion patterns, classify sentiments and understand relationships between topics and opinions expressed online.

## Key Features

- Text preprocessing, tokenization, stopword removal and lemmatization.
- Sentiment classification into positive, neutral and negative categories.
- Topic modelling using Latent Dirichlet Allocation (LDA).
- Feature extraction using TF-IDF.
- Machine learning model training, comparison and hyperparameter optimization.
- Performance evaluation using precision, recall, F1-score and confusion matrices.
- Data visualization and topic-sentiment analysis.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- TextBlob
- Matplotlib

## Machine Learning Models

The project implements and compares three classification algorithms:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest

GridSearchCV and cross-validation are used to optimize model parameters and select the best-performing classifier using weighted F1-score. TF-IDF is fitted within the training pipeline to prevent cross-validation data leakage. LDA uses count vectors for topic discovery.

## Experimental Results

The initial experiment analyzed 1,000 tweets, producing the following sentiment distribution:

| Sentiment | Number of Tweets | Percentage |
|---|---:|---:|
| Neutral | 534 | 53.4% |
| Positive | 312 | 31.2% |
| Negative | 154 | 15.4% |
| Total | 1,000 | 100% |

The earlier experiment reported Random Forest as the best-performing classifier. Its historical confusion matrix shows 72% test accuracy (144 of 200 examples) against automatically generated sentiment labels.

These figures describe the earlier academic experiment. The current implementation reimplements that workflow with updated evaluation methods. The original dataset is unavailable, so the historical results have not been independently reproduced.

## Data Visualizations

The project generates five visualizations:

1. Confusion Matrix
2. Sentiment Distribution
3. Topic Distribution
4. Sentiment Score Distribution
5. Topic-Sentiment Relationship

These visualizations help interpret model performance, sentiment patterns and relationships between identified topics.

Three figures from the original academic report are available in [historical_results](historical_results/README.md).

![Historical sentiment distribution](historical_results/sentiment_distribution.jpg)

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Chuks400/TweetPulse-Political-Trends.git
cd TweetPulse-Political-Trends
```

### 2. Install dependencies

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Provide a CSV dataset named `Political_tweets.csv` containing a `text` column with English-language tweets.

The original dataset is not included in this repository. A [synthetic example dataset](examples/synthetic_tweets.csv) contains 60 invented text examples for demonstrating the workflow, not for measuring real-world sentiment accuracy.

### 4. Run the program

```bash
python PoliticalTrends.py --data Political_tweets.csv --sample-size 1000
```

To try the synthetic dataset:

```bash
python PoliticalTrends.py --data examples/synthetic_tweets.csv --sample-size 60
```

Generated charts are saved in the `visualizations/` directory.

An internet connection may be required during the initial execution to download NLTK resources.

### 5. Run automated smoke tests

```bash
python tests/smoke_test.py
```

The tests cover text preprocessing, missing input, invalid CSV structure, model training and chart generation. They use synthetic text and substitute the NLTK corpus-dependent resources to run offline. They do not validate actual WordNet lemmatization or historical experimental accuracy.

## Research Applications

- Social media sentiment analysis
- Political discourse analysis
- Public opinion research
- Social and political topic discovery
- Natural language processing research
- Machine learning classification experiments

## Limitations

The project uses TextBlob-generated sentiment labels rather than independently human-annotated data. Therefore, classification performance measures agreement with these labels.

Results may vary depending on the dataset, preprocessing methods and software versions. The analyzed tweets should not be considered representative of the general population.

The project focuses on offline dataset analysis and does not include real-time social media monitoring or automated data collection.

## Future Improvements

- Integration of transformer-based models such as BERT.
- Multilingual sentiment analysis.
- Larger and more diverse datasets.
- Human-annotated sentiment evaluation.
- Interactive analytics dashboard.
- Time-based topic and sentiment analysis.

## Privacy and Ethics

This project is intended for academic research and educational purposes. Users are responsible for ensuring that their datasets comply with applicable privacy, copyright and data protection requirements. See the [privacy policy](privacy.md) and [terms of use](terms.md).

## Author

**Chukwu John Okike**

Computer Science and Technology | Artificial Intelligence | Cybersecurity | Natural Language Processing

GitHub: [Chuks400](https://github.com/Chuks400)

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
