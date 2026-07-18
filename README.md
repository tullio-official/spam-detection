# SMS Spam Detection

A spam classifier for SMS messages. It reads a message and predicts **spam** or **ham** (a normal message).

The pipeline cleans the text (lowercase, stop-word removal, and lemmatization with spaCy), encodes it with TF-IDF, and trains two classifiers, Naive Bayes and Logistic Regression. It scores both on a held-out test set with accuracy, precision, recall, F1, and a confusion matrix, then classifies new messages with whichever model has the higher spam F1.

## Dataset

The SMS Spam Collection: 5,574 labelled English SMS messages, 747 of them spam (about 13%). The dataset is included in `data/SMSSpamCollection`, so no download is needed. Source: UCI Machine Learning Repository. Licence: CC BY 4.0.

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

> Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng ’11)* (pp. 259–262). Association for Computing Machinery. https://doi.org/10.1145/2034691.2034742

## Setup

Python 3.9 or newer.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
python spam_detection.py
```

The script runs top to bottom and prints the label counts, the small-versus-full training comparison, the metrics table, both confusion matrices, and predictions for two example messages. A saved sample run is in `output.txt`.

## Results

Full training set, scored on the held-out test set (1,115 messages):

| Model               | Accuracy | Precision | Recall | F1    |
| ------------------- | -------- | --------- | ------ | ----- |
| Naive Bayes         | 0.970    | 0.991     | 0.779  | 0.872 |
| Logistic Regression | 0.970    | 0.991     | 0.779  | 0.872 |

Both models catch 116 of the 149 spam messages and flag 1 of the 966 normal ones by mistake. They score identically, so the tie-break on spam F1 picks Naive Bayes, the simpler one, for classifying new messages.

The amount of data matters more than the model. Trained on only 500 messages, Naive Bayes catches 13% of the spam and Logistic Regression 1%. On the full training set, both catch 78%. The full comparison and both confusion matrices are in `output.txt`.
