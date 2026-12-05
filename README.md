# Spotting spam text messages (NLP)

Classifying SMS messages as spam or ham, comparing **classic text features** (bag of words and TF-IDF with linear models) against a small **LSTM** written in PyTorch.

**Notebook:** [`spam_detection.ipynb`](spam_detection.ipynb) (the readable source is [`spam_detection.py`](spam_detection.py))

## Dataset
The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Almeida and Hidalgo (CC BY 4.0), in `data/SMSSpamCollection.tsv`.
After removing duplicate texts, 12.6% of the messages are spam.

## Process
1. **Explore:** the median spam message is 148 characters with 16 digits; the median ham message is 53 characters with no digits.
2. **Clean the text:** lower-case it, and replace long numbers, prices and links with the tokens `longnumber`, `money` and `url`.
3. **Split** with stratification, then vectorise with **bag of words** and **TF-IDF** (single words and word pairs).
4. **Train classic models:** Multinomial Naive Bayes, logistic regression and a linear SVM.
5. **Train an LSTM:** learned word embeddings, then an LSTM layer and a classifier, with a weighted loss for the imbalance.
6. **Compare** the models, find the most "spammy" words, and inspect the errors.

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic regression + bag of words** | **0.990** | **0.992** | 0.931 | **0.961** |
| Linear SVM + TF-IDF | 0.988 | 0.984 | 0.924 | 0.953 |
| Naive Bayes + bag of words | 0.984 | 0.925 | **0.947** | 0.936 |
| LSTM | 0.986 | 0.953 | 0.931 | 0.942 |

- On short, keyword-heavy messages, a simple linear model is as good as, or better than, the LSTM, and it trains in under a second.
- The most spammy features are `longnumber`, `url`, `money`, `txt`, `call`, `free`, `claim` and `reply`.
- False alarms are very rare. Most errors are missed spam that avoids the usual signals, such as ringtone or adult-content messages.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook spam_detection.ipynb
```
