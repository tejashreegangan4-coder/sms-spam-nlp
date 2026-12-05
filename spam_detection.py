# %% [markdown]
# # Spotting spam text messages (NLP)
#
# **Task:** decide whether an SMS is **spam** or a normal message (**ham**).
#
# **Data:** UCI *SMS Spam Collection*: 5,574 real English messages labelled ham or spam
# (Almeida & Hidalgo, CC BY 4.0), in `data/SMSSpamCollection.tsv`.
#
# **Steps:** explore → clean text → turn words into numbers (**bag of words**, **TF-IDF**) → classic models (Naive Bayes,
# logistic regression, linear SVM) → a small **LSTM** neural network that reads words in order → compare → inspect errors.

# %%
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

df = pd.read_csv("data/SMSSpamCollection.tsv", sep="\t", header=None, names=["label", "text"], quoting=3)
df["spam"] = (df["label"] == "spam").astype(int)
print(df.shape, "| duplicates:", df.duplicated("text").sum())
df.head()

# %% [markdown]
# ## 1. Explore
# Only about **13% of messages are spam**, so this is an imbalanced problem again. Precision matters a lot:
# flagging a friend's message as spam is worse than letting one spam through.

# %%
df = df.drop_duplicates("text").reset_index(drop=True)
df["length"] = df["text"].str.len()
df["digits"] = df["text"].str.count(r"\d")
print(df["label"].value_counts(normalize=True).round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
sns.histplot(data=df, x="length", hue="label", bins=60, element="step", stat="density", common_norm=False, ax=axes[0]).set_title("Message length")
sns.boxplot(data=df, x="label", y="digits", ax=axes[1]).set_title("Digits per message (phone numbers, prices)")
plt.tight_layout()
plt.show()
df.groupby("label")[["length", "digits"]].median()

# %% [markdown]
# Spam is longer and full of digits (premium-rate numbers, prize codes, prices). Typical words tell the same story:

# %%
from collections import Counter

STOP = set("""a an the and or but if to of in on at for with is are was were be been it this that i you u me my your we
he she they them our us so not no do did does have has had will can just get got ur its im dont am up out""".split())

def clean(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"\b\d{5,}\b", " longnumber ", text)
    text = re.sub(r"[£$]\s?\d+", " money ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in STOP and len(w) > 1)

df["clean"] = df["text"].apply(clean)
for lab in ["spam", "ham"]:
    words = Counter(" ".join(df.loc[df["label"] == lab, "clean"]).split()).most_common(12)
    print(f"{lab:5s}:", ", ".join(w for w, _ in words))

# %% [markdown]
# The cleaning keeps the *signal* while removing noise: long phone numbers become `longnumber`, prices become `money`,
# links become `url`. These tokens are strong spam clues that would otherwise be scattered across thousands of unique numbers.
#
# ## 2. Split, then vectorise
# Words have to become numbers. **Bag of words** counts each word. **TF-IDF** also down-weights words that appear in almost every
# message, so rare, telling words stand out. Both are fitted on the training set only.

# %%
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["spam"], test_size=0.2, stratify=df["spam"], random_state=RANDOM_STATE
)
bow = CountVectorizer(ngram_range=(1, 2), min_df=2)
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xb_tr, Xb_te = bow.fit_transform(X_train), bow.transform(X_test)
Xt_tr, Xt_te = tfidf.fit_transform(X_train), tfidf.transform(X_test)
print("vocabulary size (words + word pairs):", len(tfidf.vocabulary_))

# %% [markdown]
# ## 3. Classic models

# %%
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def score(name, y_true, y_pred):
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}

rows, preds = [], {}
for vec_name, (A_tr, A_te) in {"BoW": (Xb_tr, Xb_te), "TF-IDF": (Xt_tr, Xt_te)}.items():
    for name, clf in {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic regression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
        "Linear SVM": LinearSVC(C=1, class_weight="balanced"),
    }.items():
        clf.fit(A_tr, y_train)
        p = clf.predict(A_te)
        preds[f"{name} + {vec_name}"] = p
        rows.append(score(f"{name} + {vec_name}", y_test, p))
classic = pd.DataFrame(rows).set_index("model").sort_values("f1", ascending=False).round(3)
classic

# %% [markdown]
# ## 4. A small LSTM that reads word order
# Bag-of-words ignores order ("not free" and "free" look similar). An **LSTM** reads the message one word at a time and keeps a memory,
# like in Module 3. Words are first mapped to learned **embeddings** (dense vectors, as in Word2Vec).

# %%
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(RANDOM_STATE)
torch.set_num_threads(4)
counts = Counter(w for t in X_train for w in t.split())
vocab = {w: i + 2 for i, (w, c) in enumerate(counts.most_common()) if c >= 2}  # 0 = padding, 1 = unknown word
MAX_LEN = 40

def encode(texts):
    out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for r, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:MAX_LEN]
        out[r, :len(ids)] = ids
    return torch.tensor(out)

tr_ids, te_ids = encode(list(X_train)), encode(list(X_test))
tr_dl = DataLoader(TensorDataset(tr_ids, torch.tensor(y_train.values, dtype=torch.float32)), batch_size=64, shuffle=True)


class SpamLSTM(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.out(self.drop(h[-1])).squeeze(1)


model = SpamLSTM(len(vocab) + 2)
pos_weight = torch.tensor((y_train == 0).sum() / (y_train == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
losses = []
for epoch in range(8):
    model.train()
    total = 0.0
    for xb, yb in tr_dl:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    losses.append(total / len(tr_dl.dataset))
print("training loss per epoch:", np.round(losses, 4))

model.eval()
with torch.no_grad():
    lstm_pred = (torch.sigmoid(model(te_ids)) > 0.5).int().numpy()
preds["LSTM"] = lstm_pred

# %% [markdown]
# ## 5. Compare everything

# %%
best_classic = classic.index[0]
compare = pd.DataFrame([score(best_classic, y_test, preds[best_classic]), score("LSTM", y_test, lstm_pred)]).set_index("model").round(3)
compare

# %%
from sklearn.metrics import ConfusionMatrixDisplay

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, name in zip(axes, [best_classic, "LSTM"]):
    ConfusionMatrixDisplay.from_predictions(y_test, preds[name], display_labels=["ham", "spam"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Which words scream "spam"? And where does the model slip?

# %%
lr = LogisticRegression(max_iter=2000, C=10, class_weight="balanced").fit(Xt_tr, y_train)
coef = pd.Series(lr.coef_[0], index=tfidf.get_feature_names_out())
print("Most spammy:", ", ".join(coef.nlargest(15).index))
print("Most hammy :", ", ".join(coef.nsmallest(15).index))

test_text = df.loc[X_test.index, "text"]
p = preds[best_classic]
errors = pd.DataFrame({"text": test_text.values, "actual": y_test.map({0: "ham", 1: "spam"}).values, "predicted": np.where(p == 1, "spam", "ham")})
errors[errors["actual"] != errors["predicted"]].head(8)

# %% [markdown]
# ## Takeaways
# - Simple text cleaning plus **TF-IDF** with a linear model is a very strong baseline: high precision and recall in well under a second of training.
# - Replacing numbers, prices and links with tokens (`longnumber`, `money`, `url`) captures what makes spam *spam*.
# - The LSTM learns word order and does about as well, but on short, keyword-heavy messages like these the classic approach is hard to beat. Deep models pay off more on longer text where meaning depends on order.
# - False alarms are very rare here (precision about 99%). The mistakes are mostly **missed spam** that avoids the classic signals, such as adult-content or ringtone messages with no long number or prize words.
