"""
SYDE 572 Assignment 4
Naive Bayes sentiment classifier for the review data.
"""

from collections import Counter
import numpy as np


def read_documents(doc_file):
    docs = []
    labels = []
    with open(doc_file, encoding='utf-8') as f:
        for line in f:
            words = line.strip().split()
            docs.append(words[3:])
            labels.append(words[1])
    return docs, labels


def train_nb(documents, labels, alpha=1):
    n_docs = Counter(labels)
    counts = {c: Counter() for c in n_docs}
    for doc, c in zip(documents, labels):
        counts[c].update(doc)

    vocab = set()
    for c in counts:
        vocab.update(counts[c])
    V = len(vocab)

    log_prior = {}
    log_prob = {}
    for c in counts:
        log_prior[c] = np.log(n_docs[c] / len(labels))
        total = sum(counts[c].values())
        # smoothing: add alpha to the count of every word
        log_prob[c] = {}
        for w in vocab:
            log_prob[c][w] = np.log((counts[c][w] + alpha) / (total + alpha * V))

    return log_prior, log_prob


def score_doc_label(document, label, model):
    log_prior, log_prob = model
    score = log_prior[label]
    for w in document:
        # words that were never seen in training are skipped
        if w in log_prob[label]:
            score += log_prob[label][w]
    return score


def classify_nb(document, model):
    log_prior, log_prob = model
    scores = {}
    for c in log_prior:
        scores[c] = score_doc_label(document, c, model)
    return max(scores, key=scores.get)


def classify_documents(docs, model):
    return [classify_nb(d, model) for d in docs]


def accuracy(true_labels, guessed_labels):
    correct = 0
    for t, g in zip(true_labels, guessed_labels):
        if t == g:
            correct += 1
    return correct / len(true_labels)


if __name__ == '__main__':
    all_docs, all_labels = read_documents('all_sentiment_shuffled.txt')

    split_point = int(0.80 * len(all_docs))
    train_docs = all_docs[:split_point]
    train_labels = all_labels[:split_point]
    eval_docs = all_docs[split_point:]
    eval_labels = all_labels[split_point:]
    print('training documents:', len(train_docs), Counter(train_labels))
    print('evaluation documents:', len(eval_docs), Counter(eval_labels))

    model = train_nb(train_docs, train_labels)
    log_prior, log_prob = model
    print('vocabulary size:', len(log_prob['pos']))
    print('P(pos) =', round(float(np.exp(log_prior['pos'])), 4))
    print('P(neg) =', round(float(np.exp(log_prior['neg'])), 4))

    # ---- sanity check 1
    print('\nsanity check 1')
    for w in ['great', 'bad']:
        for c in ['pos', 'neg']:
            print([w], c, np.exp(score_doc_label([w], c, model)))

    # --- sanity check 2
    print('\nsanity check 2')
    doc = ['a', 'top-quality', 'performance']
    print('top-quality in training vocabulary:', 'top-quality' in log_prob['pos'])
    for c in ['pos', 'neg']:
        print(doc, c, score_doc_label(doc, c, model))

    print('\nclassify_nb on small documents')
    for doc in [['great'], ['bad'], ['i', 'love', 'it'], ['waste', 'of', 'money'],
                ['a', 'top-quality', 'performance'], ['not', 'bad']]:
        print(doc, classify_nb(doc, model))

    # ------- evaluation
    guesses = classify_documents(eval_docs, model)
    acc = accuracy(eval_labels, guesses)
    print('\naccuracy on the evaluation set:', round(acc, 4))
    wrong = [i for i in range(len(eval_docs)) if guesses[i] != eval_labels[i]]
    print('misclassified:', len(wrong), 'of', len(eval_docs))
    print('true pos guessed neg:', sum(eval_labels[i] == 'pos' for i in wrong))
    print('true neg guessed pos:', sum(eval_labels[i] == 'neg' for i in wrong))

    # ------------ error analysis
    # short misclassified documents, sorted by how sure the classifier was
    errors = []
    for i in wrong:
        d = eval_docs[i]
        if len(d) <= 40:
            s_true = score_doc_label(d, eval_labels[i], model)
            s_guess = score_doc_label(d, guesses[i], model)
            p_guess = 1 / (1 + np.exp(s_true - s_guess))
            errors.append((p_guess, i))
    errors.sort(reverse=True)
    print('\nevaluation documents with 40 words or less:', sum(len(d) <= 40 for d in eval_docs))
    print('misclassified ones:', len(errors))

    # the 5 worst ones for each true label
    for label in ['pos', 'neg']:
        worst = [e for e in errors if eval_labels[e[1]] == label][:5]
        for p_guess, i in worst:
            d = eval_docs[i]
            print('\ntrue label:', eval_labels[i], ' guess:', guesses[i],
                  ' P(guess | doc) =', round(float(p_guess), 4), ' words:', len(d))
            print(' '.join(d))
            # log P(w|pos) - log P(w|neg) for each different word, times its count
            diffs = []
            for w, n in Counter(d).items():
                if w in log_prob['pos']:
                    diffs.append((round(float(n * (log_prob['pos'][w] - log_prob['neg'][w])), 2), w))
            diffs.sort()
            print('towards neg:', diffs[:4])
            print('towards pos:', diffs[::-1][:4])
            print('not in training vocabulary:', [w for w in d if w not in log_prob['pos']])
