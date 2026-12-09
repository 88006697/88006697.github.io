"""
Builds 4/index.html. The code listing and console output are read from the
files in 4/code so the page matches what the code does.
Run from the site folder:  python tools/build4.py
"""

import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
A4 = os.path.join(SITE, "4")
CODE = os.path.join(A4, "code")

NAME = "Kevin Fan, 21005203"


def read(fname):
    with open(os.path.join(CODE, fname), encoding="utf-8") as fh:
        return html.escape(fh.read().rstrip())


page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYDE 572 Assignment 4</title>
<link rel="stylesheet" href="../assets/style.css">
</head>
<body>

<h1>SYDE 572 Assignment 4</h1>
<p>{NAME}</p>

<nav><a href="../index.html">Home</a></nav>


<h2>Data</h2>

<p>I read <code>all_sentiment_shuffled.txt</code> with the
<code>read_documents</code> function from the handout. Each document is the list
of tokens after the first three columns, and its label is the pos or neg column.
The file is already shuffled, so the split is the one in the handout: the first
80% of the lines are the training set (9531 documents, 4847 pos and 4684 neg) and
the last 20% are the evaluation set (2383 documents, 1153 pos and 1230 neg).</p>


<h2>Estimating the parameters</h2>

<p><code>train_nb(documents, labels, alpha=1)</code> counts the number of
training documents with each label, N<sub>c</sub>, and how many times each word w
appears in the documents with that label, count(w, c). From these it computes</p>

<p>P(c) = N<sub>c</sub> / N</p>

<p>P(w | c) = (count(w, c) + &alpha;) / (T<sub>c</sub> + &alpha;V)</p>

<p>where N is the number of training documents, T<sub>c</sub> is the total number
of words in the training documents with label c, and V is the number of different
words in the training set (52392). The function returns the logs of these
probabilities in two dictionaries. The priors are P(pos) = 0.5086 and
P(neg) = 0.4914. The labels are taken from the training data and are not
hard-coded in the functions.</p>

<p>With &alpha; = 0 the word probability is the maximum likelihood estimate, the
fraction of the words in class c that are w. The problem is that a word seen with
only one label gets probability 0 for the other label. Its log is &minus;&infin;,
so one such word is enough to rule out that label for the whole document. With
&alpha; = 1 every word in the
vocabulary gets one imaginary occurrence in each class. This is the same idea as
the MAP smoothing example in lecture 6.5, where m imaginary heads and m imaginary
tails are added to the coin counts. I used &alpha; = 1 and did not tune it on the
evaluation set.</p>


<h2>Classifying new documents</h2>

<p>The naive Bayes assumption is that the words in a document are conditionally
independent given the label (lecture 6.2), so
P(w<sub>1</sub>, &hellip;, w<sub>n</sub> | c) = P(w<sub>1</sub> | c) &hellip;
P(w<sub>n</sub> | c). <code>score_doc_label(document, label, model)</code>
returns the log of the joint probability of the words and the label:</p>

<p>log P(c) + log P(w<sub>1</sub> | c) + &hellip; + log P(w<sub>n</sub> | c)</p>

<p>A word that appears k times is added k times. <code>classify_nb</code> computes
this score for each label and returns the label with the highest score. P(document)
is the same for both labels, so this is the label with the highest posterior
P(c | document), which is the MAP classifier from lecture 6.2.</p>

<p>A word that was never seen in training is skipped in
<code>score_doc_label</code>. It has no counts for either label, so it gives no
information about the sentiment. For a document with such words the score is the
log probability of the known words only.</p>

<h3>Sanity check 1</h3>

<table>
<tr><th>Document</th><th>P(document, pos)</th><th>P(document, neg)</th></tr>
<tr><td>['great']</td><td>0.00132</td><td>0.00053</td></tr>
<tr><td>['bad']</td><td>0.00017</td><td>0.00045</td></tr>
</table>

<p>The probability of a positive document with just the word "great" is 0.00132,
which is inside the 0.001 to 0.002 range the handout expects, and it is higher
than the negative one. For "bad" the negative probability is higher.</p>

<h3>Sanity check 2</h3>

<p>"top-quality" is not in the training vocabulary. <code>score_doc_label</code>
does not crash for ['a', 'top-quality', 'performance']. It returns &minus;12.81
for pos and &minus;13.49 for neg, which are the log prior plus the terms for "a"
and "performance" only.</p>

<h3>Small documents</h3>

<p><code>classify_nb</code> gives pos for ['great'], ['i', 'love', 'it'] and
['a', 'top-quality', 'performance'], and neg for ['bad'] and
['waste', 'of', 'money'], which is what I expected. ['not', 'bad'] is classified
as neg. A reader would call it mildly positive, but "not" and "bad" are both more
likely in negative reviews and the model scores them separately, so neg is the
output this model should give. The same problem shows up in the error analysis.</p>


<h2>Evaluating the classifier</h2>

<p><code>classify_documents</code> runs <code>classify_nb</code> on every
evaluation document and <code>accuracy</code> returns the fraction of guesses that
match the true labels. The accuracy on the evaluation set is 0.8154, which is 1943
of the 2383 documents. The two labels are close to balanced, so guessing the same
label for every document would give about 0.5.</p>


<h2>Error analysis</h2>

<p>Of the 440 misclassified documents, 246 are positive reviews guessed as neg and
194 are negative reviews guessed as pos. To find clear cases I followed the
suggestion in the handout and looked at short documents where the classifier was
confident in the wrong label. The evaluation set has 373 documents with 40 words
or less, and 64 of them are misclassified. The 40 word limit is my own choice.</p>

<p>For each of these 64 documents I computed the
probability the model gives to its wrong guess,
P(guess | doc) = 1 / (1 + exp(s<sub>true</sub> &minus; s<sub>guess</sub>)), where
s<sub>true</sub> and s<sub>guess</sub> are the scores from
<code>score_doc_label</code> for the true label and the guessed label. The script
prints the 5 documents with the highest P(guess | doc) for each true label. For
every word in them it also prints the word count times
log P(w | pos) &minus; log P(w | neg). A positive value pushes the document
towards pos and a negative value pushes it towards neg. Below I comment on 7 of
the 10 printed documents.</p>

<h3>Negation</h3>

<blockquote>this was not a waste of brad 's time or mine . good job !</blockquote>

<p>True label pos, guessed neg with P(neg | doc) = 0.9763. "waste" contributes
&minus;2.35, which means the model's P(waste | neg) is about 10 times
P(waste | pos). "not" contributes &minus;0.45 on its own, so it adds to the
negative score when it should reverse the meaning of "waste". "job" (+0.91) and
"good" (+0.11) are too weak to balance this.</p>

<blockquote>was not impressed . narrow scoped , personal reflections , applications
limited . i also read the male companion book wild at heart and was also not
impressed</blockquote>

<p>True label neg, guessed pos with P(pos | doc) = 0.9498. This is the opposite
case. "impressed" appears twice and contributes +2.10 in total, and the two "not"
only contribute &minus;0.89. Each word is scored separately, so the model cannot
see that "not" belongs to "impressed".</p>

<h3>Product names</h3>

<blockquote>i bought zonealarm internet security suite for the included zonealarm
pro firewall ( it cost much less that way ) . if i did n't already have norton
antivirus , i 'd use the antivirus , too</blockquote>

<p>True label pos, guessed neg with P(neg | doc) = 0.9997, the highest of all the
short documents. There is no clear opinion word in this review. The decision comes
from "zonealarm" (&minus;2.98 for two occurrences), "antivirus" (&minus;1.57 for
two occurrences) and "norton" (&minus;1.39). These product words were more common
in the negative training reviews, so the classifier treats them as negative
evidence. That says something about the software reviews in the training set and
nothing about this review. The repeated words are also counted twice, as if each
occurrence were independent evidence, which is part of why the probability is so
close to 1.</p>

<h3>Praise and complaints in the same review</h3>

<blockquote>excellent service , and the product worked extremely well . the only
criticism i would have is the cost of postage . it was ridiculous , the product
came in a big parcel , and inside was a dvd .</blockquote>

<p>True label pos, guessed neg with P(neg | doc) = 0.9913. The reviewer is happy
overall and has one complaint. "postage" (&minus;2.57) and "ridiculous"
(&minus;2.04) outweigh "excellent" (+1.48). "service" also counts as negative
(&minus;1.12) even though here it is "excellent service". The model adds up every
word with the same weight wherever it is in the review, so it cannot tell that the
complaint is a side remark. The same thing happens in the other direction for
"boy , this is way too much to pay for a hood on this lens . it 's a great a lens ,
but this is hardly worth the price" (true label neg, guessed pos with
P(pos | doc) = 0.9112), where "lens" (+1.65), "great" (+0.88) and "hood" (+0.80)
outweigh "pay" (&minus;0.86) and "hardly" (&minus;0.84).</p>

<h3>Labels that look wrong</h3>

<blockquote>this cd is awesome from beginning to end . i really enjoy listening to
this type of music . this cd is a must have .</blockquote>

<p>The label in the file is neg and the classifier guessed pos with
P(pos | doc) = 0.9215. The text reads as a positive review. So does "this lifts
your heart to god as you listen . beautifully done" (label neg, guessed pos with
P(pos | doc) = 0.9457). I think the labels of these two reviews are wrong, or the
rating did not match what the reviewer wrote, but I cannot check this from the
data file. If that is right, they are counted as errors even though the guess is
reasonable.</p>

<p>The negation errors and the mixed reviews both come from scoring each word
separately from the words around it. The product name error comes from what was in
the training data, and the last two look like a problem with the labels and not
with the classifier. These are only a few of the 440 errors, so I cannot say how
common each type is.</p>


<h2>Code</h2>

<h3>Console output</h3>
<pre>{read("out_naive_bayes.txt")}</pre>

<h3>naive_bayes.py</h3>
<pre>{read("naive_bayes.py")}</pre>

</body>
</html>
"""

out = os.path.join(A4, "index.html")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(page)
print("wrote", out)
