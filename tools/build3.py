"""
Builds 3/index.html. The code listings and console output are read from the
files in 3/code so the page matches what the code does.
Run from the site folder:  python tools/build3.py
"""

import glob
import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
A3 = os.path.join(SITE, "3")
CODE = os.path.join(A3, "code")

NAME = "Kevin Fan, 21005203"


def read(fname):
    with open(os.path.join(CODE, fname)) as fh:
        return html.escape(fh.read().rstrip())


# handwritten scans for part 1, named part1_scan1.jpg, part1_scan2.jpg, ...
scans = sorted(glob.glob(os.path.join(A3, "media", "part1_scan*")))
if scans:
    scan_html = '<div class="scan">\n' + "\n".join(
        f'<img src="media/{os.path.basename(s)}" alt="Handwritten work for Part 1">' for s in scans
    ) + "\n</div>"
else:
    scan_html = "<p>[scan of handwritten work goes here]</p>"


page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYDE 572 Assignment 3</title>
<link rel="stylesheet" href="../assets/style.css">
</head>
<body>

<h1>SYDE 572 Assignment 3</h1>
<p>{NAME}</p>

<nav><a href="../index.html">Home</a></nav>


<h2>Part 1: PCA by hand</h2>

<p>The data is (&minus;2, &minus;1), (&minus;1, 0), (0, 1), (1, 2), (2, 3). My
handwritten work is below, followed by the final answers.</p>

{scan_html}

<h3>Answers</h3>

<p>1. The mean is (0, 1) and the centred points all lie on the line
x<sub>2</sub> = x<sub>1</sub>, so the first principal component is
w = (1/&radic;2, 1/&radic;2)<sup>T</sup> &asymp; (0.707, 0.707)<sup>T</sup>.
&minus;w describes the same axis.</p>

<p>2. For (3, 3), the reconstruction is (2.5, 3.5) and the reconstruction error
is ||(0.5, &minus;0.5)|| = 1/&radic;2 &asymp; 0.707 (squared error 0.5).</p>

<p>3. For (3, 4), the reconstruction is (3, 4), so the reconstruction error is 0.
The point is already on the first PC line.</p>


<h2>Part 2: Data visualization</h2>

<p>I used <code>iris.data</code> from the UCI link in the handout: 150 flowers,
50 of each class (setosa, versicolor, virginica), and 4 features in cm (sepal
length, sepal width, petal length, petal width). This file is different from
scikit-learn's <code>load_iris</code> in two setosa rows (35 and 38), so
results from <code>load_iris</code> can differ slightly in the last digits.</p>

<p>Marginalizing here means keeping some of the features and dropping the rest,
which is the same as projecting the data onto those feature axes. I plotted
every single feature, every pair and every set of 3, so 4 + 6 + 4 views.</p>

<img src="media/p2_1feature.png" alt="Each feature on its own, by class">
<p class="caption">Figure 1. Each feature on its own. Each class is on its own
row with a small vertical jitter so the points do not hide each other.</p>

<img src="media/p2_2features.png" alt="All 6 pairs of features">
<p class="caption">Figure 2. All 6 pairs of features.</p>

<img src="media/p2_3features.png" alt="All 4 sets of 3 features">
<p class="caption">Figure 3. All 4 sets of 3 features.</p>

<p>Yes, some marginalizations show clear clusters. They are the ones that keep
a petal feature. In Figure 1, petal length and petal width each split setosa
from the other two classes with a clear gap: setosa petal length is 1.0 to
1.9 cm while the other classes start at 3.0 cm, and setosa petal width is 0.1 to
0.6 cm while the others start at 1.0 cm. Versicolor and virginica still overlap
on both petal features (petal length 4.5 to 5.1 cm, petal width 1.4 to 1.8 cm).
Sepal length and sepal width on their own do not give clean clusters, because the
class ranges overlap a lot. For example, sepal length is 4.3 to 5.8 cm for
setosa, 4.9 to 7.0 cm for versicolor and 4.9 to 7.9 cm for virginica.</p>

<p>In Figure 2, every pair that has a petal feature shows setosa as its own
cluster. Petal length against petal width gives the cleanest picture: three
groups along a line, with a few versicolor and virginica points mixed where
petal length is 4.5 to 5.1 cm and petal width is 1.5 to 1.8 cm. Sepal length
against sepal width also separates setosa, although one setosa point at
(4.5, 2.3) comes close to the versicolor points. In that plot versicolor and
virginica are on top of each other.
The 3-feature views in Figure 3 look like the 2-feature views that include a
petal axis. Setosa is separate and the other two classes touch.</p>

<p>To put a number on this, I ran a leave-one-out 5-nearest-neighbour classifier
on each subset of features and counted the misclassified flowers. From the kNN
lecture, kNN only works well when the distance between points reflects how
similar their labels are, so its error is a direct test of whether a view keeps
the classes apart. I used k = 5 because 1-NN is very sensitive to single noisy
points. The classes are balanced (50 each), so the plain error count is a fair
measure.</p>

<table>
<tr><th>Features kept</th><th>LOO 5-NN errors (of 150)</th></tr>
<tr><td>sepal length</td><td>55</td></tr>
<tr><td>sepal width</td><td>65</td></tr>
<tr><td>petal length</td><td>8</td></tr>
<tr><td>petal width</td><td>6</td></tr>
<tr><td>sepal length, sepal width</td><td>38</td></tr>
<tr><td>sepal length, petal length</td><td>10</td></tr>
<tr><td>sepal length, petal width</td><td>6</td></tr>
<tr><td>sepal width, petal length</td><td>8</td></tr>
<tr><td>sepal width, petal width</td><td>8</td></tr>
<tr><td>petal length, petal width</td><td>6</td></tr>
<tr><td>sepal length, sepal width, petal length</td><td>7</td></tr>
<tr><td>sepal length, sepal width, petal width</td><td>8</td></tr>
<tr><td>sepal length, petal length, petal width</td><td>6</td></tr>
<tr><td>sepal width, petal length, petal width</td><td>6</td></tr>
<tr><td>all 4 features</td><td>5</td></tr>
</table>

<p>Every subset with a petal feature has 6 to 10 errors, and petal width alone
(6) is almost as good as all 4 features (5). The sepal-only subsets have 38 to 65
errors. So the petal marginalizations are the ones that show nice clusters, and
the errors that are left come from the versicolor and virginica overlap, which
none of the views removes.</p>

<h3>Console output</h3>
<pre>{read("out_part2.txt")}</pre>

<h3>part2.py</h3>
<pre>{read("part2.py")}</pre>


<h2>Part 3: PCA</h2>

<p>I used scikit-learn's <code>PCA</code> on the 150 &times; 4 data matrix.
<code>PCA</code> centres the data (mean (5.843, 3.054, 3.759, 1.199) cm) but
does not scale it. I did not standardize the features, because all 4 are lengths
in cm, so their variances are in the same units and can be compared directly. The
variances are far from equal, though: 3.113 cm<sup>2</sup> for petal length and
0.188 cm<sup>2</sup> for sepal width. This is why petal length dominates PC1
below.</p>

<p>The PCA axes are the eigenvectors of the covariance matrix &Sigma;, each with
||w|| = 1. In the notation of the WED/MICD lecture, they are the columns of
&Phi; in the orthonormal covariance transform &Phi;<sup>T</sup>&Sigma;&Phi; =
&Lambda;, and the eigenvalues in &Lambda; are the variances along the new axes.
The sign of each axis is arbitrary.</p>

<table>
<tr><th>Axis</th><th>sepal length</th><th>sepal width</th><th>petal length</th><th>petal width</th><th>Eigenvalue (cm<sup>2</sup>)</th><th>Variance ratio</th></tr>
<tr><td>PC1</td><td>0.3616</td><td>&minus;0.0823</td><td>0.8566</td><td>0.3588</td><td>4.2248</td><td>0.9246</td></tr>
<tr><td>PC2</td><td>0.6565</td><td>0.7297</td><td>&minus;0.1758</td><td>&minus;0.0747</td><td>0.2422</td><td>0.0530</td></tr>
<tr><td>PC3</td><td>&minus;0.5810</td><td>0.5964</td><td>0.0725</td><td>0.5491</td><td>0.0785</td><td>0.0172</td></tr>
<tr><td>PC4</td><td>0.3173</td><td>&minus;0.3241</td><td>&minus;0.4797</td><td>0.7511</td><td>0.0237</td><td>0.0052</td></tr>
</table>

<p>PC1 is mostly petal length (0.857), with smaller positive parts of sepal
length and petal width, so a large PC1 value means a large flower with long
petals. PC2 is mostly sepal length and sepal width, so it measures sepal
size.</p>

<img src="media/p3_pc1.png" alt="Data projected onto PC1">
<p class="caption">Figure 4. Data projected onto the major axis (PC1), with each
class on its own row and a small vertical jitter.</p>

<img src="media/p3_pc12.png" alt="Data projected onto PC1 and PC2">
<p class="caption">Figure 5. Data projected onto the top 2 axes.</p>

<img src="media/p3_pc123.png" alt="Data projected onto PC1, PC2 and PC3">
<p class="caption">Figure 6. Data projected onto the top 3 axes.</p>

<p>On PC1 alone the classes are in order: setosa from &minus;3.2 to &minus;2.2,
well apart from the others, then versicolor, then virginica with some overlap.
Adding PC2 gives a picture close to petal length against petal width in
Figure 2. PC3 has only 1.7% of the variance, and Figure 6 does not show anything
that Figure 5 does not.</p>

<p>With the same leave-one-out 5-NN check as Part 2, PC1 alone gives 13 errors,
and 2, 3 or 4 PCs give 5 errors, which matches all 4 original features. PC1 alone
(13) is worse than petal width alone (6). This is expected because PCA picks the
direction of largest variance, not the direction that best separates the
classes, and those are not the same here.</p>

<h3>Console output</h3>
<pre>{read("out_part3.txt")}</pre>

<h3>part3.py</h3>
<pre>{read("part3.py")}</pre>


<h2>Part 4: Data compression</h2>

<p>Let X be the centred 150 &times; 4 data matrix and W<sub>k</sub> the 4 &times;
k matrix of the first k PCs. The squared Frobenius norm of X is the sum of all
its squared entries, so ||X||<sub>F</sub><sup>2</sup> = (n &minus; 1) times the
total variance = (n &minus; 1)(&lambda;<sub>1</sub> + &hellip; +
&lambda;<sub>4</sub>). The reconstruction from k PCs is
X&#770; = XW<sub>k</sub>W<sub>k</sub><sup>T</sup>, and the part that is lost is
||X &minus; X&#770;||<sub>F</sub><sup>2</sup> = (n &minus; 1)(&lambda;<sub>k+1</sub>
+ &hellip; + &lambda;<sub>4</sub>), since each &lambda;<sub>i</sub> is the variance
along PC i. So the fraction of variance explained by k PCs is the same as the
energy captured by the first k KLT components in the PCA lecture:</p>

<p>1 &minus; ||X &minus; X&#770;||<sub>F</sub><sup>2</sup> /
||X||<sub>F</sub><sup>2</sup> = (&lambda;<sub>1</sub> + &hellip; +
&lambda;<sub>k</sub>) / (&lambda;<sub>1</sub> + &hellip; +
&lambda;<sub>4</sub>).</p>

<p>For the Iris data ||X||<sub>F</sub><sup>2</sup> = 680.82 cm<sup>2</sup>, which
is a total variance of 680.82 / 149 = 4.569 cm<sup>2</sup>, the sum of the
eigenvalues in Part 3.</p>

<table>
<tr><th>k</th><th>||X &minus; X&#770;||<sub>F</sub><sup>2</sup></th><th>Variance explained</th></tr>
<tr><td>1</td><td>51.32</td><td>92.46%</td></tr>
<tr><td>2</td><td>15.23</td><td>97.76%</td></tr>
<tr><td>3</td><td>3.53</td><td>99.48%</td></tr>
<tr><td>4</td><td>0</td><td>100%</td></tr>
</table>

<p>1. The two-dimensional representation from Part 3 explains
1 &minus; 15.23 / 680.82 = 97.76% of the variance. The values match the
cumulative <code>explained_variance_ratio_</code> from scikit-learn.</p>

<p>2. One PC is enough to explain 50% of the variance. PC1 alone explains
92.46%.</p>

<h3>Console output</h3>
<pre>{read("out_part4.txt")}</pre>

<h3>part4.py</h3>
<pre>{read("part4.py")}</pre>


<h2>Part 5: Non-linear components</h2>

<p>I used scikit-learn's <code>Isomap</code> with <code>n_neighbors=3</code> and
2 components, so it can be compared with the 2-PC result in Figure 5. One
difference from the handout: scikit-learn does not fit the MDS step with gradient
descent. It builds the 3-NN graph, finds the shortest paths, and then does
classical MDS with an eigendecomposition (through <code>KernelPCA</code>).</p>

<p>With 3 neighbours the graph is not connected. It has two separate parts: the
50 setosa flowers, and the 100 versicolor and virginica flowers. scikit-learn
gives a warning and joins the two parts with the shortest edge between them, from
row 24 (setosa) to row 99 (versicolor), which is 1.64 cm long. This means every
geodesic distance between a setosa flower and any other flower goes through this
one edge.</p>

<img src="media/p5_isomap.png" alt="ISOMAP embedding with 3 nearest neighbours">
<p class="caption">Figure 7. ISOMAP embedding in 2D with 3 nearest
neighbours.</p>

<p>Setosa is still far from the other classes, but it is squeezed into a thin
line. Its spread along the second axis is 0.02, compared with 0.72 and 0.90 for
versicolor and virginica. This fits the single-edge problem above: the distance
from a setosa flower to the rest mostly depends on how far it is from row 24.
Versicolor and virginica are stretched along a bent shape and overlap more than
in the PCA plot.</p>

<table>
<tr><th>2D representation</th><th>LOO 5-NN errors (of 150)</th></tr>
<tr><td>PCA, 2 components</td><td>5</td></tr>
<tr><td>ISOMAP, 3 neighbours</td><td>11</td></tr>
<tr><td>all 4 original features</td><td>5</td></tr>
</table>

<p>For this data I think PCA is preferable, on both criteria.</p>

<p>Ability to classify: with the same leave-one-out 5-NN check, the PCA plane
gives 5 errors, the same as using all 4 features, while ISOMAP gives 11. Both
embeddings were fit on all 150 flowers without the labels, so the check treats
them the same way.</p>

<p>Data compression: 2 PCs keep 97.76% of the variance (Part 4), and PCA is a
linear map in both directions. A flower is compressed to
z = W<sub>2</sub><sup>T</sup>(x &minus; mean) and rebuilt as
mean + W<sub>2</sub>z, so the loss can be measured with the Frobenius norm. ISOMAP
has no map back to the 4 features, so its loss cannot be measured in the same
way, and a new flower has to be placed with a nearest-neighbour search against
the training points.</p>

<p>The reason ISOMAP does not help here is that its main assumption does not hold.
ISOMAP expects the points to lie on one connected, well-sampled manifold, so that
short graph paths follow the surface. Iris has only 150 points in 4D, setosa is a
separate cluster rather than part of one curved surface, and the data is already
close to linear (PC1 alone has 92.46% of the variance). With 3 neighbours the
graph breaks apart and the geodesic distances depend on a few edges. I only tried
3 neighbours, as the handout asks, so I cannot say how much a larger value would
change this.</p>

<h3>Console output</h3>
<pre>{read("out_part5.txt")}</pre>

<h3>part5.py</h3>
<pre>{read("part5.py")}</pre>


<h2>Running the code</h2>
<pre>pip install numpy scipy matplotlib scikit-learn
cd 3/code
python part2.py
python part3.py
python part4.py
python part5.py</pre>

<p>All four scripts read <code>iris.data</code> from the same folder, print the
results above and save their plots into <code>3/media</code>.
<code>part3.py</code> to <code>part5.py</code> import <code>load_iris</code> and the
plotting functions from <code>part2.py</code>. <code>part5.py</code> also prints
two warnings from scikit-learn and SciPy about the disconnected graph. They are
not errors.</p>

</body>
</html>
"""

out = os.path.join(A3, "index.html")
with open(out, "w") as fh:
    fh.write(page)
print("wrote", out)
