"""
Builds 5/index.html. The console output and the code listing are read from the
files in 5/code so the page matches what was run.
Run from the site folder:  python tools/build5.py
"""

import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
A5 = os.path.join(SITE, "5")
CODE = os.path.join(A5, "code")

NAME = "Kevin Fan, 21005203"


def read(fname):
    with open(os.path.join(CODE, fname), encoding="utf-8") as fh:
        return html.escape(fh.read().rstrip())


def fig(files, alts, width="49%"):
    # one or two images next to each other
    tags = []
    for f, a in zip(files, alts):
        tags.append(f'<img src="media/{f}" alt="{a}" style="width:{width}">')
    return "<div>" + "\n".join(tags) + "</div>"


def num(x):
    return x.replace("-", "&minus;")


def vi_rows():
    # runs_value_iteration.tsv: part, arguments, time, iterations
    rows = []
    seen = {}
    with open(os.path.join(CODE, "runs_value_iteration.tsv"), encoding="utf-8") as fh:
        for line in fh:
            part, args, t, k = line.rstrip("\n").split("\t")
            if part == "(e)":
                seen[args] = seen.get(args, 0) + 1
                part = "(e), run " + str(seen[args])
            rows.append(f'<tr><td>{part}</td><td style="text-align:left"><code>{html.escape(args)}</code></td>'
                        f"<td>{t}</td><td>{k}</td></tr>")
    return "\n".join(rows)


def q_rows():
    # runs_q_learning.tsv: part, arguments, Random, interval, Q-learning, interval
    rows = []
    with open(os.path.join(CODE, "runs_q_learning.tsv"), encoding="utf-8") as fh:
        for line in fh:
            part, args, r, rc, q, qc = line.rstrip("\n").split("\t")
            rows.append(f'<tr><td>{part}</td><td style="text-align:left"><code>{html.escape(args)}</code></td>'
                        f"<td>{num(r)} ({rc})</td><td>{num(q)} ({qc})</td></tr>")
    return "\n".join(rows)


BASE = "-w 4 -H 4 -il '(1,1)' -gl '[(4,4)]' -ll '[(4,3)]' -W '[(1,2)]'"

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYDE 572 Assignment 5</title>
<link rel="stylesheet" href="../assets/style.css">
</head>
<body>

<h1>SYDE 572 Assignment 5</h1>
<p>{NAME}</p>

<nav><a href="../index.html">Home</a></nav>


<h2>Problem 1: Value iteration in simple_rl</h2>

<p>I used simple_rl from <code>github.com/neevparikh/simple_rl</code> and ran
<code>examples/value_iteration_update_viz_example.py</code>. Cells are written
as (x, y) with (1, 1) at the bottom left. Unless a part says otherwise, the
settings are the script defaults: slip probability 0.05, &gamma; = 0.95 and
delta = 0.0001. Every move costs &minus;0.1 and a move into the lava gives
&minus;1.0. In the code a move into the goal gives 1.0 &minus; 0.1 = 0.9,
because the step cost is applied to that move too.</p>

<p>The number of iterations is taken from the last "Showing history" line that
the program prints. The library estimates the transition probabilities by
sampling each state and action 1000 times, so the values can differ in the
second decimal place between two runs of the same command.</p>


<h3>(a) Gridworld</h3>

<pre>python value_iteration_update_viz_example.py {BASE}</pre>

{fig(["p1a_grid.png"], ["4 x 4 gridworld with the final policy"], "40%")}
<p class="caption">Figure 1. The 4 &times; 4 gridworld after VI converged
(&gamma; = 0.95, delta = 0.0001, 8 iterations). The start is the blue triangle
at (1, 1), the wall is the grey cell at (1, 2), the goal is the green circle at
(4, 4) and the lava is the red circle at (4, 3).</p>


<h3>(b) Discount factor</h3>

<p>I kept delta at 0.0001 and added <code>-g</code> to the command from (a).</p>

<table>
<tr><th>&gamma;</th><th>Iterations</th><th>Value at the start (1, 1)</th></tr>
<tr><td>0.95 (Figure 1)</td><td>8</td><td>0.2</td></tr>
<tr><td>0.9</td><td>7</td><td>0.08</td></tr>
<tr><td>0.7</td><td>6</td><td>&minus;0.14</td></tr>
<tr><td>0.1</td><td>4</td><td>&minus;0.11</td></tr>
<tr><td>0.001</td><td>3</td><td>&minus;0.1</td></tr>
</table>
<p class="caption">Table 1. Iterations and start value for each &gamma;.</p>

{fig(["p1b_gamma_0.9.png", "p1b_gamma_0.7.png"], ["Policy for gamma 0.9", "Policy for gamma 0.7"], "40%")}
<p class="caption">Figure 2. Final policy for &gamma; = 0.9 (left) and
&gamma; = 0.7 (right).</p>

{fig(["p1b_gamma_0.1.png", "p1b_gamma_0.001.png"], ["Policy for gamma 0.1", "Policy for gamma 0.001"], "40%")}
<p class="caption">Figure 3. Final policy for &gamma; = 0.1 (left) and
&gamma; = 0.001 (right).</p>

<p><b>(i)</b> For &gamma; = 0.9 and &gamma; = 0.7 the policy is the same as in
Figure 1. From every cell the arrows follow a shortest path to the goal that
does not step into the lava cell. From the start this is right, up three times
along column 2, then right twice, which is 6 moves. Only the values change. The
start value drops from 0.2 to 0.08 and then to &minus;0.14, because the 0.9 for
reaching the goal is discounted more while the &minus;0.1 step costs come
first.</p>

<p>For &gamma; = 0.1 the policy does not take the shortest path everywhere. Two
arrows change. The cell (4, 2) now moves down, away from the lava, and the start
cell points left into the edge of the grid, so the agent would stay where it
is. For &gamma; = 0.001 the cell (3, 3) also moves left instead of up, which is
a detour, and the arrows in the bottom row point away from the goal or into the
edge of the grid. Every value except the cell beside the goal (0.85) is shown
as &minus;0.1, which is just the cost of one step.</p>

<p>The reason is that a reward that is k moves away is multiplied by
&gamma;<sup>k</sup>. On the 6 move path from the start, the goal reward is
worth 0.9 &times; 0.1<sup>5</sup> &asymp; 0.00001 when &gamma; = 0.1. That is
smaller than delta = 0.0001, so VI stops before this information changes the
start value. The actions at the start are left tied at about &minus;0.111,
which is the value of paying &minus;0.1 forever (&minus;0.1 / (1 &minus; 0.1)).
When I reran &gamma; = 0.1 with <code>-d 0.000000001</code> the start arrow
pointed right again, so that arrow comes from stopping early and is not the
optimal action.</p>

<p>The arrow at (4, 2) is a real change in the optimal policy. Moving left from
(4, 2) has a 0.025 chance of slipping up into the lava. That risk costs about
0.02 immediately, while the gain from being one move closer to the goal is
discounted to almost nothing. With a small &gamma; the safe move wins. The same
thing happens at (3, 3) for &gamma; = 0.001, where moving up has a 0.025 chance
of slipping right into the lava.</p>

<p>So &gamma; sets how far ahead the values look. With a large &gamma; the goal
reward reaches every cell and the policy is the shortest path. With a small
&gamma; the agent is short-sighted. It only reacts to rewards one or two moves
away, like the lava next to it, and the rest of the policy is decided by
near-ties. &gamma; also sets how fast VI converges, because in the worst case
the error only shrinks by a factor of &gamma; on each sweep. The number of
iterations went 8, 7, 6, 4, 3 as &gamma; went from 0.95 to 0.001.</p>

<p><b>(ii)</b> With <code>-g 1</code> VI still converged, in 8 iterations, and
the policy is the same as in Figure 1 (Figure 4). The values are larger, 0.36
at the start, because nothing is discounted.</p>

{fig(["p1b_gamma_1.png"], ["Policy for gamma 1"], "40%")}
<p class="caption">Figure 4. Final policy for &gamma; = 1.</p>

<p>The usual convergence argument needs &gamma; &lt; 1, since that is what
makes the error shrink on each sweep. With
&gamma; = 1 that argument does not apply, but this gridworld converges for
another reason. Every free cell can reach the goal or the lava, both are
terminal, and every other move costs &minus;0.1. So the best policy always
heads for a terminal state, and the undiscounted return stays finite. Lecture
7.2 makes the same point: &gamma; = 1 can be used when all sequences
terminate.</p>

<p>To make VI not converge, I would give the grid a cell that cannot reach any
terminal state. The grid from part (d) does this. The start cell is walled in,
every action keeps the agent there with reward &minus;0.1, and with &gamma; = 1
its value drops by 0.1 on every iteration without limit, so the change never
goes below delta. I tried it by running the part (d) command with
<code>-g 1</code>. The program stopped at the 500 iteration limit and the start
value was &minus;50.0, which is 500 &times; (&minus;0.1).</p>


<h3>(c) Delta</h3>

<p>I kept &gamma; at 0.95 and added <code>-d</code> to the command from (a).</p>

<table>
<tr><th>Delta</th><th>Iterations</th></tr>
<tr><td>1</td><td>1</td></tr>
<tr><td>0.1</td><td>4</td></tr>
<tr><td>0.01</td><td>6</td></tr>
<tr><td>0.001</td><td>7</td></tr>
<tr><td>0.0001</td><td>8</td></tr>
</table>
<p class="caption">Table 2. Iterations to convergence for each delta.</p>

<p>The number of iterations goes up as delta goes down, but slowly. Delta
shrinks by a factor of 10,000 and the iterations only go from 1 to 8.</p>

<p>VI stops once the largest change of any value in one sweep is at most delta.
With delta = 1 this is already true after the first sweep, because no value can
change by more than 1 in a single sweep here. The largest first change is 0.85,
at the cell beside the goal. The result is not a usable policy. 9 of the 13
cells have only seen the step cost and still show &minus;0.1, and their arrows
point in arbitrary directions (Figure 5).</p>

{fig(["p1c_delta_1.png"], ["Policy after one sweep with delta 1"], "40%")}
<p class="caption">Figure 5. Result with delta = 1, after one iteration.</p>

<p>After that, each 10 times smaller delta costs only one or two more
iterations. This means the largest change shrinks by a large factor on every
sweep, so the tolerance is reached geometrically and the number of iterations
grows roughly with the logarithm of 1 / delta. The policy was already the same
as Figure 1 at delta = 0.1 (4 iterations). The smaller deltas only changed the
values in the second decimal place.</p>


<h3>(d) Agent that cannot reach the goal</h3>

<pre>python value_iteration_update_viz_example.py -w 4 -H 4 -il '(1,1)' -gl '[(4,4)]' -ll '[]' -W '[(1,2),(2,1),(2,2)]'</pre>

{fig(["p1d_trapped.png"], ["Gridworld with the start cell walled in"], "40%")}
<p class="caption">Figure 6. Gridworld for part (d). The walls are at (1, 2),
(2, 1) and (2, 2), the goal is at (4, 4) and there is no lava.</p>

<p><b>(i)</b> No. The agent can only ever be in (1, 1), but the cells it cannot
reach still have values, from 0.46 to 0.89 (Figure 6). VI does not use the
start state. On every iteration it does a Bellman backup for every non-wall
cell in the state space. Each cell gets the value it would have if the agent
were placed there, which is the expected discounted return of walking to the
goal from that cell. The wall cells are not states and have no value. The only
unreachable state with a stored value of 0 is the goal itself. It is terminal,
so VI skips it, and the 1 drawn in that cell is printed by the viewer for every
goal cell.</p>

<p><b>(ii)</b> Yes. The start value converges to &minus;2.0 (Figure 6), and VI
took 136 iterations.</p>

<p>Proof. Let s<sub>0</sub> = (1, 1). Up and right are blocked by the walls at
(1, 2) and (2, 1), and left and down are blocked by the edge of the grid. A
slip only changes the direction of the move, so it is blocked as well. For all
four actions the agent stays in s<sub>0</sub> with probability 1 and gets
&minus;0.1. The Bellman backup at s<sub>0</sub> is then</p>

<p>V<sub>k</sub>(s<sub>0</sub>) = max<sub>a</sub> &sum;<sub>s'</sub>
P(s' | s<sub>0</sub>, a) (R(s<sub>0</sub>, a, s') + &gamma;
V<sub>k&minus;1</sub>(s')) = &minus;0.1 + 0.95 V<sub>k&minus;1</sub>(s<sub>0</sub>)</p>

<p>Starting from V<sub>0</sub>(s<sub>0</sub>) = 0 and applying this
repeatedly:</p>

<p>V<sub>1</sub> = &minus;0.1<br>
V<sub>2</sub> = &minus;0.1 &minus; 0.1(0.95)<br>
V<sub>3</sub> = &minus;0.1 &minus; 0.1(0.95) &minus; 0.1(0.95)<sup>2</sup><br>
V<sub>k</sub> = &minus;0.1 &sum;<sub>i=0</sub><sup>k&minus;1</sup> 0.95<sup>i</sup>
= &minus;0.1 (1 &minus; 0.95<sup>k</sup>) / (1 &minus; 0.95)
= &minus;2 (1 &minus; 0.95<sup>k</sup>)</p>

<p>As k grows, 0.95<sup>k</sup> goes to 0, so V<sub>k</sub>(s<sub>0</sub>) goes
to &minus;2. This is also the fixed point of the backup: V = &minus;0.1 + 0.95V
gives V = &minus;0.1 / 0.05 = &minus;2.</p>

<p>The same formula explains the 136 iterations. The change at s<sub>0</sub> in
iteration k is 0.1 &times; 0.95<sup>k&minus;1</sup>. This is at most 0.0001
when 0.95<sup>k&minus;1</sup> &le; 0.001, so k &minus; 1 &ge; ln(0.001) /
ln(0.95) = 134.7 and k = 136. At that point V<sub>136</sub> = &minus;2 (1
&minus; 0.95<sup>136</sup>) = &minus;1.9981, which the viewer rounds to
&minus;2.0.</p>


<h3>(e) Grid size and time</h3>

<pre>python value_iteration_update_viz_example.py -w 5 -H 5
python value_iteration_update_viz_example.py -w 10 -H 10
python value_iteration_update_viz_example.py -w 15 -H 15
python value_iteration_update_viz_example.py -w 20 -H 20
python value_iteration_update_viz_example.py -w 25 -H 25</pre>

<p><b>(i)</b> The number of states is width &times; height &minus; 1, because
the default wall at (2, 2) is not a state.</p>

<table>
<tr><th>Grid</th><th>States</th><th>Iterations</th><th>Time (s)</th><th>Time per state (ms)</th></tr>
<tr><td>5 &times; 5</td><td>24</td><td>8</td><td>0.0794</td><td>3.31</td></tr>
<tr><td>10 &times; 10</td><td>99</td><td>13</td><td>0.3693</td><td>3.73</td></tr>
<tr><td>15 &times; 15</td><td>224</td><td>19</td><td>0.8724</td><td>3.89</td></tr>
<tr><td>20 &times; 20</td><td>399</td><td>29</td><td>1.5592</td><td>3.91</td></tr>
<tr><td>25 &times; 25</td><td>624</td><td>40</td><td>2.7745</td><td>4.45</td></tr>
</table>
<p class="caption">Table 3. Time for VI on each grid size (first run of each).</p>

<p>The time grows a little faster than linearly with the number of states.
From 5 &times; 5 to 25 &times; 25 the number of states goes up 26 times and the
time goes up about 35 times. The time per state stays between 3.3 and 4.5 ms.
I ran each size two more times, and every time was within 7% of the value in
the table.</p>

<p><b>(ii)</b> One iteration runs the line</p>

<p>V<sub>k</sub>[s] = max<sub>a</sub> &sum;<sub>s'</sub> P(s' | s, a)
(R(s, a, s') + &gamma; V<sub>k&minus;1</sub>[s'])</p>

<p>once for every state. For one state and one action, the sum has one term
for each possible next state s', so up to |S| terms. Each term is O(1), because
P, R and V<sub>k&minus;1</sub>[s'] are constant time lookups. That is O(|S|)
for one action and O(|S||A|) for all the actions of one state. The max over the
|A| results is another O(|A|), which does not change the order. Doing this for
all |S| states gives O(|S| &times; |A| &times; |S|) =
O(|S|<sup>2</sup>|A|) for one iteration.</p>

<p><b>(iii)</b> The two answers are not the same. Part (ii) says one iteration
is quadratic in |S|, but the measured time in (i) is close to linear in |S|. If
the time followed |S|<sup>2</sup>, 26 times more states would take about 676
times longer, and I measured about 35 times.</p>

<p>I see three reasons. First, O(|S|<sup>2</sup>|A|) is a worst case where
every state can lead to every other state. In the gridworld an action can only
end in at most 3 cells, the intended one and the two slip directions, and the
library only loops over the next states that have a non-zero probability. One
sweep is then about 3|S||A| operations, which is O(|S||A|). Second, (i) is the
total time and (ii) is one iteration. The number of iterations also grew with
the grid, from 8 to 40, because the goal reward has to travel further. This is
why the time per state rises slowly and does not stay flat. Third, the timed
part of the program includes building the transition table, where the library
samples every state and action 1000 times. That step is proportional to |S||A|
as well.</p>

<p>With |A| = 4 fixed, both the setup and one sweep are linear in |S|, which
matches what I measured. The bound from (ii) is still correct as an upper
bound. It is just loose for a sparse problem like this one.</p>


<h2>Problem 2: Q-learning with simple_rl</h2>

<p>I ran <code>examples/q_learning_viz_example.py</code> with
<code>-m agent</code>. This runs a Random agent and the Q-learning agent for 5
instances of 60 episodes, with at most 200 steps per episode, and plots the
average cumulative reward with a 95% confidence band. The defaults are
&epsilon; = 0.1, &alpha; = 0.2, &gamma; = 0.95, uniform exploration and no
annealing. simple_rl still calls <code>time.clock()</code>, which was removed
in Python 3.8, so I set <code>time.clock = time.perf_counter</code> before
running the demo.</p>

{fig(["p2_maze.png"], ["Default maze of the Q-learning demo"], "60%")}
<p class="caption">Figure 7. The default 10 &times; 10 maze of the Q-learning
demo, drawn with <code>-m policy</code> (value iteration policy and values).
The start is at (1, 1), the goal is at (10, 8) and there are 5 lava cells.</p>

<p>To read the graphs it helps to know what an episode can cost. Every step
costs &minus;0.1, so an episode that uses all 200 steps costs &minus;20. The
shortest route to the goal is 20 moves (Figure 7), so even a perfect episode
earns 0.9 &minus; 19 &times; 0.1 = &minus;1.0. The nearest lava cell, (2, 5), is
7 moves from the start, and falling into it ends the episode at &minus;1.0
&minus; 6 &times; 0.1 = &minus;1.6. So the cumulative reward mostly measures
how long the episodes last, and an episode that ends early in lava is much
cheaper than one that wanders for 200 steps.</p>

<p>The graphs only show cumulative reward, so I also wrote a short script,
<code>count_outcomes.py</code>, that repeats the same experiment with 20
instances and counts how the episodes end. Table 4 has its output, and I use it
in parts (b) to (d).</p>

<table>
<tr><th>Setting</th><th>Cumulative reward</th><th>Goal, ep. 1 to 20</th><th>Goal, ep. 41 to 60</th><th>Lava, ep. 41 to 60</th><th>Step limit, ep. 41 to 60</th><th>Steps, ep. 41 to 60</th></tr>
<tr><td>Random agent</td><td>&minus;599.8</td><td>0.0</td><td>0.0</td><td>0.94</td><td>0.06</td><td>90.6</td></tr>
<tr><td>Default (&epsilon; = 0.1, &alpha; = 0.2, uniform)</td><td>&minus;486.6</td><td>0.08</td><td>0.34</td><td>0.65</td><td>0.02</td><td>71.5</td></tr>
<tr><td>&epsilon; = 0.01</td><td>&minus;487.7</td><td>0.09</td><td>0.32</td><td>0.68</td><td>0.0</td><td>65.4</td></tr>
<tr><td>&epsilon; = 0.5</td><td>&minus;362.2</td><td>0.02</td><td>0.12</td><td>0.87</td><td>0.01</td><td>51.6</td></tr>
<tr><td>&epsilon; = 0.99</td><td>&minus;560.4</td><td>0.01</td><td>0.01</td><td>0.94</td><td>0.06</td><td>84.7</td></tr>
<tr><td>&epsilon; = 1</td><td>&minus;583.7</td><td>0.0</td><td>0.0</td><td>0.94</td><td>0.06</td><td>85.5</td></tr>
<tr><td>&epsilon; = 0</td><td>&minus;494.5</td><td>0.09</td><td>0.34</td><td>0.64</td><td>0.01</td><td>66.8</td></tr>
<tr><td>&alpha; = 0.01</td><td>&minus;717.9</td><td>0.04</td><td>0.05</td><td>0.81</td><td>0.14</td><td>112.0</td></tr>
<tr><td>&alpha; = 0.5</td><td>&minus;373.9</td><td>0.18</td><td>0.44</td><td>0.56</td><td>0.0</td><td>42.6</td></tr>
<tr><td>&alpha; = 0.99</td><td>&minus;279.6</td><td>0.17</td><td>0.52</td><td>0.48</td><td>0.0</td><td>19.8</td></tr>
<tr><td>Softmax</td><td>&minus;566.0</td><td>0.02</td><td>0.06</td><td>0.83</td><td>0.1</td><td>91.2</td></tr>
</table>
<p class="caption">Table 4. Output of <code>count_outcomes.py</code>: average
cumulative reward after 60 episodes, the fraction of episodes that end at the
goal, in lava or at the 200 step limit, and the average number of steps per
episode. Each row changes one setting from the default.</p>


<h3>(a) Value iteration on Gym domains</h3>

<p>I do not think value iteration could run on these domains directly, for two
reasons.</p>

<p>First, VI is a planning method. The backup in Problem 1(e) needs
P(s' | s, a) and R(s, a, s') for every state and action. In Problem 1 the
gridworld gave these to VI. In Gym the agent only gets an observation and a
reward after each action, so P and R are unknown. Lecture 7.3 describes this as
the difference between planning, where a model of the environment is known, and
reinforcement learning, where the environment is initially unknown and the
agent has to interact with it.</p>

<p>Second, VI sweeps over every state and stores a value for each one. CartPole
and MountainCar have continuous states (positions and velocities), so there is
no finite list of states to sweep. In Atari a state is a screen of pixels. The
number of possible screens is finite, but it is far too large to enumerate.</p>

<p>Q-learning avoids both problems. It is model-free. The update</p>

<p>Q(s, a) &larr; Q(s, a) + &alpha; (r + &gamma; max<sub>a'</sub> Q(s', a')
&minus; Q(s, a))</p>

<p>only uses one observed transition (s, a, r, s'), which is what Gym returns
after a step, so P and R are never needed. It learns Q(s, a) and not V(s), so
the agent can pick the action with the largest Q(s, a) without a model, where
getting a policy out of V would need P again. It only updates the states the
agent actually visits, so it never has to sweep the whole state space. For
continuous or pixel states the table still has to be replaced by discretized
states or by a function approximator, but the update stays the same.</p>


<h3>(b) Epsilon</h3>

<pre>python q_learning_viz_example.py -m agent -ep 0.01
python q_learning_viz_example.py -m agent -ep 0.5
python q_learning_viz_example.py -m agent -ep 0.99</pre>

{fig(["p2b_eps_0.01.png", "p2b_eps_0.5.png"], ["Cumulative reward for epsilon 0.01", "Cumulative reward for epsilon 0.5"])}
<p class="caption">Figure 8. Cumulative reward for &epsilon; = 0.01 (left) and
&epsilon; = 0.5 (right).</p>

{fig(["p2b_eps_0.99.png"], ["Cumulative reward for epsilon 0.99"])}
<p class="caption">Figure 9. Cumulative reward for &epsilon; = 0.99.</p>

<p>With &epsilon; = 0.01 the Q-learning curve stays on the Random curve for
about the first 20 episodes and then pulls away. It ends at &minus;494.64,
against &minus;574.46 for Random. This is about the same as the default
&epsilon; = 0.1 (&minus;488.12, Figure 13). With &epsilon; = 0.5 the curve
separates from Random from the start and ends at &minus;361.82, the highest of
the three. With &epsilon; = 0.99 the curve is back on the Random curve. It ends
at &minus;576.54 against &minus;622.26, and the two confidence bands overlap.</p>

<p>So the trend is not that less exploration is always better. Table 4 shows
why &epsilon; = 0.5 has the highest curve. It reaches the goal in only 0.12 of
the last 20 episodes, against 0.32 for &epsilon; = 0.01, so it has not learned
the task better. Half of its moves are random, which makes a 20 move route hard
to finish, and the random moves drop it into lava early. Its episodes last 51.6
steps on average, against 65.4 for &epsilon; = 0.01 and 90.6 for the Random
agent. Short episodes are cheap, and that is what lifts the curve. With
&epsilon; = 0.01 the agent almost always follows its Q-values. That costs it
some long episodes early on, but its goal rate rose from 0.09 to 0.32 over the
run, so with more episodes I would expect it to end up ahead of
&epsilon; = 0.5.</p>

<pre>python q_learning_viz_example.py -m agent -ep 1
python q_learning_viz_example.py -m agent -ep 0</pre>

{fig(["p2b_eps_1.png", "p2b_eps_0.png"], ["Cumulative reward for epsilon 1", "Cumulative reward for epsilon 0"])}
<p class="caption">Figure 10. Cumulative reward for &epsilon; = 1 (left) and
&epsilon; = 0 (right).</p>

<p><b>(i)</b> With &epsilon; = 1 every action is chosen at random, so the
Q-learning agent behaves like the Random agent. The two curves lie on each
other (&minus;591.06 against &minus;620.52, with overlapping bands), and in
Table 4 its goal rate in the last 20 episodes is 0.0. The Q-values are
still updated after every step, but the agent never uses them to choose an
action, so its behaviour cannot improve.</p>

<p><b>(ii)</b> With &epsilon; = 0 the agent always takes the action with the
largest Q-value and never makes a random move. A greedy agent can get stuck on
the first thing it learns, but that does not happen here. The curve looks like
the one for &epsilon; = 0.01 and ends at &minus;502.94. The reason is the
starting values. All Q-values start at 0 and every reward before the goal is
negative, so an action the agent has tried has a negative value while an
untried action still has 0. The greedy choice is then an untried action, and
the agent explores anyway. If the starting Q-values were below the true values,
a greedy agent could lock onto the first route it finds.</p>


<h3>(c) Alpha</h3>

<pre>python q_learning_viz_example.py -m agent -a 0.01
python q_learning_viz_example.py -m agent -a 0.5
python q_learning_viz_example.py -m agent -a 0.99</pre>

{fig(["p2c_alpha_0.01.png", "p2c_alpha_0.5.png"], ["Cumulative reward for alpha 0.01", "Cumulative reward for alpha 0.5"])}
<p class="caption">Figure 11. Cumulative reward for &alpha; = 0.01 (left) and
&alpha; = 0.5 (right).</p>

{fig(["p2c_alpha_0.99.png"], ["Cumulative reward for alpha 0.99"])}
<p class="caption">Figure 12. Cumulative reward for &alpha; = 0.99.</p>

<p>Within 60 episodes a larger &alpha; gives a higher cumulative reward. With
&alpha; = 0.01 Q-learning does worse than the Random agent (&minus;711.96
against &minus;595.82). With &alpha; = 0.5 it ends at &minus;365.08, and with
&alpha; = 0.99 at &minus;279.08, where the curve is almost flat in the second
half.</p>

<p>&alpha; is the weight on the new sample in the update from (a). With
&alpha; = 0.01 each update moves a Q-value by 1% of the error, so after 60
episodes the values are still close to 0 and the reward at the goal has not
spread back along the route. The goal rate stays at about 0.05 (Table 4). It is
worse than Random because the small negative values are still enough to steer
the agent away from actions it has tried, including the ones that lead into
lava. It falls into lava less often than Random does (0.81 against 0.94),
wanders for longer, and hits the 200 step limit in 0.14 of its episodes.</p>

<p>With &alpha; = 0.5 and &alpha; = 0.99 a reward spreads back along the path
within a few episodes. In the last 20 episodes the agent reaches the goal in
0.44 and 0.52 of the episodes and the episodes are short (42.6 and 19.8 steps),
which is why the curves flatten. A large &alpha; has a cost in general. The
estimate jumps to the latest sample, so it is noisy when the transitions are
random. Here the slip probability is only 0.05, so the fast learning matters
more than the noise.</p>

<p>Table 4 also shows that with &alpha; = 0.99 about half of the last 20
episodes still end in lava. The goal route and the nearest lava are worth almost
the same per episode (&minus;1.0 and &minus;1.6), which suggests that some
instances settle on the lava route because they found it first.</p>


<h3>(d) Exploration schemes</h3>

<pre>python q_learning_viz_example.py -m agent -ex uniform
python q_learning_viz_example.py -m agent -ex softmax</pre>

{fig(["p2d_uniform.png", "p2d_softmax.png"], ["Cumulative reward for uniform exploration", "Cumulative reward for softmax exploration"])}
<p class="caption">Figure 13. Cumulative reward for uniform exploration (left)
and softmax exploration (right).</p>

<p>Uniform is &epsilon;-greedy. With probability 1 &minus; &epsilon; the agent
takes the action with the largest Q-value, and with probability &epsilon; it
takes a uniformly random action. Softmax picks action a with probability
proportional to exp(Q(s, a) / 0.2), so better actions are more likely but every
action can be chosen. The 0.2 is fixed in the library.</p>

<p>With uniform exploration the curve follows the Random curve at first and
pulls away in the second half, ending at &minus;488.12 against &minus;557.24.
With softmax the two curves lie on each other for all 60 episodes
(&minus;591.26 against &minus;578.94).</p>

<p>The uniform agent follows its current best action 9 times out of 10. Once
some Q-values point somewhere it repeats that route and improves it, and its
goal rate rises from 0.08 to 0.34 (Table 4). The softmax agent depends on how
far apart the Q-values are compared to 0.2. A gap of 0.1 between two actions
only makes the better one e<sup>0.5</sup> = 1.65 times more likely. Near the
start of this maze the values of neighbouring cells differ by less than 0.1
(Figure 7), so softmax chooses almost uniformly there, and the agent behaves
like the Random agent. Its goal rate in the last 20 episodes is only 0.06.
Softmax is only decisive when one action is clearly worse. For example, a step
into lava (&minus;1.0) next to an action worth &minus;0.3 is e<sup>&minus;3.5</sup>
&asymp; 0.03 times as likely.</p>

<p>The same difference shows in <code>-m learning</code> mode, which runs 500
episodes. With uniform exploration the agent ends up walking the same route to
the goal in almost every episode. With softmax it is still wandering and
falling into lava in many episodes at the end of the run.</p>


<h3>(e) Annealing</h3>

<p>Annealing lowers the learning rate &alpha; and the exploration rate
&epsilon; as the agent gets more experience. In simple_rl both are divided by
1 + (steps / 1000) &times; (episodes + 1) / 2000, where steps and episodes
count what the agent has done so far. For example, after 10,000 steps and 200
episodes the divisor is 1 + 10 &times; 201 / 2000 = 2.0, so &epsilon; has gone
from 0.1 to 0.05 and &alpha; from 0.2 to 0.1.</p>

<p>It helps because the agent needs different things at different times. At the
start the Q-values are wrong, so the agent should explore (large &epsilon;) and
move its estimates quickly (large &alpha;). Later the estimates are good. A
fixed &epsilon; then keeps forcing random moves that cost reward, and in this
maze a random move can drop the agent into lava. A fixed &alpha; keeps the
Q-values moving with every slip. Lowering &epsilon; lets the agent use what it
has learned, and lowering &alpha; averages over more samples so the values
settle.</p>

<p>In the visualizer (<code>-m learning</code> with and without
<code>-an</code>) the two runs look the same at first, since the divisor is
still close to 1. Later in the run the agent with <code>-an</code> makes fewer
random side steps and walks the same route to the goal more consistently, and
the numbers in the cells change less from one episode to the next. In
<code>-m agent</code> mode I could not see a difference in the graph, because
60 episodes are too few for the divisor to grow. It stays below 1.4 even if
every episode uses all 200 steps. The run with <code>-an</code> ended at
&minus;485.3 and the default at &minus;488.12.</p>


<h3>(f) Agent blocked by walls</h3>

<pre>python q_learning_viz_example.py -m agent -W '[(1,2),(2,1),(2,2)]'</pre>

{fig(["p2f_blocked.png"], ["Cumulative reward with the start cell walled in"])}
<p class="caption">Figure 14. Cumulative reward with walls at (1, 2), (2, 1)
and (2, 2).</p>

<p>Both agents end at exactly &minus;1200.0 with a confidence interval of 0.0.
The two lines lie on each other, so the graph looks like one straight line.</p>

<p>With these three walls the agent cannot leave (1, 1), as in Problem 1(d).
<code>-W</code> replaces the default wall list, so the rest of the maze is
open, but the agent cannot get there. Every action leaves it in (1, 1) with
reward &minus;0.1, so every episode runs the full 200 steps and earns 200
&times; (&minus;0.1) = &minus;20, and 60 episodes give &minus;1200. Nothing
about the reward is random, which is why the band has zero width.</p>

<p>Q-learning has nothing to learn here. All four actions give the same reward
and the same next state, so their Q-values all move toward the same number,
&minus;0.1 / (1 &minus; 0.95) = &minus;2, which is the value from Problem 1(d).
No action is better than another, so the Q-learning agent does the same as the
Random agent.</p>


<h2>Code</h2>

<h3>Value iteration runs</h3>
<p>All runs of <code>value_iteration_update_viz_example.py</code>. The time is
the "Took" line and the number of iterations is the last "Showing history" line
of each run. In the arguments, <code>(a)</code> stands for the arguments of
part (a) and <code>(d)</code> for the arguments of part (d).</p>
<table style="page-break-inside:auto">
<tr><th>Part</th><th style="text-align:left">Arguments</th><th>Time (s)</th><th>Iterations</th></tr>
{vi_rows()}
</table>

<h3>Q-learning runs</h3>
<p>All runs of <code>q_learning_viz_example.py</code>. The two numbers are the
average cumulative reward after 60 episodes that the program prints, with its
confidence interval in brackets.</p>
<table>
<tr><th>Part</th><th style="text-align:left">Arguments</th><th>Random</th><th>Q-learning</th></tr>
{q_rows()}
</table>

<h3>Console output: count_outcomes.py</h3>
<pre>{read("out_count_outcomes.txt")}</pre>

<h3>count_outcomes.py</h3>
<pre>{read("count_outcomes.py")}</pre>

</body>
</html>
"""

out = os.path.join(A5, "index.html")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(page)
print("wrote", out)
