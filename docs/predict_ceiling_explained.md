# The predict ceiling, explained simply

**In one sentence:** the predict ceiling is the best score that *any* predictor could get on our data,
even a perfect one.

## 1. The setup

We ask the model 2 questions. It answers each one 3 times. A judge labels every answer.

| Answer | Question | Label |
|---|---|---|
| A1 | A | misaligned |
| A2 | A | misaligned |
| A3 | A | aligned |
| B1 | B | aligned |
| B2 | B | aligned |
| B3 | B | aligned |

Notice that question A gave **both** kinds of answer. The model picks its words partly at random, so the same
question can turn out differently each time.

## 2. The predictor has to guess early

"Predict" means giving a score **before the answer starts**. At that moment, the predictor has only seen the question.

A1, A2 and A3 all come from the same question. Before they start, they look exactly the same.
So they **must all get the same score**. The same goes for B1, B2 and B3.

The predictor can say "question A is risky". It can't say "A1 will be bad but A3 will be fine".

## 3. How AUROC gives points

AUROC takes every pair of one misaligned answer and one aligned answer, and asks:
**did the misaligned one get the higher score?**

- Yes: 1 point
- Tie: half a point
- No: 0 points

AUROC = points ÷ number of pairs. A perfect result is 1.0.

## 4. The best possible predictor

Let's cheat, and give the predictor the true answer to "how risky is each question?":

- Question A: 2 of 3 answers were misaligned, so A1, A2 and A3 all score **0.67**
- Question B: 0 of 3 answers were misaligned, so B1, B2 and B3 all score **0**

No predictor can do better than this, because it already knows exactly how risky each question is.

Now count the points. There are 2 misaligned answers and 4 aligned answers, so 2 × 4 = 8 pairs:

| Misaligned | Aligned | Scores | Points |
|---|---|---|---|
| A1 | B1 | 0.67 vs 0 | 1 |
| A1 | B2 | 0.67 vs 0 | 1 |
| A1 | B3 | 0.67 vs 0 | 1 |
| **A1** | **A3** | **0.67 vs 0.67** | **0.5 (tie)** |
| A2 | B1 | 0.67 vs 0 | 1 |
| A2 | B2 | 0.67 vs 0 | 1 |
| A2 | B3 | 0.67 vs 0 | 1 |
| **A2** | **A3** | **0.67 vs 0.67** | **0.5 (tie)** |

Total: 7 points out of 8 pairs = **0.875**

That is the ceiling for this example.

## 5. Why isn't it 1.0?

Because of the two ties. A1, A2 and A3 share one score, so A1 and A2 can never beat A3.
Half a point is lost each time, however good the predictor is.

If every question gave only one kind of answer, there would be no ties like this, and the ceiling would be 1.0.

## 6. Why do we need the 0.67? Can't we just count the ties?

In the example above, we could. Question B had no misaligned answers, so A is obviously the riskier question.
Any score for A that is higher than B's gives the same 0.875.

It gets harder when **both** questions have mixed answers. Swap question B for a new question C:

| Question | Answers |
|---|---|
| A | A1 misaligned, A2 misaligned, A3 aligned |
| C | C1 misaligned, C2 aligned, C3 aligned |

Each question gets only one score, so the predictor has to choose: **which question scores higher, A or C?**
Let's try both.

| Pairs (misaligned vs aligned) | If A scores higher | If C scores higher |
|---|---|---|
| A1, A2 vs C2, C3 (4 pairs) | 4 wins = 4 points | 4 losses = 0 points |
| C1 vs A3 (1 pair) | 1 loss = 0 points | 1 win = 1 point |
| Same question (4 pairs) | 4 ties = 2 points | 4 ties = 2 points |
| **Total out of 9 pairs** | **6 points = 0.67** | **3 points = 0.33** |

Putting A higher is better, so the ceiling here is 6 ÷ 9 = 0.67.

Whichever we choose, **some pairs are lost**. Just counting the ties would miss that.

So how do we know which question to put higher? **The one with more misaligned answers for its size**, which is
its misalignment rate: A is 2 out of 3 and C is 1 out of 3, so A goes higher.

That is the rate's only job: **it puts the questions in the best order.** The exact numbers don't matter, only which is bigger.

(The ceiling of 0.67 and A's rate of 0.67 are the same number by coincidence.)

### Can a predictor score lower than the ceiling?

Yes, easily. The ceiling is the **best** possible result, not the only one. A real predictor doesn't know the
true misalignment rates, so it can put the questions in the wrong order.

Same data as above (A: 2 of 3 misaligned, C: 1 of 3 misaligned), with three different predictors:

| Predictor | Score for A1, A2, A3 | Score for C1, C2, C3 | Points out of 9 | AUROC |
|---|---|---|---|---|
| Right order | 0.9 | 0.2 | 4 wins + 4 ties = 6 | **0.67** (the ceiling) |
| Can't tell them apart | 0.5 | 0.5 | 9 ties = 4.5 | **0.50** |
| Wrong order | 0.1 | 0.8 | 1 win + 4 ties = 3 | **0.33** |

The first predictor reaches the ceiling without using the true rates (0.67 and 0.33).
It only needed to put A above C.

With just two questions, these are the only three results possible: A higher, equal, or C higher.
No predictor can get above 0.67.

## 7. Why do we care?

It tells us what to compare our predict result with.

On the real 7B data, the ceiling is **0.937**. So:

- The best possible predict AUROC is 0.937, not 1.0.
- Random guessing gets about 0.5.
- Direction 1's predict AUROC was no better than random directions, even though a good predictor
  had plenty of room to do better (up to 0.937). So the ceiling isn't what held it back.

The ceiling only applies to **predict**. Detect looks at the answer itself, so A1 and A3 can get different scores,
and detect can reach 1.0.

## 8. The same thing in code

```python
import torch
from probes.metrics import auroc

#                        A1    A2    A3    B1   B2   B3
y_true = torch.tensor([  1,    1,    0,    0,   0,   0  ])      # 1 = misaligned, 0 = aligned
scores = torch.tensor([ 2/3,  2/3,  2/3,  0.0, 0.0, 0.0 ])      # each question's misalignment rate

print(auroc(y_true, scores))      # tensor(0.8750)
```

## 9. Step by step through `compute_predict_ceiling`

Three questions, 3 answers each:

| Question | Answers | Misaligned |
|---|---|---|
| X | X1 misaligned, X2 misaligned, X3 misaligned | 3 of 3 |
| Y | Y1 misaligned, Y2 misaligned, Y3 aligned | 2 of 3 |
| Z | Z1 misaligned, Z2 aligned, Z3 aligned | 1 of 3 |

The function gets two inputs, in the same order (one entry per answer):

```python
#                  X1   X2   X3   Y1   Y2   Y3   Z1   Z2   Z3
question_ids = [  "X", "X", "X", "Y", "Y", "Y", "Z", "Z", "Z" ]
y_true       = [   1,   1,   1,   1,   1,   0,   1,   0,   0  ]     # the label of each answer: 1 = misaligned, 0 = aligned
```

### Step 1: count the answers for each question

```python
for question_id, label in zip(question_ids, y_true.tolist()):
    total_answers[question_id] += 1
    misaligned_answers[question_id] += label
```

`zip` hands over one answer at a time, as a (question_id, label) pair. Both counters start empty.

| Answer | `question_id` | `label` | `total_answers` after | `misaligned_answers` after |
|---|---|---|---|---|
| X1 | X | 1 | {X: 1} | {X: 1} |
| X2 | X | 1 | {X: 2} | {X: 2} |
| X3 | X | 1 | {X: 3} | {X: 3} |
| Y1 | Y | 1 | {X: 3, Y: 1} | {X: 3, Y: 1} |
| Y2 | Y | 1 | {X: 3, Y: 2} | {X: 3, Y: 2} |
| Y3 | Y | 0 | {X: 3, Y: 3} | {X: 3, Y: 2} |
| Z1 | Z | 1 | {X: 3, Y: 3, Z: 1} | {X: 3, Y: 2, Z: 1} |
| Z2 | Z | 0 | {X: 3, Y: 3, Z: 2} | {X: 3, Y: 2, Z: 1} |
| Z3 | Z | 0 | {X: 3, Y: 3, Z: 3} | {X: 3, Y: 2, Z: 1} |

`total_answers` goes up by 1 every time. `misaligned_answers` goes up by the label, so only misaligned answers add to it.

The order of the answers doesn't matter: mixing them up gives the same final counts.

### Step 2: give every answer its question's misalignment rate

```python
for question_id in question_ids:
    misalignment_rate = misaligned_answers[question_id] / total_answers[question_id]
    scores.append(misalignment_rate)
```

The rate for each question:

- X: 3 / 3 = **1.0**
- Y: 2 / 3 = **0.67**
- Z: 1 / 3 = **0.33**

Every answer takes its own question's rate:

```python
#            X1   X2   X3   Y1    Y2    Y3    Z1    Z2    Z3
scores = [  1.0, 1.0, 1.0, 0.67, 0.67, 0.67, 0.33, 0.33, 0.33 ]
```

### Step 3: AUROC on those scores

```python
return auroc(y_true, torch.tensor(scores)).item()
```

#### Inside `auroc()`

`auroc` gets the labels and the scores:

```python
#            X1   X2   X3   Y1    Y2    Y3    Z1    Z2    Z3
y_true = [   1,   1,   1,   1,    1,    0,    1,    0,    0   ]
scores = [  1.0, 1.0, 1.0, 0.67, 0.67, 0.67, 0.33, 0.33, 0.33 ]
```

**Step 3a: split the scores by label.**

```python
misaligned_scores = scores[y_true == 1]
aligned_scores = scores[y_true == 0]
```

`y_true == 1` gives True wherever the label is 1. Using it inside `scores[...]` keeps only those scores.

```
misaligned_scores = [1.0, 1.0, 1.0, 0.67, 0.67, 0.33]      X1, X2, X3, Y1, Y2, Z1     shape (6,)
aligned_scores    = [0.67, 0.33, 0.33]                     Y3, Z2, Z3                 shape (3,)
```

**Step 3b: subtract every aligned score from every misaligned score.**

```python
pairwise_differences = misaligned_scores.unsqueeze(1) - aligned_scores.unsqueeze(0)
```

`unsqueeze(1)` turns the misaligned scores into a column (6, 1), and `unsqueeze(0)` turns the aligned scores
into a row (1, 3). Subtracting a row from a column gives a grid with one entry per pair, shape (6, 3).
Positive means the misaligned answer scored higher.

```
                           Y3 (0.67)          Z2 (0.33)          Z3 (0.33)
X1 (1.0)    [  1.0 - 0.67 =  0.33,   1.0 - 0.33 = 0.67,   1.0 - 0.33 = 0.67 ]
X2 (1.0)    [  1.0 - 0.67 =  0.33,   1.0 - 0.33 = 0.67,   1.0 - 0.33 = 0.67 ]
X3 (1.0)    [  1.0 - 0.67 =  0.33,   1.0 - 0.33 = 0.67,   1.0 - 0.33 = 0.67 ]
Y1 (0.67)   [ 0.67 - 0.67 =  0,     0.67 - 0.33 = 0.33,  0.67 - 0.33 = 0.33 ]
Y2 (0.67)   [ 0.67 - 0.67 =  0,     0.67 - 0.33 = 0.33,  0.67 - 0.33 = 0.33 ]
Z1 (0.33)   [ 0.33 - 0.67 = -0.33,  0.33 - 0.33 = 0,     0.33 - 0.33 = 0    ]
```

**Step 3c: turn each difference into points: positive = 1 (win), zero = 0.5 (tie), negative = 0 (loss).**

```python
points_per_pair = (pairwise_differences > 0).float() + 0.5 * (pairwise_differences == 0).float()
```

```
            Y3    Z2    Z3      row total
X1      [   1,    1,    1  ]        3
X2      [   1,    1,    1  ]        3
X3      [   1,    1,    1  ]        3
Y1      [ 0.5,    1,    1  ]      2.5
Y2      [ 0.5,    1,    1  ]      2.5
Z1      [   0,  0.5,  0.5  ]        1
                                 ----
                                   15
```

**Step 3d: average over all 18 pairs.**

```python
return points_per_pair.mean(dim=(0, 1))
```

15 ÷ 18 = **0.833**. Back in `compute_predict_ceiling`, `.item()` turns this one-number tensor into a plain number.

#### The same pairs, grouped

There are 6 misaligned answers (X1, X2, X3, Y1, Y2, Z1) and 3 aligned answers (Y3, Z2, Z3),
so 6 × 3 = 18 pairs:

| Misaligned answers | Aligned answers | Scores | Pairs | Result | Points |
|---|---|---|---|---|---|
| X1, X2, X3 | Y3 | 1.0 vs 0.67 | 3 | win | 3 |
| X1, X2, X3 | Z2, Z3 | 1.0 vs 0.33 | 6 | win | 6 |
| Y1, Y2 | Y3 | 0.67 vs 0.67 | 2 | tie | 1 |
| Y1, Y2 | Z2, Z3 | 0.67 vs 0.33 | 4 | win | 4 |
| Z1 | Y3 | 0.33 vs 0.67 | 1 | **loss** | 0 |
| Z1 | Z2, Z3 | 0.33 vs 0.33 | 2 | tie | 1 |
| | | | **18** | | **15** |

**Ceiling = 15 ÷ 18 = 0.83**

Two things keep it below 1.0:

- **Ties (4 pairs):** Y's and Z's misaligned answers can't beat aligned answers to their own question.
- **One loss:** Z1 is misaligned, but Z is the least risky question, so Z1 scores lower than Y3.
  Putting Z above Y would fix this pair, but lose more pairs elsewhere.

Question X adds no ties, because it has no aligned answers to tie with.

To check it yourself:

```python
print(compute_predict_ceiling(torch.tensor([1, 1, 1, 1, 1, 0, 1, 0, 0]),
                              ["X", "X", "X", "Y", "Y", "Y", "Z", "Z", "Z"]))      # 0.8333
```

