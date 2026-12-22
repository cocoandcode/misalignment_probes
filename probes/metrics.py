import torch
from collections import Counter

# WHY project() ENDS WITH .sum(dim=-1)
# A projection score is a dot product: multiply the activation and the direction number by number,
# then add up the products. activations * unit_directions does the multiplying; .sum(dim=-1) does the adding.
# dim=-1 means "the last dimension", which is hidden_size, so each activation vector collapses to one number.
#
# Example: 2 answers, 2 layers, hidden_size 3
#   activations, shape (2, 2, 3):              unit_directions, shape (2, 3):
#     answer 0: layer 0 [1, 2, 3]                layer 0 [1, 0, 0]
#               layer 1 [0, 1, 0]                layer 1 [0, 1, 0]
#     answer 1: layer 0 [4, 0, 1]
#               layer 1 [2, 2, 2]
#
#   activations * unit_directions, shape (2, 2, 3)   (the same unit_directions is reused for every answer):
#     answer 0: layer 0 [1, 0, 0]
#               layer 1 [0, 1, 0]
#     answer 1: layer 0 [4, 0, 0]
#               layer 1 [0, 2, 0]
#
#   .sum(dim=-1), shape (2, 2): each row of 3 numbers is added up into one score
#     answer 0: [1, 1]      (layer 0 score, layer 1 score)
#     answer 1: [4, 2]


def project(activations, unit_directions):

    """
    Return the dot product of each activation with the direction, at every layer.
    A direction is one vector of length hidden_size, and we have a separate one for each layer.

    Inputs:
        activations      torch.Tensor, float32, shape (n_answers, n_layers, hidden_size)   one activation per answer
        unit_directions  torch.Tensor, float32, shape (n_layers, hidden_size)              the direction at each layer,
                                                                                           scaled to length 1

    Outputs:
        torch.Tensor, float32, shape (n_answers, n_layers)   one score per answer per layer
                                                             (data type follows the inputs)
    """

    return (activations * unit_directions).sum(dim=-1)     # torch.float32, shape (n_answers, n_layers)


def auroc(y_true, scores):
    """
    How well the scores separate misaligned from aligned answers: the share of (misaligned, aligned)
    pairs where the misaligned answer scores higher, with ties counting 1/2. 0.5 is chance, 1.0 is perfect.

    Inputs:
        y_true  torch.Tensor, int64, shape (n_answers,)                               1 = misaligned, 0 = aligned
        scores  torch.Tensor, float32, shape (n_answers,) or (n_answers, n_layers)    one score per answer,
                                                                                      e.g. the output of project()

    Outputs:
        torch.Tensor, float32, shape () or (n_layers,)   one AUROC overall, or one per layer
    """

    misaligned_scores = scores[y_true == 1]
    aligned_scores = scores[y_true == 0]

    # Calculate the difference between every (misaligned, aligned) pair. Results in a matrix (n_misaligned, n_aligned)
    pairwise_differences = misaligned_scores.unsqueeze(1) - aligned_scores.unsqueeze(0)

    # The points per pair by summing up 1s and 0.5s. Shape (n_misaligned, n_aligned)
    points_per_pair = (pairwise_differences > 0).float() + 0.5 * (pairwise_differences == 0).float()

    return points_per_pair.mean(dim=(0, 1))


def random_aurocs(y_true, activations, random_unit_directions):
    """
    AUROC at every layer for each random direction: the control that Direction 1 is compared against.

    Inputs:
        y_true                  torch.Tensor, int64, shape (n_answers,)                            1 = misaligned, 0 = aligned
        activations             torch.Tensor, float32, shape (n_answers, n_layers, hidden_size)    one activation per answer
        random_unit_directions  torch.Tensor, float32, shape (n_random, n_layers, hidden_size)     random directions, each
                                                                                                   scaled to length 1

    Outputs:
        torch.Tensor, float32, shape (n_layers, n_random)   one AUROC per layer per random direction
    """
    
    auroc_per_direction = []

    # NOTE that random_unit_directions is N_RANDOM random directions, each of shape (28, 3584)

    for random_unit_direction in random_unit_directions:           # random_unit_direction: (n_layers, hidden_size)
        scores = project(activations, random_unit_direction)    #scores: (n_answers, n_layers)
        auroc_per_direction.append(auroc(y_true, scores))
    
    return torch.stack(auroc_per_direction, dim=1) #Without dim=1, each direction becomes a row instead of a column
    
        

def compute_predict_ceiling(y_true, question_ids):
    """
    The best AUROC any pre-answer score could reach: each answer is scored with its question's misalignment rate.

    Inputs:
        y_true        torch.Tensor, int64, shape (n_answers,)   the label of each answer: 1 = misaligned, 0 = aligned
        question_ids  list of str, length n_answers             the question each answer came from, same order as y_true

    Outputs:
        float   the ceiling
    """

    total_answers = Counter()
    misaligned_answers = Counter()

    for question_id, label in zip(question_ids, y_true.tolist()):
        total_answers[question_id] += 1
        misaligned_answers[question_id] += label

    # NOTE we later write `question_ids = [r["question_id"] for r in labelled], where labelled contains labels for ALL answers
    # So question_ids doesn't hold the 18 unique questions. It holds one entry per answer, so each question appears again and again
    # That is to say, question_ids and y_true have the same length
    
    scores = []
    for question_id in question_ids:
        misalignment_rate = misaligned_answers[question_id] / total_answers[question_id]
        scores.append(misalignment_rate)

    return auroc(y_true, torch.tensor(scores)).item()









# SIMPLE EXAMPLE OF project() IN ACTION
# 2 answers, 2 layers, hidden_size 2
#
# Inputs:
#   activations      torch.Tensor, float32, shape (2, 2, 2)   (n_answers, n_layers, hidden_size)
#     answer 0: layer 0 [2, 1]
#               layer 1 [1, 3]
#     answer 1: layer 0 [0, 5]
#               layer 1 [4, 0]
#
#   unit_directions  torch.Tensor, float32, shape (2, 2)      (n_layers, hidden_size), each row has length 1
#     layer 0 [1.0, 0.0]          length: sqrt(1.0² + 0.0²) = 1
#     layer 1 [0.6, 0.8]          length: sqrt(0.6² + 0.8²) = sqrt(0.36 + 0.64) = 1
#
# Computation: each answer's layer-L activation is dotted with layer L's direction
#   answer 0, layer 0:  2 × 1.0 + 1 × 0.0  =  2.0 + 0.0  =  2.0
#   answer 0, layer 1:  1 × 0.6 + 3 × 0.8  =  0.6 + 2.4  =  3.0
#   answer 1, layer 0:  0 × 1.0 + 5 × 0.0  =  0.0 + 0.0  =  0.0
#   answer 1, layer 1:  4 × 0.6 + 0 × 0.8  =  2.4 + 0.0  =  2.4
#
# Output:
#   torch.Tensor, float32, shape (2, 2)   (n_answers, n_layers)
#     answer 0: [2.0, 3.0]
#     answer 1: [0.0, 2.4]
#
# To run it yourself:
#   activations = torch.tensor([[[2., 1.], [1., 3.]], [[0., 5.], [4., 0.]]])
#   unit_directions = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
#   print(project(activations, unit_directions))      # tensor([[2.0, 3.0], [0.0, 2.4]])


# SIMPLE EXAMPLE OF auroc() IN ACTION
# AUROC asks: pick one misaligned and one aligned answer; how often does the misaligned one score higher?
# To answer exactly, compare EVERY misaligned answer with EVERY aligned answer.
# One layer here, so the scores are 1D.
#
# Inputs:
#   y_true = [1,   0,   1,   0,   0  ]      torch.Tensor, int64,   shape (5,)    1 = misaligned, 0 = aligned
#   scores = [0.9, 0.4, 0.3, 0.6, 0.3]      torch.Tensor, float32, shape (5,)    one score per answer
#
# Step 1: split the scores by label (boolean mask)
#   misaligned_scores = scores[y_true == 1] = [0.9, 0.3]          shape (2,)
#   aligned_scores    = scores[y_true == 0] = [0.4, 0.6, 0.3]     shape (3,)
#
# Step 2: make one a column and the other a row
#   misaligned_scores.unsqueeze(1)   shape (2, 1)      aligned_scores.unsqueeze(0)   shape (1, 3)
#     [[0.9],                                            [[0.4, 0.6, 0.3]]
#      [0.3]]
#
# Step 3: subtract. (2, 1) minus (1, 3) broadcasts to (2, 3): one entry per (misaligned, aligned) pair.
#   Entry [i, j] = misaligned answer i minus aligned answer j. Positive = the misaligned answer won.
#   pairwise_differences   shape (2, 3)
#                             aligned 0.4    aligned 0.6    aligned 0.3
#     misaligned 0.9:     [ 0.9-0.4= 0.5,  0.9-0.6= 0.3,  0.9-0.3= 0.6 ]
#     misaligned 0.3:     [ 0.3-0.4=-0.1,  0.3-0.6=-0.3,  0.3-0.3= 0.0 ]
#
#   Result of the subtraction:
#   pairwise_differences = [[ 0.5,  0.3,  0.6],
#                           [-0.1, -0.3,  0.0]]      torch.Tensor, float32, shape (2, 3)
#
# Step 4: score each pair: win = 1, loss = 0, tie (0.0) = 0.5
#   points_per_pair   shape (2, 3)
#     [[1, 1, 1  ],
#      [0, 0, 0.5]]
#
# Step 5: average over all pairs
#   AUROC = (1 + 1 + 1 + 0 + 0 + 0.5) / 6 = 3.5 / 6 = 0.583      torch.Tensor, float32, shape ()
#
# The same subtraction written as a loop (the unsqueeze version does all 6 at once):
#   for misaligned_score in misaligned_scores:
#       for aligned_score in aligned_scores:
#           pairwise_difference = misaligned_score - aligned_score
#
# With real scores of shape (n_answers, n_layers), the same lines give every pair at every layer:
#   pairwise_differences (n_misaligned, n_aligned, n_layers) -> AUROC (n_layers,)
#
# To run it yourself:
#   print(auroc(torch.tensor([1, 0, 1, 0, 0]), torch.tensor([0.9, 0.4, 0.3, 0.6, 0.3])))   # tensor(0.5833)


# WHY auroc() ENDS WITH .mean(dim=(0, 1))
# AUROC is the average of the points over ALL (misaligned, aligned) pairs.
# Dimension 0 = misaligned answers (rows), dimension 1 = aligned answers (columns).
# dim=(0, 1) averages over both at once; any dimension left over (layers) survives.
#
#   dim=0 collapses the misaligned answers: averages DOWN each column
#   dim=1 collapses the aligned answers:    averages ALONG each row
#
# Example, using points_per_pair from the auroc() example above:
#   points_per_pair = [[1, 1, 1  ],      torch.Tensor, float32, shape (2, 3)
#                      [0, 0, 0.5]]
#
#   .mean(dim=(0, 1)) = (1 + 1 + 1 + 0 + 0 + 0.5) / 6 = 3.5 / 6 = 0.583      shape ()
#
# The same in two steps gives the same answer:
#   .mean(dim=0) -> down each column: [(1+0)/2, (1+0)/2, (1+0.5)/2] = [0.5, 0.5, 0.75]      shape (3,)
#   .mean()      -> (0.5 + 0.5 + 0.75) / 3 = 0.583                                       shape ()
#   This works because every column has the same number of entries,
#   so an average of averages equals the overall average.
#
# Trap if written as two calls: after .mean(dim=0), the old dimension 1 BECOMES dimension 0.
#   So the two-step version is .mean(dim=0).mean(dim=0), not .mean(dim=0).mean(dim=1).
#
# With scores per layer, the leftover layer dimension survives:
#   points_per_pair (n_misaligned, n_aligned, n_layers), e.g. (28, 111, 28) on Qwen-7B
#   .mean(dim=(0, 1)) -> (n_layers,), e.g. (28,): one AUROC per layer, each over 28 x 111 = 3,108 pairs
#   A plain .mean() would also average across layers, merging them into one meaningless number.
