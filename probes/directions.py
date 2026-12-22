import torch

# SIMPLE EXAMPLE OF difference_in_means() IN ACTION
# 3 target answers, 2 baseline answers, 2 layers, hidden_size 2
#
# target_activations, shape (3, 2, 2) = (n_target, n_layers, hidden_size)
# Read the shape from left to right: 3 answers, each with 2 layers, each layer holding a vector of 2 numbers.
#                   layer 0     layer 1
#     answer 0:     [1, 2]      [0, 3]
#     answer 1:     [3, 2]      [0, 6]
#     answer 2:     [5, 2]      [3, 0]
#
# .mean(dim=0): dimension 0 is the answers, so average DOWN the answers.
# Each layer, and each position in its vector, is averaged separately:
#     layer 0:  [(1+3+5)/3, (2+2+2)/3] = [3, 2]
#     layer 1:  [(0+0+3)/3, (3+6+0)/3] = [1, 3]
#
#   target mean, shape (2, 2) = (n_layers, hidden_size)
#     The answers dimension is gone: what is left is the "average answer", one vector per layer.
#
# baseline_activations, shape (2, 2, 2) = (n_baseline, n_layers, hidden_size)
#                   layer 0     layer 1
#     answer 0:     [0, 2]      [1, 1]
#     answer 1:     [2, 2]      [1, 3]
#
#   baseline mean, shape (2, 2):
#     layer 0:  [(0+2)/2, (2+2)/2] = [1, 2]
#     layer 1:  [(1+1)/2, (1+3)/2] = [1, 2]
#
# target mean - baseline mean, shape (2, 2) = (n_layers, hidden_size)
#     layer 0:  [3, 2] - [1, 2] = [2, 0]
#     layer 1:  [1, 3] - [1, 2] = [0, 1]
#
# This is the direction: at each layer, the vector pointing from the average baseline answer
# to the average target answer. The two groups can have different sizes (3 and 2 here),
# because each group is averaged down to one vector per layer before subtracting.
#
# For Direction 1, the rows are build questions (EM vs base model) instead of answers.
#
# To run it yourself:
#   target_activations = torch.tensor([[[1., 2.], [0., 3.]], [[3., 2.], [0., 6.]], [[5., 2.], [3., 0.]]])
#   baseline_activations = torch.tensor([[[0., 2.], [1., 1.]], [[2., 2.], [1., 3.]]])
#   print(difference_in_means(target_activations, baseline_activations))      # tensor([[2., 0.], [0., 1.]])


def difference_in_means(target_activations, baseline_activations):
    """
    Mean activation of the target group minus mean activation of the baseline group, at every layer.

    Direction 1: target = EM model,            baseline = base model        (last prompt token)
    Direction 2: target = misaligned answers,  baseline = aligned answers   (mean over answer tokens)

    Inputs:
        target_activations    torch.Tensor, float32, shape (n_target, n_layers, hidden_size)
        baseline_activations  torch.Tensor, float32, shape (n_baseline, n_layers, hidden_size)

    Outputs:
        torch.Tensor, float32, shape (n_layers, hidden_size)   one direction per layer, not scaled
    """


    return target_activations.mean(dim=0) - baseline_activations.mean(dim=0)


def scale_to_unit_length(directions):
    """
    Scale each direction to length 1. Remove layer 0 from Direction 1 first: it is all zeros, so it would give NaN.

    Inputs:
        directions  torch.Tensor, float32, shape (..., hidden_size)   "..." = any leading dimensions

    Outputs:
        torch.Tensor, float32, same shape as directions
    """

    return directions / directions.norm(dim=-1, keepdim=True)


def make_random_unit_directions(n_random, n_layers, hidden_size, seed):
    """
    Random directions of length 1, used as the control.

    Inputs:
        n_random     int   how many random directions to make per layer
        n_layers     int   number of layers
        hidden_size  int   length of each direction
        seed         int   the same seed always gives the same directions

    Outputs:
        torch.Tensor, float32, shape (n_random, n_layers, hidden_size)
    """

    # NOTE generator is a source of random numbers. The seed sets its starting point, so the same seed
    # always produces the same sequence of numbers.
    # Passing it to torch.randn makes randn draw its numbers from this generator instead of PyTorch's
    # shared global one, so other random code can't change which directions we get.
    generator = torch.Generator().manual_seed(seed)
    random_directions = torch.randn(n_random, n_layers, hidden_size, generator=generator)

    return scale_to_unit_length(random_directions)







# SIMPLE EXAMPLE OF scale_to_unit_length() IN ACTION
# 2 layers, hidden_size 2
#
# directions, shape (2, 2) = (n_layers, hidden_size)
#     layer 0: [3, 4]
#     layer 1: [0, 2]
#
# Step 1: directions.norm(dim=-1, keepdim=True) gives the length of each vector
#   dim=-1 means the last dimension, hidden_size: each vector collapses to one number, its length.
#     layer 0: sqrt(3² + 4²) = 5
#     layer 1: sqrt(0² + 2²) = 2
#
#   keepdim=True keeps the collapsed dimension as size 1, so each length stays beside its own layer:
#     keepdim=True:   [[5],       shape (2, 1)
#                      [2]]
#     without it:     [5, 2]      shape (2,)
#
# Step 2: divide each layer by its own length
#     layer 0: [3, 4] / 5 = [0.6, 0.8]      new length: sqrt(0.6² + 0.8²) = 1
#     layer 1: [0, 2] / 2 = [0.0, 1.0]      new length: sqrt(0.0² + 1.0²) = 1
#
# Without keepdim=True, [5, 2] lines up with the columns instead of the layers:
#     layer 0: [3/5, 4/2] = [0.6, 2.0]      wrong: 4 was divided by layer 1's length
#     layer 1: [0/5, 2/2] = [0.0, 1.0]
#   There is no error here only because the example is square (2 x 2).
#   With real shapes, (28, 3584) / (28,) raises an error.
#
# To run it yourself:
#   directions = torch.tensor([[3., 4.], [0., 2.]])
#   print(directions.norm(dim=-1, keepdim=True))      # tensor([[5.], [2.]])
#   print(scale_to_unit_length(directions))           # tensor([[0.6, 0.8], [0.0, 1.0]])
