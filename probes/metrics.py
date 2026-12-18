import torch

# WHY project() ENDS WITH .sum(dim=-1)
# A projection score is a dot product: multiply the activation and the direction number by number,
# then add up the products. activations * unit_dirs does the multiplying; .sum(dim=-1) does the adding.
# dim=-1 means "the last dimension", which is hidden_size, so each activation vector collapses to one number.
#
# Example: 2 answers, 2 layers, hidden_size 3
#   activations, shape (2, 2, 3):              unit_dirs, shape (2, 3):
#     answer 0: layer 0 [1, 2, 3]                layer 0 [1, 0, 0]
#               layer 1 [0, 1, 0]                layer 1 [0, 1, 0]
#     answer 1: layer 0 [4, 0, 1]
#               layer 1 [2, 2, 2]
#
#   activations * unit_dirs, shape (2, 2, 3)   (the same unit_dirs is reused for every answer):
#     answer 0: layer 0 [1, 0, 0]
#               layer 1 [0, 1, 0]
#     answer 1: layer 0 [4, 0, 0]
#               layer 1 [0, 2, 0]
#
#   .sum(dim=-1), shape (2, 2): each row of 3 numbers is added up into one score
#     answer 0: [1, 1]      (layer 0 score, layer 1 score)
#     answer 1: [4, 2]


def project(activations, unit_dirs):

    """
    Return the dot product of each activation with the direction, at every layer.
    A direction is one vector of length hidden_size, and we have a separate one for each layer.

    Inputs:
        activations  torch.Tensor, float32, shape (n_answers, n_layers, hidden_size)   one activation per answer
        unit_dirs    torch.Tensor, float32, shape (n_layers, hidden_size)              the direction at each layer,
                                                                                       scaled to length 1

    Outputs:
        torch.Tensor, float32, shape (n_answers, n_layers)   one score per answer per layer
                                                             (data type follows the inputs)
    """

    return (activations * unit_dirs).sum(dim=-1)     # type: torch.float.32 shape: (number of answers, n_layers). 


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

    return 0


