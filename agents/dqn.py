import numpy as np
import torch
from torch import nn


def scalar_features(env, obs):
    """ 
    Extract scalar features from the environment and observation.
    Returns: [battery, goal distance, goal d_row, goal d_col], each roughly in [-1, 1].
    """
    dr = (env.goal[0] - env.pos[0]) / env.size
    dc = (env.goal[1] - env.pos[1]) / env.size
    vec = obs["vector"]
    return np.array([vec[4], vec[5], dr, dc], dtype=np.float32)


class QNetwork(nn.Module):
    """Small CNN on the patch + small MLP on the scalars -> one q value per action."""

    def __init__(self, n_actions=8, window=7, n_scalars=4, channels=(16, 32), hidden=128):
        super().__init__()

        """
        2 conv layers (3 -> 16 -> 32 channels) that scan 7x7 patch
        1 linear layer (4 -> 32) that processes the 4 scalars
        Concatenate the conv output and the scalar output
        2 linear layers (32 + 32 -> 128 -> n_actions)
        Outputs one q value per action.
        """
        c1, c2 = channels
        self.conv = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1), nn.ReLU(),
            nn.Flatten())
        self.scalars = nn.Sequential(nn.Linear(n_scalars, 32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(c2 * window * window + 32, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions))

    def forward(self, patch, scalars):
        """
        Runs the network on a batch of patches and scalars.
        patch: (B, 3, W, W)   scalars: (B, 4)
        Returns: (B, n_actions) q values for each action.
        """
        z = torch.cat([self.conv(patch), self.scalars(scalars)], dim=1)
        return self.head(z)


