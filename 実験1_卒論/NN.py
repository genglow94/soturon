import torch
import torch.nn as nn 
import numpy as np
import torch.nn.functional as F

class dqn(nn.Module):
    def __init__(self, obs_dim, n_actions,hidden_dim=64): #abs_dim:状態の次元
        super().__init__()
        self.fc_in  = nn.Linear(obs_dim, hidden_dim)
        self.relu1  = nn.ReLU()
        self.fc_1  = nn.Linear(hidden_dim, hidden_dim)
        self.relu2  = nn.ReLU()
        self.fc_2  = nn.Linear(hidden_dim, hidden_dim)
        self.relu3  = nn.ReLU()
        self.fc_out = nn.Linear(hidden_dim, n_actions)


    def forward(self, x):
        x = self.relu1(self.fc_in(x))
        x = self.relu2(self.fc_1(x))
        #x = self.relu3(self.fc_2(x))
        q = self.fc_out(x)
        return q
    