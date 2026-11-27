import torch
import torch.nn as nn


 
class GatedFusion(nn.Module):
    def __init__(self, num_features, channel_dim=384, use_residual=False):
        super().__init__()
        self.num_features = num_features
        self.use_residual = use_residual
        self.gate = nn.Sequential(
            nn.Conv1d(channel_dim * num_features, channel_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channel_dim, channel_dim * num_features, kernel_size=1),
            nn.Sigmoid()
        )
         
        if self.use_residual:
            self.bn = nn.BatchNorm1d(channel_dim)
            self.relu = nn.ReLU(inplace=True)

    def forward(self, features):
        batch_size, num_points, channel_dim = features[0].shape
         
        concatenated = torch.cat(features, dim=-1)   

        gates = self.gate(concatenated.transpose(1, 2)).transpose(1, 2)
         
        fused_feature = torch.zeros_like(features[0])
        for i in range(self.num_features):
            start = i * channel_dim
            end = (i + 1) * channel_dim
            fused_feature += features[i] * gates[..., start:end]

        if self.use_residual:
            fused_feature = fused_feature + features[0] + features[1]
             
            fused_feature = self.relu(self.bn(fused_feature.transpose(1, 2)).transpose(1, 2))

        return fused_feature



