import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkP
from torch_geometric.nn import GATConv, ChebConv


class EdgeFeatureEncoder(nn.Module):

    def __init__(self, edge_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )

    def forward(self, edge_attr):
        return self.encoder(edge_attr)


class GATChebNet2_Embed_with_edge(torch.nn.Module):
    def __init__(self, edge_dim, cfg=None, input_dim=None, hidden_dim=None, output_dim=None, num_classes=None,
                 dropout_p=0.3,
                 enable_mlp=True, mlp_inter=None, K=3):
        super(GATChebNet2_Embed_with_edge, self).__init__()
        if cfg is not None:
            self.input_dim = cfg.gcn.input_dim
            self.hidden_dim = cfg.gcn.inter_dim
            self.output_dim = cfg.gcn.out_dim
            self.num_classes = cfg.num_class + 1
        else:
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.output_dim = output_dim
            self.num_classes = num_classes + 1
        if mlp_inter is not None:
            self.mlp_inter = mlp_inter
        else:
            self.mlp_inter = hidden_dim * 8

        self.enable_mlp = enable_mlp
        self.dropout_p = dropout_p
         
        self.conv1 = GATConv(self.hidden_dim * 2, self.hidden_dim, heads=4, concat=True,
                             edge_dim=self.hidden_dim)   
        self.conv2 = ChebConv(self.hidden_dim * 4, self.hidden_dim * 8, K=K)   
        if enable_mlp:
            self.conv3 = ChebConv(self.hidden_dim * 8, self.hidden_dim * 4, K=K)   
            self.bn3 = nn.LayerNorm(self.hidden_dim * 4)
        else:
            self.conv3 = ChebConv(self.hidden_dim * 8, self.output_dim, K=K)   
            self.bn3 = nn.LayerNorm(self.output_dim)
        self.bn1 = nn.LayerNorm(self.hidden_dim * 4)
        self.bn2 = nn.LayerNorm(self.hidden_dim * 8)

         
        self.edge_dim = edge_dim
        self.edge_encoder = EdgeFeatureEncoder(self.edge_dim, self.hidden_dim)

         
        self.MLP = nn.Sequential(
            nn.Linear(self.hidden_dim * 4, self.mlp_inter),   
            nn.ReLU(),
            nn.Linear(self.mlp_inter, self.output_dim),   
            nn.ReLU()
        )   
        self.MLPv = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),   
            nn.ReLU(),
        )   
        self.MLPe = nn.Sequential(
            nn.Linear(self.edge_dim, self.hidden_dim),   
            nn.ReLU(),
        )   

         
        self.linear1 = nn.Linear(self.input_dim, self.hidden_dim * 4)
        self.linear2 = nn.Linear(self.hidden_dim * 4, self.hidden_dim * 8)
        if enable_mlp:
            self.linear3 = nn.Linear(self.hidden_dim * 8, self.hidden_dim * 4)
        else:
            self.linear3 = nn.Linear(self.hidden_dim * 8, self.output_dim)
        self.linear4 = nn.Linear(self.input_dim, self.output_dim)

    def aggregate_nodes_edges(self, x_embed, edge_index, edge_embed):
        num_nodes = x_embed.size(0)
        edge_features_per_node = []

        for i in range(num_nodes):
             
            mask = (edge_index[0] == i)
            if mask.sum() > 0:
                 
                node_edge_features = edge_embed[mask]   
                pooled = torch.max(node_edge_features, dim=0)[0]   
            else:
                 
                pooled = torch.zeros(self.hidden_dim, device=x_embed.device)
            edge_features_per_node.append(pooled)

         
        edge_pooled = torch.stack(edge_features_per_node, dim=0)   

         
        enhanced_x = torch.cat([x_embed, edge_pooled], dim=1)   

        return enhanced_x, edge_embed

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x1 = self.linear1(x)

         
        edge_embed = self.edge_encoder(edge_attr)   
        edge_embed1 = self.MLPe(edge_attr)   

         
        x = self.MLPv(x)   
        x, _ = self.aggregate_nodes_edges(x, edge_index, edge_embed1)   

        x = self.conv1(x, edge_index, edge_embed)   
        x = x + x1
        x = F.leaky_relu(x)
        x = self.bn1(x)
        x2 = self.linear2(x)
        x = F.dropout(x, p=self.dropout_p, training=self.training)   

        x = self.conv2(x, edge_index)   
         
        x = x + x2
        x = F.leaky_relu(x)
        x = self.bn2(x)
        x3 = self.linear3(x)

        x = self.conv3(x, edge_index)   
         
        x = x + x3   
        x = F.tanh(x)
        x = self.bn3(x)   

        if self.enable_mlp:
            x = self.MLP(x)   

        return x

