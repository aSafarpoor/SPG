
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, Parameter
from torch import FloatTensor
from torch_geometric.nn import (
    GCNConv, GATConv, SAGEConv, APPNP,
    ChebConv, SGConv, GPSConv,
    JumpingKnowledge, MessagePassing
)
try:
    from torch_geometric.nn import GCN2Conv
except Exception:
    GCN2Conv = None

try:
    from torch_geometric.nn import LINKX as PyGLinkX
except Exception:
    PyGLinkX = None

from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import degree


def _as_data(x=None, edge_index=None, data=None):
    if data is not None:
        return data
    if x is None or edge_index is None:
        raise ValueError("Provide either data, or x and edge_index.")
    return SimpleNamespace(x=x, edge_index=edge_index)


# ======================================================
# Others
# ======================================================

class GCNBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GCNConv(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class GATBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([GATConv(in_channels, hidden_channels, heads=1, concat=False)])
        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=1, concat=False))
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class SAGEBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2, aggr='mean'):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([SAGEConv(in_channels, hidden_channels, aggr=aggr)])
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class APPNPBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2, K=10, alpha=0.5):
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList([nn.Linear(in_channels, hidden_channels)])
        for _ in range(num_layers - 1):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
        self.prop = APPNP(K, alpha)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        for lin in self.lins:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(lin(x))
        x = self.prop(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class ChebNetBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2, K=2):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList([ChebConv(in_channels, hidden_channels, K)])
        for _ in range(num_layers - 1):
            self.convs.append(ChebConv(hidden_channels, hidden_channels, K))
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        for conv in self.convs:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class SGCBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2, K=2):
        super().__init__()
        self.dropout = dropout
        self.conv = SGConv(in_channels, hidden_channels, K=K)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        x = self.conv(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class GPSFeature(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()

        self.dropout = dropout
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.convs = nn.ModuleList([
            GPSConv(
                channels=hidden_channels,
                conv=GCNConv(hidden_channels, hidden_channels),
                heads=1,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, edge_index):

        x = self.input_proj(x)

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x
        
class GPSBaseline(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2):
        super().__init__()

        self.encoder = GPSFeature(in_channels, hidden_channels, num_layers, dropout)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        h = self.encoder(data.x, data.edge_index)
        return self.classifier(h)

# ======================================================
# Models adapted from Other-From-Hero.py:
# ======================================================

def eidx_to_sp(n: int, edge_index: torch.Tensor, device=None) -> torch.sparse.Tensor:
    values = torch.ones(edge_index.size(1), dtype=torch.float32, device=edge_index.device)
    coo = torch.sparse_coo_tensor(indices=edge_index, values=values, size=[n, n])
    if device is None:
        device = edge_index.device
    return coo.coalesce().to(device)


class H2GCNCore(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, k: int = 2, dropout: float = 0.5, use_relu: bool = True):
        super().__init__()
        self.dropout = dropout
        self.k = k
        self.act = F.relu if use_relu else (lambda x: x)
        self.w_embed = nn.Parameter(torch.zeros(size=(in_dim, hidden_dim)), requires_grad=True)
        self.w_classify = nn.Parameter(torch.zeros(size=((2 ** (self.k + 1) - 1) * hidden_dim, hidden_dim)), requires_grad=True)
        self.initialized = False
        self.a1 = None
        self.a2 = None
        self.reset_params()

    def reset_params(self):
        nn.init.xavier_uniform_(self.w_embed)
        nn.init.xavier_uniform_(self.w_classify)

    @staticmethod
    def _indicator(sp_tensor: torch.sparse.Tensor) -> torch.sparse.Tensor:
        csp = sp_tensor.coalesce()
        return torch.sparse_coo_tensor(
            indices=csp.indices(),
            values=torch.where(csp.values() > 0, torch.ones_like(csp.values()), torch.zeros_like(csp.values())),
            size=csp.size(),
            dtype=torch.float32,
            device=csp.device,
        ).coalesce()

    @staticmethod
    def _spspmm(sp1: torch.sparse.Tensor, sp2: torch.sparse.Tensor) -> torch.sparse.Tensor:
        return torch.sparse.mm(sp1, sp2).coalesce()

    @classmethod
    def _adj_norm(cls, adj: torch.sparse.Tensor) -> torch.sparse.Tensor:
        n = adj.size(0)
        deg = torch.sparse.sum(adj, dim=1).to_dense()
        d_diag = torch.pow(deg, -0.5)
        d_diag = torch.where(torch.isinf(d_diag), torch.zeros_like(d_diag), d_diag)
        idx = torch.arange(n, device=adj.device)
        d_tiled = torch.sparse_coo_tensor(
            indices=torch.stack([idx, idx]),
            values=d_diag,
            size=(n, n),
            dtype=torch.float32,
            device=adj.device,
        ).coalesce()
        return cls._spspmm(cls._spspmm(d_tiled, adj), d_tiled)

    def _prepare_prop(self, adj):
        n = adj.size(0)
        device = adj.device
        self.initialized = True
        idx = torch.arange(n, device=device)
        sp_eye = torch.sparse_coo_tensor(
            indices=torch.stack([idx, idx]),
            values=torch.ones(n, device=device),
            size=(n, n),
            dtype=torch.float32,
            device=device,
        ).coalesce()
        a1 = self._indicator(adj - sp_eye)
        a2 = self._indicator(self._spspmm(adj, adj) - adj - sp_eye)
        self.a1 = self._adj_norm(a1)
        self.a2 = self._adj_norm(a2)

    def forward(self, x, edge_index) -> FloatTensor:
        n = x.size(0)
        adj = eidx_to_sp(n, edge_index, device=x.device)
        if not self.initialized or self.a1 is None or self.a1.device != x.device:
            self._prepare_prop(adj)
        rs = [self.act(torch.mm(x, self.w_embed))]
        for _ in range(self.k):
            r_last = rs[-1]
            r1 = torch.sparse.mm(self.a1, r_last)
            r2 = torch.sparse.mm(self.a2, r_last)
            rs.append(self.act(torch.cat([r1, r2], dim=1)))
        r_final = torch.cat(rs, dim=1)
        r_final = F.dropout(r_final, self.dropout, training=self.training)
        return torch.mm(r_final, self.w_classify)


class H2GCNModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, k=2, dropout=0.5):
        super().__init__()
        self.encoder = H2GCNCore(in_channels, hidden_channels, k=k, dropout=dropout)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        h = self.encoder(data.x, data.edge_index)
        return self.classifier(h)


class FALayer(MessagePassing):
    def __init__(self, data, num_hidden, dropout):
        super().__init__(aggr='add')
        self.edge_index = data.edge_index
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(2 * num_hidden, 1)
        self.row, self.col = self.edge_index
        num_nodes = data.num_nodes if hasattr(data, "num_nodes") else data.x.size(0)
        self.norm_degree = degree(self.row, num_nodes=num_nodes).clamp(min=1)
        self.norm_degree = torch.pow(self.norm_degree, -0.5)
        nn.init.xavier_normal_(self.gate.weight, gain=1.414)

    def forward(self, h):
        row, col = self.row.to(h.device), self.col.to(h.device)
        norm_degree = self.norm_degree.to(h.device)
        h2 = torch.cat([h[row], h[col]], dim=1)
        g = torch.tanh(self.gate(h2)).squeeze(-1)
        norm = g * norm_degree[row] * norm_degree[col]
        norm = self.dropout(norm)
        return self.propagate(self.edge_index.to(h.device), size=(h.size(0), h.size(0)), x=h, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def update(self, aggr_out):
        return aggr_out


class FAGCNCore(nn.Module):
    def __init__(self, data, num_features, num_hidden, dropout=0.2, eps=0.3, layer_num=2):
        super().__init__()
        self.eps = eps
        self.layer_num = layer_num
        self.dropout = dropout
        self.layers = nn.ModuleList([FALayer(data, num_hidden, dropout) for _ in range(layer_num)])
        self.t1 = nn.Linear(num_features, num_hidden)
        self.reset_params()

    def reset_params(self):
        nn.init.xavier_normal_(self.t1.weight, gain=1.414)
        if self.t1.bias is not None:
            nn.init.zeros_(self.t1.bias)

    def forward(self, data):
        h = data.x
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = torch.relu(self.t1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        raw = h
        for i in range(self.layer_num):
            h = self.layers[i](h)
            h = self.eps * raw + h
        return h


class FAGCNModel(nn.Module):
    def __init__(self, data, in_channels, hidden_channels, out_channels, dropout=0.2, eps=0.3, layer_num=2):
        super().__init__()
        self.encoder = FAGCNCore(data, in_channels, hidden_channels, dropout=dropout, eps=eps, layer_num=layer_num)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        h = self.encoder(data)
        return self.classifier(h)


class GCNJKNetModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.one_step = APPNP(K=1, alpha=0)
        self.dropout = dropout
        self.jk = JumpingKnowledge(mode='lstm', channels=hidden_channels, num_layers=2)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        x1 = F.relu(self.conv1(x, edge_index))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = F.relu(self.conv2(x1, edge_index))
        x2 = F.dropout(x2, p=self.dropout, training=self.training)
        h = self.jk([x1, x2])
        h = self.one_step(h, edge_index)
        return self.classifier(h)





class GPRProp(MessagePassing):
    def __init__(self, K, alpha, Init, Gamma=None, **kwargs):
        super().__init__(aggr='add', **kwargs)
        self.K = K
        self.Init = Init
        self.alpha = alpha

        assert Init in ['SGC', 'PPR', 'NPPR', 'Random', 'WS']
        if Init == 'SGC':
            TEMP = np.zeros(K + 1)
            TEMP[int(alpha)] = 1.0
        elif Init == 'PPR':
            TEMP = alpha * (1 - alpha) ** np.arange(K + 1)
            TEMP[-1] = (1 - alpha) ** K
        elif Init == 'NPPR':
            TEMP = (alpha) ** np.arange(K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        elif Init == 'Random':
            bound = np.sqrt(3 / (K + 1))
            TEMP = np.random.uniform(-bound, bound, K + 1)
            TEMP = TEMP / np.sum(np.abs(TEMP))
        else:
            TEMP = Gamma

        self.temp = Parameter(torch.tensor(TEMP, dtype=torch.float32))

    def reset_parameters(self):
        torch.nn.init.zeros_(self.temp)
        for k in range(self.K + 1):
            self.temp.data[k] = self.alpha * (1 - self.alpha) ** k
        self.temp.data[-1] = (1 - self.alpha) ** self.K

    def forward(self, x, edge_index, edge_weight=None):
        edge_index, norm = gcn_norm(edge_index, edge_weight, num_nodes=x.size(0), dtype=x.dtype)
        hidden = x * (self.temp[0])
        for k in range(self.K):
            x = self.propagate(edge_index, x=x, norm=norm)
            gamma = self.temp[k + 1]
            hidden = hidden + gamma * x
        return hidden

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class GPRGNNModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, K=10, alpha=0.1, dprate=0.5, Init='Random', Gamma=None, dropout=0.2):
        super().__init__()
        self.lin1 = Linear(in_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, hidden_channels)
        self.prop1 = GPRProp(K, alpha, Init, Gamma)
        self.classifier = Linear(hidden_channels, out_channels)
        self.dprate = dprate
        self.dropout = dropout

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        if self.dprate != 0.0:
            x = F.dropout(x, p=self.dprate, training=self.training)
        x = self.prop1(x, edge_index)
        return self.classifier(x)



def _normalized_dense_adj(edge_index: torch.Tensor, num_nodes: int, device=None) -> torch.Tensor:
    if device is None:
        device = edge_index.device
    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
    adj[edge_index[0], edge_index[1]] = 1.0
    adj = torch.maximum(adj, adj.t())
    adj.fill_diagonal_(1.0)
    deg = adj.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    d = torch.diag(deg_inv_sqrt)
    return d @ adj @ d


def _build_hop_features(x: torch.Tensor, edge_index: torch.Tensor, hops: int) -> torch.Tensor:
    num_nodes = x.size(0)
    adj = _normalized_dense_adj(edge_index, num_nodes, x.device)
    seq = [x]
    cur = x
    for _ in range(hops):
        cur = adj @ cur
        seq.append(cur)
    return torch.stack(seq, dim=1)

class GCNIIModel(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        alpha=0.1,
        theta=0.5,
        dropout=0.5,
    ):
        super().__init__()
        self.dropout = dropout
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GCN2Conv(hidden_dim, alpha=alpha, theta=theta, layer=i + 1)
            for i in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p=self.dropout, training=self.training)
        x0 = x = F.relu(self.input_proj(x))
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = F.relu(conv(x, x0, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.output_proj(x)
        return x

class LINKXModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.num_nodes = num_nodes
        if PyGLinkX is not None:
            self.model = PyGLinkX(
                num_nodes=num_nodes,
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                num_layers=num_layers,
                dropout=[dropout] * num_layers   # ? correct
            )
            self.use_pyg = True
        else:
            self.use_pyg = False
            self.node_emb = nn.Embedding(num_nodes, hidden_channels)
            self.x_lin = Linear(in_channels, hidden_channels)
            self.edge_lin = Linear(num_nodes, hidden_channels)
            self.fuse = nn.Sequential(
                Linear(2 * hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                Linear(hidden_channels, out_channels),
            )

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        if self.use_pyg:
            return self.model(x, edge_index)
        num_nodes = x.size(0)
        adj = torch.zeros((num_nodes, self.num_nodes), dtype=x.dtype, device=x.device)
        adj[edge_index[0], edge_index[1]] = 1.0
        adj = torch.maximum(adj, adj.t())
        node_ids = torch.arange(num_nodes, device=x.device)
        h_x = self.x_lin(x)
        h_a = self.edge_lin(adj) + self.node_emb(node_ids)
        h = torch.cat([h_x, h_a], dim=-1)
        return self.fuse(F.dropout(h, p=self.dropout, training=self.training))


class TFEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2, hp_hops=2, lp_hops=2, combine='sum'):
        super().__init__()
        self.dropout = dropout
        self.num_layers = num_layers
        self.hp_hops = hp_hops
        self.lp_hops = lp_hops
        self.combine = combine
        self.hp_coeff = nn.Parameter(torch.full((hp_hops + 1,), 0.5, dtype=torch.float32))
        self.lp_coeff = nn.Parameter(torch.full((lp_hops + 1,), 0.5, dtype=torch.float32))
        if combine in ['sum', 'con']:
            self.ense = nn.Parameter(torch.ones(2, dtype=torch.float32))
        layers = []
        input_dim = 2 * in_channels if combine == 'con' else in_channels
        dims = [input_dim] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.layers = nn.ModuleList([Linear(dims[i], dims[i + 1], bias=False) for i in range(len(dims) - 1)])

    def _mix_prop(self, adj, x, coeff):
        out = coeff[0] * x
        cur = x
        for k in range(1, len(coeff)):
            cur = adj @ cur
            out = out + coeff[k] * cur
        return out

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        adj_lp = _normalized_dense_adj(edge_index, x.size(0), x.device)
        eye = torch.eye(x.size(0), device=x.device, dtype=adj_lp.dtype)
        adj_hp = eye - adj_lp
        x = F.dropout(x, p=self.dropout, training=self.training)
        h_hp = self._mix_prop(adj_hp, x, self.hp_coeff)
        h_lp = self._mix_prop(adj_lp, x, self.lp_coeff)
        if self.combine == 'sum':
            h = self.ense[0] * h_lp + self.ense[1] * h_hp
        elif self.combine == 'con':
            h = torch.cat([self.ense[0] * h_lp, self.ense[1] * h_hp], dim=-1)
        elif self.combine == 'lp':
            h = h_lp
        else:
            h = h_hp
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class NAGphormerModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, hops=7, num_layers=2, dropout=0.2, num_heads=4):
        super().__init__()
        self.hops = hops
        self.dropout = dropout
        self.input_proj = Linear(in_channels, hidden_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_channels,
            nhead=num_heads,
            dim_feedforward=2 * hidden_channels,
            dropout=dropout,
            batch_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_lin = Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        seq = _build_hop_features(x, edge_index, self.hops)
        seq = self.input_proj(seq)
        seq = F.dropout(seq, p=self.dropout, training=self.training)
        h = self.encoder(seq)
        h = h.mean(dim=1)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.output_lin(h)


class G2GModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.local_convs = nn.ModuleList()
        self.local_convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 1):
            self.local_convs.append(GCNConv(hidden_channels, hidden_channels))
        self.global_lin = Linear(in_channels, hidden_channels)
        self.gate = Linear(2 * hidden_channels, hidden_channels)
        self.output_lin = Linear(hidden_channels, out_channels)

    def forward(self, x=None, edge_index=None, data=None):
        data = _as_data(x, edge_index, data)
        x, edge_index = data.x, data.edge_index
        h_local = x
        for conv in self.local_convs:
            h_local = F.relu(conv(h_local, edge_index))
            h_local = F.dropout(h_local, p=self.dropout, training=self.training)
        h_global = F.relu(self.global_lin(x.mean(dim=0, keepdim=True))).repeat(x.size(0), 1)
        h = torch.cat([h_local, h_global], dim=-1)
        h = F.relu(self.gate(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.output_lin(h)


def get_model_registry():
    return {
        "GCN": GCNBaseline,
        "GAT": GATBaseline,
        "SAGE": SAGEBaseline,
        "APPNP": APPNPBaseline,
        "ChebNet": ChebNetBaseline,
        "SGC": SGCBaseline,
        "H2GCN": H2GCNModel,
        "FAGCN": FAGCNModel,
        "GCNJKNet": GCNJKNetModel,
        "GPRGNN": GPRGNNModel,
        "GCNII": GCNIIModel,
        "LINKX": LINKXModel,
        "TFE": TFEModel,
        "NAGphormer": NAGphormerModel,
        "G2G": G2GModel,
        "GPS": GPSBaseline,
    }
