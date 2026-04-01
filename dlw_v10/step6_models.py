# -*- coding: utf-8 -*-
# step6_models
#
# 变更点（模型侧参数化）：
# 1) 模型 forward 输出从 log_softmax 改为 logits（loss 在 trainer 里统一处理，便于切换 CE / Focal / label_smoothing）
# 2) residual 不再只由 enh_* 隐式决定：build_model 支持 args.residual (None/True/False) 覆盖
# 3) 兼容旧行为：如果 args.residual is None，则 gcn/gat 默认 False，enh_* 默认 True

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class GCNNet(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5, residual=False):
        super().__init__()
        assert num_layers >= 2
        self.residual = bool(residual)
        self.dropout = float(dropout)

        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, out_dim))

        if self.residual:
            self.res_proj = torch.nn.Linear(in_dim, out_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        ew = getattr(data, "edge_weight", None)
        x0 = x

        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_weight=ew)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        logits = self.convs[-1](x, edge_index, edge_weight=ew)
        if self.residual:
            logits = logits + self.res_proj(x0)
        return logits


class GATNet(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=4, num_layers=2, dropout=0.5, residual=False):
        super().__init__()
        assert num_layers >= 2
        self.residual = bool(residual)
        self.dropout = float(dropout)

        self.convs = torch.nn.ModuleList()

        # 若图里存在 edge_weight，则把 edge_weight 作为 edge_attr 送入注意力。
        self.use_edge_attr = True
        try:
            _ = GATConv(in_dim, hidden_dim, heads=heads, concat=True, dropout=dropout, edge_dim=1)
        except TypeError:
            self.use_edge_attr = False

        def _make_gat(in_c, out_c, *, heads_, concat_):
            if self.use_edge_attr:
                return GATConv(in_c, out_c, heads=heads_, concat=concat_, dropout=dropout, edge_dim=1)
            return GATConv(in_c, out_c, heads=heads_, concat=concat_, dropout=dropout)

        self.convs.append(_make_gat(in_dim, hidden_dim, heads_=heads, concat_=True))
        for _ in range(num_layers - 2):
            self.convs.append(_make_gat(hidden_dim * heads, hidden_dim, heads_=heads, concat_=True))
        self.convs.append(_make_gat(hidden_dim * heads, out_dim, heads_=1, concat_=False))

        if self.residual:
            self.res_proj = torch.nn.Linear(in_dim, out_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x0 = x

        edge_attr = None
        if self.use_edge_attr:
            ew = getattr(data, "edge_weight", None)
            if ew is not None:
                edge_attr = ew.view(-1, 1)

        for conv in self.convs[:-1]:
            if self.use_edge_attr:
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if self.use_edge_attr:
            logits = self.convs[-1](x, edge_index, edge_attr=edge_attr)
        else:
            logits = self.convs[-1](x, edge_index)

        if self.residual:
            logits = logits + self.res_proj(x0)
        return logits


def _resolve_residual(model_name: str, residual_arg):
    """
    residual_arg:
      - None: follow legacy default (enh_* => True, others => False)
      - True/False: explicit override
    """
    if residual_arg is None:
        return model_name in ("enh_gcn", "enh_gat")
    return bool(residual_arg)


def build_model(model_name, in_dim, num_classes, args):
    residual = _resolve_residual(model_name, getattr(args, "residual", None))

    if model_name in ("gcn", "enh_gcn"):
        return GCNNet(
            in_dim=in_dim,
            hidden_dim=args.hidden_dim,
            out_dim=num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout,
            residual=residual,
        )

    if model_name in ("gat", "enh_gat"):
        return GATNet(
            in_dim=in_dim,
            hidden_dim=args.hidden_dim,
            out_dim=num_classes,
            heads=args.heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
            residual=residual,
        )

    raise ValueError(f"Unknown model: {model_name}")
