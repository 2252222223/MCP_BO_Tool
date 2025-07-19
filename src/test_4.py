import torch

t = torch.tensor([[[ 1.2511,  1.7850],
                   [-0.4716, -0.7190]]], dtype=torch.float64)

# 对第1维（即每个 row）取负
# t_neg = torch.neg(t)
# print(t_neg)

# 对第2维的第1列（即索引为1的列）取负
t_neg_col = t.clone()
t_neg_col[:, :, 1] = -t_neg_col[:, :, 1]

print(t_neg_col)