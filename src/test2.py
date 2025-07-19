import numpy as np

def standardize(data, mu=None, std=None):
    if mu is None or std is None:
        mu = np.mean(data, axis=0)
        std = np.std(data, axis=0)
    data_standardized = (data - mu) / std
    return data_standardized, mu, std

def unstandardize(data_standardized, mu, std):
    return data_standardized * std - mu

# 1. 生成一组测试数据
np.random.seed(0)
original_data = np.random.uniform(low=10, high=100, size=(5, 3))  # 5个样本，3个维度
print("原始数据：\n", original_data)

# 2. 标准化
data_scaled, mu, std = standardize(original_data)
print("\n标准化后的数据：\n", data_scaled)

# 3. 取负
data_scaled_neg = -data_scaled
print("\n标准化后取负：\n", data_scaled_neg)

# 4. 反标准化
data_neg_unscaled = unstandardize(data_scaled_neg, mu, std)
print("\n反标准化后的负值数据：\n", data_neg_unscaled)

# 5. 直接对原始数据取负（用于比较）
original_data_neg = -original_data
print("\n原始数据直接取负：\n", original_data_neg)

# 6. 比较两者是否一致
tolerance = 1e-6
is_equal = np.allclose(data_neg_unscaled, original_data_neg, atol=tolerance)
print("\n反标准化后的负值是否等于原始数据取负？", is_equal)