import pandas as pd

# 1. 读取数据分割文件
df = pd.read_csv("./data/CheXpert-v1.0-small/data_split.csv")

# 2. 仅筛选出训练集（split == 'train'）
train_df = df[df['split'] == 'train'].copy()

# 3. 自动识别病理特征列（排除非疾病的元数据列）
metadata_cols = [
    'Unnamed: 0',
    'Path',
    'Sex',
    'Age',
    'Frontal/Lateral',
    'AP/PA',
    'Local_Path',
    'patient_id',
    'split',
    'subset',
]
disease_cols = [c for c in df.columns if c not in metadata_cols]

# 4. 统计每个类别的正负样本比例
ratio_results = []

for col in disease_cols:
    # 按照标准的 U-Zeros 策略处理：
    # 将 NaN 和 -1 视为 0（即非正样本/负样本范畴）
    s = train_df[col].fillna(0)
    s = s.apply(lambda x: 0 if x == -1.0 else x)

    pos_count = (s == 1.0).sum()
    neg_count = (s == 0.0).sum()

    # 计算正负比例 (Pos / Neg)
    # 加上 1e-8 防止分母为 0
    ratio = pos_count / (neg_count + 1e-8)

    ratio_results.append(
        {
            'Disease': col,
            'Positive_Count': int(pos_count),
            'Negative_Count': int(neg_count),
            'Pos_Neg_Ratio': round(float(ratio), 4),
        }
    )

# 5. 转换为 DataFrame 并打印输出
ratio_df = pd.DataFrame(ratio_results)
print(ratio_df.to_string(index=False))