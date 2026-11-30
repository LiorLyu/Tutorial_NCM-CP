#!/usr/bin/env python3
"""
从 N 型 IV CSV 训练 DC 紧凑模型（GAAFET / nanosheet）。

工艺组合记为
  p_k = [L_g, T_ox, N_ch, N_sd, T_ns, W_ns, M_ns]，
覆盖影响器件电学特性的主要几何与工艺变量（门长、等效氧化层厚度、
沟道/衬底掺杂、源漏掺杂、nanosheet 厚度/宽度、片数）。
"""

import os
import random
import warnings

import numpy as np
# 依赖见同目录 requirements.txt（numpy==1.26.4）
_NUMPY_REQ = (1, 26)
_np_ver = tuple(int(x) for x in np.__version__.split('.')[:2])
if _np_ver[:2] != _NUMPY_REQ:
    raise ImportError(
        f"需要 numpy==1.26.x，当前为 {np.__version__}。"
        f"请执行: pip install -r {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'requirements.txt')}"
    )

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error
from tqdm import tqdm

warnings.filterwarnings('ignore')

# 几何/工艺特征：与 n_iv.csv 表头一致，对应 DTCO 工艺向量 p_k 各分量
#   CSV 列              符号          物理含义
#   l                   L_g           gate length（门长）
#   eot                 T_ox          equivalent oxide thickness（等效氧化层厚度）
#   nbody → log_nbody_div10 = ln(N_ch)/10
#                       N_ch          channel/body doping（沟道/衬底掺杂）
#   nsd   → log_nsd_div10   = ln(N_sd)/10
#                       N_sd          source/drain active doping（源漏掺杂）
#   tns                 T_ns          nanosheet thickness（片厚）
#   wns                 W_ns          nanosheet width（片宽）
#   nns                 M_ns          number of nanosheets（片数）
# 网络输入使用已变换的 log_* 列，不宜直接使用原始 nbody/nsd，因为数量级相差过大会导致训练效果差。
GEOM_FEATURES = [
    'l', 'nns', 'eot', 'tns', 'wns',
    'log_nbody_div10', 'log_nsd_div10',
]
BIAS_FEATURES = ['vg', 'vd', 'vs', 'vb']  # 端偏置（非 p_k 工艺参数）
INPUT_FEATURES = GEOM_FEATURES + BIAS_FEATURES
# 目标：y=ln(Id/Vds)，以及 CSV 中已给出的 gm、gds
TARGET_COLUMNS = ['y', 'gm', 'gds']

DC_IV_MAX_EPOCHS = 200
DC_IV_EARLY_STOP_PATIENCE = 30
DC_IV_EARLY_STOP_MIN_EPOCHS = 10
DC_IV_EARLY_STOP_MIN_DELTA = 0.0
DC_IV_LR = 0.0025
DC_IV_W_GM = 0.5
DC_IV_W_GDS = 0.5


def calculate_mape(y_true, y_pred):
    """计算 MAPE（%）：mean(|y_true - y_pred| / |y_true|) * 100。"""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs((y_true - y_pred) / np.abs(y_true))) * 100)


def set_random_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


set_random_seeds(42)


class MLP_EDA(nn.Module):
    """
    MLP_EDA：input(11) = 7 几何 + 4 偏置 → 16 → 32 → 8 → output(3) [y, gm, gds]
    激活: GELU；初始化: Kaiming uniform
    """
    def __init__(self, input_size=11, output_size=3):
        super(MLP_EDA, self).__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.fc2 = nn.Linear(16, 32)
        self.fc3 = nn.Linear(32, 8)
        self.fc4 = nn.Linear(8, output_size)
        self.activation = nn.GELU()
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.activation(self.fc3(x))
        return self.fc4(x)


class WeightedRMSLoss(nn.Module):
    """对 y/gm/gds 三路计算加权 RMSE 之和。"""
    def __init__(self, weight_id=1.0, weight_gm=0.5, weight_gds=0.5, eps=1e-8):
        super(WeightedRMSLoss, self).__init__()
        self.weight_id = weight_id
        self.weight_gm = weight_gm
        self.weight_gds = weight_gds
        self.eps = eps

    def forward(self, pred, target):
        L_id = self.weight_id * torch.sqrt(torch.mean((pred[:, 0:1] - target[:, 0:1]) ** 2) + self.eps)
        L_gm = self.weight_gm * torch.sqrt(torch.mean((pred[:, 1:2] - target[:, 1:2]) ** 2) + self.eps)
        L_gds = self.weight_gds * torch.sqrt(torch.mean((pred[:, 2:3] - target[:, 2:3]) ** 2) + self.eps)
        return L_id + L_gm + L_gds, L_id, L_gm, L_gds


def load_dc_data(csv_path):
    """加载 IV CSV：直接使用表头列名，要求已含 y/gm/gds。"""
    print(f"\n加载DC数据集: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  原始数据: {len(df)} 行")

    required_cols = list(INPUT_FEATURES) + TARGET_COLUMNS + ['id', 'vgs', 'vds']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少列: {missing}；需要与表头一致: {required_cols}")

    critical_cols = required_cols
    mask = pd.Series(True, index=df.index)
    for col in critical_cols:
        mask &= df[col].notna() & np.isfinite(df[col])
    df = df.loc[mask].copy().reset_index(drop=True)
    print(f"  过滤NaN/inf后: {len(df)} 行")

    def _make_node_key_row(row):
        parts = []
        for col in GEOM_FEATURES:
            v = float(row[col])
            parts.append(f"nns_{v:.0f}" if col == 'nns' else f"{col}_{v:.6e}")
        parts.append(f"vds_{float(row['vds']):.6e}")
        return '_'.join(parts)

    df['node_key'] = df.apply(_make_node_key_row, axis=1)
    n_unique = int(df['node_key'].nunique())
    print(f"  唯一device数量: {n_unique}")
    print(f"  每个device平均点数: {len(df) / max(n_unique, 1):.1f}")
    print(f"  几何组数: {df.groupby(list(GEOM_FEATURES), observed=True).ngroups}")

    X = df[INPUT_FEATURES].values.astype(np.float32)
    y = df[TARGET_COLUMNS].values.astype(np.float32)
    node_keys = df['node_key'].values

    print(f"  有效数据: X={X.shape}, y={y.shape}")
    print(f"  y 范围: [{y[:, 0].min():.6e}, {y[:, 0].max():.6e}]")
    print(f"  gm范围: [{y[:, 1].min():.6e}, {y[:, 1].max():.6e}] S")
    print(f"  gds范围: [{y[:, 2].min():.6e}, {y[:, 2].max():.6e}] S")
    return X, y, node_keys, df


def train_dc_model(csv_path, output_dir, num_epochs=DC_IV_MAX_EPOCHS):
    """训练 N 型 DC 模型（验证集 loss 早停，恢复 best checkpoint）。"""
    print(f"\n{'=' * 60}")
    print("训练DC模型 (N-型)")
    print(f"{'=' * 60}")

    X, y, node_keys, df_data = load_dc_data(csv_path)
    indices = np.arange(len(X))
    n_geom = int(df_data.groupby(list(GEOM_FEATURES), observed=True).ngroups)

    # 单几何：逐点随机划分；多几何：按 node_key 分组，避免同器件泄露
    if n_geom <= 1:
        print(f"\n数据划分（逐点随机；n_geom={n_geom}）...")
        indices_temp, indices_test = train_test_split(indices, test_size=0.1, random_state=42)
        indices_train, indices_val = train_test_split(indices_temp, test_size=1.0 / 9.0, random_state=42)
    else:
        print("\n数据划分（按node_key分组）...")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        indices_temp, indices_test = next(gss.split(indices, groups=node_keys))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
        indices_train, indices_val = next(gss_val.split(indices_temp, groups=node_keys[indices_temp]))
        indices_train = indices_temp[indices_train]
        indices_val = indices_temp[indices_val]

    X_train, X_val, X_test = X[indices_train], X[indices_val], X[indices_test]
    y_train, y_val, y_test = y[indices_train], y[indices_val], y[indices_test]
    print(f"训练集: {len(X_train)} 点")
    print(f"验证集: {len(X_val)} 点")
    print(f"测试集: {len(X_test)} 点")

    scaler_X = StandardScaler()
    scaler_y_id = StandardScaler()
    scaler_y_gm = StandardScaler()
    scaler_y_gds = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = np.hstack([
        scaler_y_id.fit_transform(y_train[:, 0:1]),
        scaler_y_gm.fit_transform(y_train[:, 1:2]),
        scaler_y_gds.fit_transform(y_train[:, 2:3]),
    ])
    y_val_scaled = np.hstack([
        scaler_y_id.transform(y_val[:, 0:1]),
        scaler_y_gm.transform(y_val[:, 1:2]),
        scaler_y_gds.transform(y_val[:, 2:3]),
    ])
    y_test_scaled = np.hstack([
        scaler_y_id.transform(y_test[:, 0:1]),
        scaler_y_gm.transform(y_test[:, 1:2]),
        scaler_y_gds.transform(y_test[:, 2:3]),
    ])

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train_scaled)),
        batch_size=min(256, len(X_train)),
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val_scaled)),
        batch_size=min(256, max(len(X_val), 1)),
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test_scaled), torch.FloatTensor(y_test_scaled)),
        batch_size=min(256, max(len(X_test), 1)),
        shuffle=False,
    )

    model = MLP_EDA(input_size=X_train.shape[1], output_size=3).to(device)
    criterion = WeightedRMSLoss(weight_id=1.0, weight_gm=DC_IV_W_GM, weight_gds=DC_IV_W_GDS)
    optimizer = optim.Adam(model.parameters(), lr=DC_IV_LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30, min_lr=1e-6
    )

    patience = DC_IV_EARLY_STOP_PATIENCE
    min_epochs = DC_IV_EARLY_STOP_MIN_EPOCHS
    min_delta = DC_IV_EARLY_STOP_MIN_DELTA
    print(
        f"IV(DC) 超参: lr={DC_IV_LR:g}, w_gm={DC_IV_W_GM:g}, w_gds={DC_IV_W_GDS:g}"
    )
    print(
        f"IV(DC) 早停: patience={patience}, min_epochs={min_epochs}, "
        f"min_delta={min_delta:g}, max_epochs={num_epochs}"
    )

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    best_epoch = 0
    stopped_epoch = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss_epoch = 0.0
        for batch_X, batch_y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss, _, _, _ = criterion(model(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_epoch += loss.item()
        train_loss_epoch /= max(len(train_loader), 1)

        model.eval()
        val_loss_epoch = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                loss, _, _, _ = criterion(model(batch_X), batch_y)
                val_loss_epoch += loss.item()
        val_loss_epoch /= max(len(val_loader), 1)

        scheduler.step(val_loss_epoch)
        current_lr = optimizer.param_groups[0]['lr']
        stopped_epoch = epoch + 1

        if val_loss_epoch < (best_val_loss - min_delta):
            best_val_loss = val_loss_epoch
            best_epoch = epoch + 1
            patience_counter = 0
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch + 1:3d}/{num_epochs}: Train Loss={train_loss_epoch:.6f}, "
            f"Val Loss={val_loss_epoch:.6f}, Best Val={best_val_loss:.6f} @ ep{best_epoch}, "
            f"no_improve={patience_counter}/{patience}, LR={current_lr:.6e}"
        )

        if (epoch + 1) >= min_epochs and patience_counter >= patience:
            print(
                f"Early stopping at epoch {epoch + 1} "
                f"(best val loss={best_val_loss:.6f} at epoch {best_epoch})"
            )
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model.eval()
    y_test_pred_scaled_list = []
    y_test_true_scaled_list = []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            y_pred_scaled = model(batch_X.to(device))
            y_test_pred_scaled_list.append(y_pred_scaled.cpu().numpy())
            y_test_true_scaled_list.append(batch_y.numpy())

    y_test_pred_scaled = np.vstack(y_test_pred_scaled_list)
    y_test_true_scaled = np.vstack(y_test_true_scaled_list)

    y_test_pred_y = scaler_y_id.inverse_transform(y_test_pred_scaled[:, 0:1])
    y_test_true_y = scaler_y_id.inverse_transform(y_test_true_scaled[:, 0:1])
    y_test_pred_gm = scaler_y_gm.inverse_transform(y_test_pred_scaled[:, 1:2])
    y_test_true_gm = scaler_y_gm.inverse_transform(y_test_true_scaled[:, 1:2])
    y_test_pred_gds = scaler_y_gds.inverse_transform(y_test_pred_scaled[:, 2:3])
    y_test_true_gds = scaler_y_gds.inverse_transform(y_test_true_scaled[:, 2:3])

    r2_y = r2_score(y_test_true_y, y_test_pred_y)
    mae_y = mean_absolute_error(y_test_true_y, y_test_pred_y)
    mape_y = calculate_mape(y_test_true_y, y_test_pred_y)
    r2_gm = r2_score(y_test_true_gm, y_test_pred_gm)
    mae_gm = mean_absolute_error(y_test_true_gm, y_test_pred_gm)
    r2_gds = r2_score(y_test_true_gds, y_test_pred_gds)
    mae_gds = mean_absolute_error(y_test_true_gds, y_test_pred_gds)

    print(f"\n{'=' * 60}")
    print("测试集指标 (DC模型 - N-型):")
    print(f"{'=' * 60}")
    print(f"y R²:   {r2_y:.6f}")
    print(f"gm R²:  {r2_gm:.6f}")
    print(f"gds R²: {r2_gds:.6f}")
    print(f"{'=' * 60}")

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "DC_model_n_type.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_X': scaler_X,
        'scaler_y_id': scaler_y_id,
        'scaler_y_gm': scaler_y_gm,
        'scaler_y_gds': scaler_y_gds,
        'input_features': list(INPUT_FEATURES),
        'target_columns': list(TARGET_COLUMNS),
        'early_stop': {
            'best_epoch': int(best_epoch),
            'best_val_loss': float(best_val_loss),
            'patience': int(patience),
            'min_epochs': int(min_epochs),
            'min_delta': float(min_delta),
            'stopped_epoch': int(stopped_epoch),
        },
        'test_metrics': {
            'y': {'r2': float(r2_y), 'mae': float(mae_y), 'mape': float(mape_y)},
            'gm': {'r2': float(r2_gm), 'mae': float(mae_gm)},
            'gds': {'r2': float(r2_gds), 'mae': float(mae_gds)},
        },
    }, model_path)
    print(f"模型已保存到: {model_path}")
    return model_path


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")
DEFAULT_N_IV_CSV = os.path.join(SCRIPT_DIR, "n_iv.csv")


def train_n_iv_model(n_iv_csv, models_dir):
    """用已含 gm/gds/y 的 N 型 IV CSV 训练 DC 模型。"""
    os.makedirs(models_dir, exist_ok=True)
    print("=" * 60)
    print("训练 N 型 DC(IV) 模型（y, gm, gds）")
    print("=" * 60)
    print(f"IV 数据集: {n_iv_csv}")
    print(f"模型目录: {models_dir}")
    if not n_iv_csv or not os.path.exists(n_iv_csv):
        raise FileNotFoundError(f"N型IV数据集不存在: {n_iv_csv}")
    return train_dc_model(n_iv_csv, models_dir, num_epochs=DC_IV_MAX_EPOCHS)


def main(n_iv_csv=None, models_dir=None):
    if n_iv_csv is None:
        n_iv_csv = DEFAULT_N_IV_CSV
    if models_dir is None:
        models_dir = DEFAULT_MODELS_OUTPUT_DIR
    model_path = train_n_iv_model(n_iv_csv, models_dir)
    print("\n" + "=" * 60)
    print("训练完成")
    print("=" * 60)
    print(f"模型: {model_path}")
    return model_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='从 N 型 IV CSV 训练 DC 模型')
    parser.add_argument('--n_iv_csv', type=str, default=DEFAULT_N_IV_CSV,
                        help='N型IV数据集CSV路径（需已含 gm/gds/y 列）')
    parser.add_argument('--models_dir', type=str, default=DEFAULT_MODELS_OUTPUT_DIR,
                        help='Python 模型输出目录（默认: 本目录下 models）')
    args = parser.parse_args()
    main(n_iv_csv=args.n_iv_csv, models_dir=args.models_dir)
