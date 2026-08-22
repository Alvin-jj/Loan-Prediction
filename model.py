import os
import copy
import math
import random
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 160)
pd.set_option("display.width", 220)


# =========================
# 1. 全局配置
# =========================

SEED = 2026

TIME_COL = "create_time"
QUOTA_COL = "quota"
PD_COL = "nlu_score_v3"

# 暂时使用 profit_rate 作为 y: profit_rate = repayment_ratio - 1
TARGET_RATE_COL = "profit_rate"
REPAYMENT_RATIO_COL = "repayment_ratio"

# 这些字段属于结果 / 未来现金流，默认不进入神经网络特征，避免信息泄漏。
# 注意用户数据里 totoal_received 可能是拼写形式；这里同时兼容 total_received。
FUTURE_RESULT_COLS = [
    "total_bussum",
    "totoal_received",
    "total_received",
    "repayment_ratio",
    "profit_rate",
]

# 如有明确不能作为特征的 ID 或泄露字段，放这里
EXTRA_EXCLUDE_FEATURE_COLS = [
    # "user_id", "loan_id", ...
]

# 时间切分
DATA_START = "2022-01-01"
TEST_START = "2024-01-01"
TEST_END_EXCLUSIVE = "2024-08-01"   # 覆盖 2024-01 至 2024-07
VAL_START = "2023-10-01"            # 2022-01~2023-09 train, 2023-10~2023-12 val；可自行改

# 缺失值、异常值、缩放
HIGH_MISSING_DROP_RATE = 0.80        # 缺失超过 80% 的变量丢弃，always_keep 除外
MISSING_INDICATOR_MIN_RATE = 0.01    # 缺失率超过 1% 的保留变量增加 missing indicator
FEATURE_CLIP_LOWER_Q = 0.005         # 特征按训练集分位数 winsorize
FEATURE_CLIP_UPPER_Q = 0.995
AUTO_CONVERT_OBJECT_NUMERIC = True   # 尝试把数字字符串转成数值
OBJECT_NUMERIC_SUCCESS_RATE = 0.90

# target 分箱
NUM_TARGET_BINS = 10
CLIP_TARGET_FOR_TRAINING = True      # 仅用于训练标签分箱和 Huber 辅助损失，评估仍用原始 profit_rate
TARGET_CLIP_Q = (0.005, 0.995)

# baseline
BASELINE_PD_BINS = 10
DEFAULT_PROFIT_THRESHOLD = 0.0        # profit_rate < 0 视为违约；若 repayment_ratio 可用，则优先 repayment_ratio < 1

# NN
BATCH_SIZE = 1024
MAX_EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.20
PATIENCE = 10
MIN_DELTA = 1e-4
HUBER_LOSS_WEIGHT = 0.5              # 0 表示纯分类交叉熵；>0 表示同时约束期望 profit_rate
GRAD_CLIP_NORM = 5.0
PRINT_EVERY = 1

# 四层 Linear 网络：Input -> 512 -> 256 -> 128 -> Output
# 如果你想要 4 个隐藏层，可改为 [512, 256, 128, 64]
NN_HIDDEN_DIMS = [512, 256, 128]

# 调参和监控后，是否用 train+val 重训最终模型，再预测 2024-01~2024-07 test
REFIT_NN_ON_TRAIN_VAL_FOR_TEST = True


# =========================
# 2. 工具函数
# =========================

def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")


def auto_convert_numeric_columns(
    df: pd.DataFrame,
    protected_cols: Optional[List[str]] = None,
    min_success_rate: float = 0.90,
) -> pd.DataFrame:
    """
    把类似 '123.45' 的 object/string 列自动转成数值列。
    create_time 等 protected_cols 不会被转换。
    """
    protected_cols = set(protected_cols or [])
    df = df.copy()

    for c in df.columns:
        if c in protected_cols:
            continue
        if not (pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])):
            continue

        non_null = df[c].notna()
        if non_null.sum() == 0:
            continue

        converted = pd.to_numeric(df[c], errors="coerce")
        success_rate = converted[non_null].notna().mean()
        if success_rate >= min_success_rate:
            df[c] = converted

    return df


def safe_spearman(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 3:
        return np.nan

    s1 = pd.Series(y_true[mask]).rank(method="average")
    s2 = pd.Series(y_pred[mask]).rank(method="average")
    if s1.nunique() < 2 or s2.nunique() < 2:
        return np.nan
    return float(s1.corr(s2, method="pearson"))


def safe_pearson(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 3:
        return np.nan
    if np.nanstd(y_true[mask]) == 0 or np.nanstd(y_pred[mask]) == 0:
        return np.nan
    return float(np.corrcoef(y_true[mask], y_pred[mask])[0, 1])


def regression_metrics(
    y_true_rate,
    y_pred_rate,
    quota=None,
    prefix: str = "",
) -> Dict[str, float]:
    """
    同时评估 profit_rate 层面和 cashflow 层面。
    cashflow 这里按 quota * (1 + profit_rate) 计算。
    """
    y_true_rate = np.asarray(y_true_rate, dtype=float)
    y_pred_rate = np.asarray(y_pred_rate, dtype=float)

    mask = np.isfinite(y_true_rate) & np.isfinite(y_pred_rate)
    out = {}

    if mask.sum() == 0:
        for k in [
            "n", "mse_rate", "rmse_rate", "mae_rate",
            "spearman_rate", "pearson_rate",
            "mse_cashflow", "rmse_cashflow", "mae_cashflow",
            "spearman_cashflow", "pearson_cashflow",
        ]:
            out[prefix + k] = np.nan
        return out

    diff = y_pred_rate[mask] - y_true_rate[mask]
    out[prefix + "n"] = int(mask.sum())
    out[prefix + "mse_rate"] = float(np.mean(diff ** 2))
    out[prefix + "rmse_rate"] = float(np.sqrt(out[prefix + "mse_rate"]))
    out[prefix + "mae_rate"] = float(np.mean(np.abs(diff)))
    out[prefix + "spearman_rate"] = safe_spearman(y_true_rate[mask], y_pred_rate[mask])
    out[prefix + "pearson_rate"] = safe_pearson(y_true_rate[mask], y_pred_rate[mask])

    if quota is not None:
        quota = np.asarray(quota, dtype=float)
        mask2 = mask & np.isfinite(quota)
        if mask2.sum() > 0:
            y_true_cashflow = quota[mask2] * (1.0 + y_true_rate[mask2])
            y_pred_cashflow = quota[mask2] * (1.0 + y_pred_rate[mask2])
            diff_cash = y_pred_cashflow - y_true_cashflow
            out[prefix + "mse_cashflow"] = float(np.mean(diff_cash ** 2))
            out[prefix + "rmse_cashflow"] = float(np.sqrt(out[prefix + "mse_cashflow"]))
            out[prefix + "mae_cashflow"] = float(np.mean(np.abs(diff_cash)))
            out[prefix + "spearman_cashflow"] = safe_spearman(y_true_cashflow, y_pred_cashflow)
            out[prefix + "pearson_cashflow"] = safe_pearson(y_true_cashflow, y_pred_cashflow)
        else:
            out[prefix + "mse_cashflow"] = np.nan
            out[prefix + "rmse_cashflow"] = np.nan
            out[prefix + "mae_cashflow"] = np.nan
            out[prefix + "spearman_cashflow"] = np.nan
            out[prefix + "pearson_cashflow"] = np.nan

    return out


def make_default_flag(
    df: pd.DataFrame,
    target_col: str = TARGET_RATE_COL,
    repayment_ratio_col: str = REPAYMENT_RATIO_COL,
    default_profit_threshold: float = DEFAULT_PROFIT_THRESHOLD,
) -> pd.Series:
    """
    默认口径：
    1. 若 repayment_ratio 存在且非空，用 repayment_ratio < 1 判定违约；
    2. 否则用 profit_rate < 0 判定违约。
    """
    y = pd.to_numeric(df[target_col], errors="coerce")
    flag = pd.Series(np.nan, index=df.index, dtype="float64")

    if repayment_ratio_col in df.columns:
        r = pd.to_numeric(df[repayment_ratio_col], errors="coerce")
        valid_r = r.notna() & np.isfinite(r)
        flag.loc[valid_r] = (r.loc[valid_r] < 1.0).astype(float)

    missing = flag.isna()
    flag.loc[missing] = (y.loc[missing] < default_profit_threshold).astype(float)
    return flag.fillna(0).astype(int)


def show_df(df: pd.DataFrame, n: Optional[int] = None) -> None:
    try:
        display(df if n is None else df.head(n))
    except NameError:
        print(df if n is None else df.head(n))


set_seed(SEED)
DEVICE = get_torch_device()
print("torch device:", DEVICE)


# =========================
# 3. 数据清洗和时间切分
# =========================

df = data.copy()
df.columns = df.columns.astype(str)

required_cols = [TIME_COL, QUOTA_COL, TARGET_RATE_COL, PD_COL]
missing_required = [c for c in required_cols if c not in df.columns]
if missing_required:
    raise ValueError(f"data 缺少必要字段: {missing_required}")

df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

if AUTO_CONVERT_OBJECT_NUMERIC:
    df = auto_convert_numeric_columns(
        df,
        protected_cols=[TIME_COL],
        min_success_rate=OBJECT_NUMERIC_SUCCESS_RATE,
    )

# 必要数值字段强制转数值
for c in [QUOTA_COL, PD_COL, TARGET_RATE_COL, REPAYMENT_RATIO_COL, "total_bussum", "totoal_received", "total_received"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# 只保留目标、额度、时间可用的数据；额度 <= 0 的样本无法做 cashflow 预测，剔除
df = df.replace([np.inf, -np.inf], np.nan)
df = df[
    df[TIME_COL].notna()
    & df[QUOTA_COL].notna()
    & (df[QUOTA_COL] > 0)
    & df[TARGET_RATE_COL].notna()
].copy()

df = df[
    (df[TIME_COL] >= pd.Timestamp(DATA_START))
    & (df[TIME_COL] < pd.Timestamp(TEST_END_EXCLUSIVE))
].copy()

df["sample_month"] = df[TIME_COL].dt.to_period("M").astype(str)
df["actual_rate"] = df[TARGET_RATE_COL].astype(float)
df["actual_cashflow"] = df[QUOTA_COL].astype(float) * (1.0 + df["actual_rate"])
df["is_default"] = make_default_flag(df)

# 时间切分
train_df = df[
    (df[TIME_COL] >= pd.Timestamp(DATA_START))
    & (df[TIME_COL] < pd.Timestamp(VAL_START))
].copy()

val_df = df[
    (df[TIME_COL] >= pd.Timestamp(VAL_START))
    & (df[TIME_COL] < pd.Timestamp(TEST_START))
].copy()

test_df = df[
    (df[TIME_COL] >= pd.Timestamp(TEST_START))
    & (df[TIME_COL] < pd.Timestamp(TEST_END_EXCLUSIVE))
].copy()

dev_df = pd.concat([train_df, val_df], axis=0).sort_values(TIME_COL).copy()

if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
    raise ValueError(
        f"切分后存在空集合: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}。"
        f"请检查 DATA_START / VAL_START / TEST_START / TEST_END_EXCLUSIVE。"
    )

split_summary = (
    pd.DataFrame({
        "split": ["train", "val", "test"],
        "start_time": [train_df[TIME_COL].min(), val_df[TIME_COL].min(), test_df[TIME_COL].min()],
        "end_time": [train_df[TIME_COL].max(), val_df[TIME_COL].max(), test_df[TIME_COL].max()],
        "n": [len(train_df), len(val_df), len(test_df)],
        "default_rate": [train_df["is_default"].mean(), val_df["is_default"].mean(), test_df["is_default"].mean()],
        "avg_profit_rate": [train_df[TARGET_RATE_COL].mean(), val_df[TARGET_RATE_COL].mean(), test_df[TARGET_RATE_COL].mean()],
        "median_profit_rate": [train_df[TARGET_RATE_COL].median(), val_df[TARGET_RATE_COL].median(), test_df[TARGET_RATE_COL].median()],
    })
)
show_df(split_summary)

monthly_summary = (
    df.groupby("sample_month")
      .agg(
          n=(TARGET_RATE_COL, "size"),
          default_rate=("is_default", "mean"),
          avg_profit_rate=(TARGET_RATE_COL, "mean"),
          median_profit_rate=(TARGET_RATE_COL, "median"),
          avg_quota=(QUOTA_COL, "mean"),
      )
      .reset_index()
)
show_df(monthly_summary)


# =========================
# 4. 特征预处理器：缺失、异常值、尺度
# =========================

class TabularPreprocessor:
    def __init__(
        self,
        high_missing_drop_rate: float = 0.80,
        missing_indicator_min_rate: float = 0.01,
        clip_lower_q: float = 0.005,
        clip_upper_q: float = 0.995,
        always_keep_cols: Optional[List[str]] = None,
        id_like_patterns: Optional[List[str]] = None,
    ):
        self.high_missing_drop_rate = high_missing_drop_rate
        self.missing_indicator_min_rate = missing_indicator_min_rate
        self.clip_lower_q = clip_lower_q
        self.clip_upper_q = clip_upper_q
        self.always_keep_cols = set(always_keep_cols or [])
        self.id_like_patterns = id_like_patterns or [
            "_id", "id_", "uuid", "phone", "mobile", "name", "card", "cert", "bank_account"
        ]

        self.feature_cols = []
        self.missing_indicator_cols = []
        self.output_feature_names = []
        self.medians = None
        self.lower = None
        self.upper = None
        self.center = None
        self.scale = None
        self.missing_rate = None
        self.dropped_high_missing_cols = []
        self.dropped_constant_cols = []
        self.dropped_id_like_cols = []

    def _is_id_like(self, col: str) -> bool:
        c = col.lower()
        return any(p in c for p in self.id_like_patterns)

    def fit(self, df: pd.DataFrame, exclude_cols: Optional[List[str]] = None):
        exclude_cols = set(exclude_cols or [])

        numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()

        candidate_cols = []
        for c in numeric_cols:
            if c in exclude_cols:
                continue
            if (c not in self.always_keep_cols) and self._is_id_like(c):
                self.dropped_id_like_cols.append(c)
                continue
            candidate_cols.append(c)

        if len(candidate_cols) == 0:
            raise ValueError("没有可用的数值特征。请检查 exclude_cols 或数据类型。")

        X0 = df[candidate_cols].replace([np.inf, -np.inf], np.nan)
        miss_rate = X0.isna().mean()
        self.missing_rate = miss_rate.sort_values(ascending=False)

        keep_cols = [
            c for c in candidate_cols
            if (miss_rate[c] <= self.high_missing_drop_rate) or (c in self.always_keep_cols)
        ]
        self.dropped_high_missing_cols = [c for c in candidate_cols if c not in keep_cols]

        if len(keep_cols) == 0:
            raise ValueError("缺失率过滤后没有剩余特征。请调大 HIGH_MISSING_DROP_RATE。")

        # 初步处理后识别常数列
        X1 = X0[keep_cols]
        med = X1.median().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        lo_raw = X1.quantile(self.clip_lower_q).replace([np.inf, -np.inf], np.nan).fillna(med)
        hi_raw = X1.quantile(self.clip_upper_q).replace([np.inf, -np.inf], np.nan).fillna(med)
        lo = pd.Series(np.minimum(lo_raw.values, hi_raw.values), index=lo_raw.index)
        hi = pd.Series(np.maximum(lo_raw.values, hi_raw.values), index=hi_raw.index)

        X1_imp = X1.fillna(med).clip(lower=lo, upper=hi, axis=1)
        nunique = X1_imp.nunique(dropna=False)

        final_cols = [
            c for c in keep_cols
            if (nunique[c] > 1) or (c in self.always_keep_cols)
        ]
        self.dropped_constant_cols = [c for c in keep_cols if c not in final_cols]

        if len(final_cols) == 0:
            raise ValueError("常数列过滤后没有剩余特征。")

        # 最终拟合各类统计量
        X = X0[final_cols]
        miss_rate_final = X.isna().mean()

        self.feature_cols = final_cols
        self.missing_indicator_cols = [
            c for c in final_cols
            if miss_rate_final[c] >= self.missing_indicator_min_rate
        ]

        self.medians = X.median().replace([np.inf, -np.inf], np.nan).fillna(0.0)

        lower_raw = X.quantile(self.clip_lower_q).replace([np.inf, -np.inf], np.nan).fillna(self.medians)
        upper_raw = X.quantile(self.clip_upper_q).replace([np.inf, -np.inf], np.nan).fillna(self.medians)
        self.lower = pd.Series(np.minimum(lower_raw.values, upper_raw.values), index=lower_raw.index)
        self.upper = pd.Series(np.maximum(lower_raw.values, upper_raw.values), index=upper_raw.index)

        X_imp = X.fillna(self.medians).clip(lower=self.lower, upper=self.upper, axis=1)

        self.center = X_imp.median().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        q75 = X_imp.quantile(0.75)
        q25 = X_imp.quantile(0.25)
        self.scale = (q75 - q25).replace([0.0, np.inf, -np.inf], np.nan).fillna(1.0)

        self.output_feature_names = (
            self.feature_cols
            + [f"{c}__is_missing" for c in self.missing_indicator_cols]
        )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.feature_cols:
            raise ValueError("请先 fit preprocessor。")

        X = df.reindex(columns=self.feature_cols).replace([np.inf, -np.inf], np.nan)

        if self.missing_indicator_cols:
            miss_ind = X[self.missing_indicator_cols].isna().astype(np.float32).to_numpy()
        else:
            miss_ind = None

        X_imp = X.fillna(self.medians)
        X_imp = X_imp.clip(lower=self.lower, upper=self.upper, axis=1)
        X_scaled = (X_imp - self.center) / self.scale

        X_arr = X_scaled.astype(np.float32).to_numpy()
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

        if miss_ind is not None:
            X_arr = np.concatenate([X_arr, miss_ind], axis=1)

        return X_arr.astype(np.float32)


exclude_feature_cols = list(set(
    FUTURE_RESULT_COLS
    + [TIME_COL, "sample_month", "actual_rate", "actual_cashflow", "is_default"]
    + EXTRA_EXCLUDE_FEATURE_COLS
))

always_keep_feature_cols = [c for c in [QUOTA_COL, PD_COL] if c in df.columns]

preprocessor = TabularPreprocessor(
    high_missing_drop_rate=HIGH_MISSING_DROP_RATE,
    missing_indicator_min_rate=MISSING_INDICATOR_MIN_RATE,
    clip_lower_q=FEATURE_CLIP_LOWER_Q,
    clip_upper_q=FEATURE_CLIP_UPPER_Q,
    always_keep_cols=always_keep_feature_cols,
).fit(train_df, exclude_cols=exclude_feature_cols)

print("原始数值候选特征数:", len(train_df.select_dtypes(include=[np.number, "bool"]).columns))
print("最终进入模型的原始特征数:", len(preprocessor.feature_cols))
print("missing indicator 数:", len(preprocessor.missing_indicator_cols))
print("神经网络输入维度:", len(preprocessor.output_feature_names))
print("高缺失被剔除字段数:", len(preprocessor.dropped_high_missing_cols))
print("常数列被剔除字段数:", len(preprocessor.dropped_constant_cols))
print("疑似 ID 字段被剔除数:", len(preprocessor.dropped_id_like_cols))

feature_missing_overview = (
    preprocessor.missing_rate
    .rename("missing_rate")
    .reset_index()
    .rename(columns={"index": "feature"})
)
show_df(feature_missing_overview.head(30))


# =========================
# 5. Target profit_rate 分箱
# =========================

def clean_target_for_training(y, bin_info: Dict) -> np.ndarray:
    y = np.asarray(pd.to_numeric(pd.Series(y), errors="coerce"), dtype=float)
    if bin_info["clip_target_for_training"]:
        y = np.clip(y, bin_info["target_clip_lower"], bin_info["target_clip_upper"])
    return y


def assign_target_bins(y, bin_info: Dict) -> np.ndarray:
    y_used = clean_target_for_training(y, bin_info)
    labels = np.digitize(y_used, bin_info["internal_edges"], right=True)
    labels = np.clip(labels, 0, bin_info["num_classes"] - 1)
    return labels.astype(np.int64)


def fit_target_bins(
    y,
    n_bins: int = 10,
    clip_for_training: bool = True,
    clip_q: Tuple[float, float] = (0.005, 0.995),
) -> Dict:
    y = pd.to_numeric(pd.Series(y), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.nunique() < 2:
        raise ValueError("target 有效取值少于 2 个，无法分箱。")

    if clip_for_training:
        lower = float(y.quantile(clip_q[0]))
        upper = float(y.quantile(clip_q[1]))
        if lower > upper:
            lower, upper = upper, lower
        y_used = y.clip(lower, upper)
    else:
        lower = -np.inf
        upper = np.inf
        y_used = y.copy()

    q = min(n_bins, max(2, y_used.nunique()))

    try:
        _, edges = pd.qcut(y_used, q=q, retbins=True, duplicates="drop")
        edges = np.unique(edges.astype(float))
    except Exception:
        edges = np.unique(np.quantile(y_used, np.linspace(0, 1, q + 1)).astype(float))

    if len(edges) < 3:
        # 极端重复时退化为等宽小区间
        ymin, ymax = float(y_used.min()), float(y_used.max())
        if ymin == ymax:
            eps = max(1e-6, abs(ymin) * 1e-6)
            ymin, ymax = ymin - eps, ymax + eps
        edges = np.linspace(ymin, ymax, min(n_bins, 2) + 1)

    internal_edges = edges[1:-1]
    labels = np.digitize(y_used.to_numpy(), internal_edges, right=True)
    num_classes = int(len(edges) - 1)

    medians = []
    counts = []
    for k in range(num_classes):
        vals = y_used.to_numpy()[labels == k]
        counts.append(int(len(vals)))
        if len(vals) == 0:
            medians.append(float(np.nanmedian(y_used)))
        else:
            medians.append(float(np.nanmedian(vals)))

    bin_info = {
        "edges": edges,
        "internal_edges": internal_edges,
        "medians": np.asarray(medians, dtype=np.float32),
        "counts": np.asarray(counts, dtype=np.int64),
        "num_classes": num_classes,
        "clip_target_for_training": clip_for_training,
        "target_clip_lower": lower,
        "target_clip_upper": upper,
        "clip_q": clip_q,
    }
    return bin_info


def target_bin_summary(bin_info: Dict) -> pd.DataFrame:
    rows = []
    edges = bin_info["edges"]
    for k in range(bin_info["num_classes"]):
        rows.append({
            "bin_id": k,
            "left_edge": edges[k],
            "right_edge": edges[k + 1],
            "median_profit_rate": float(bin_info["medians"][k]),
            "train_count": int(bin_info["counts"][k]),
        })
    return pd.DataFrame(rows)


target_bin_info = fit_target_bins(
    train_df[TARGET_RATE_COL],
    n_bins=NUM_TARGET_BINS,
    clip_for_training=CLIP_TARGET_FOR_TRAINING,
    clip_q=TARGET_CLIP_Q,
)

print("实际 target 分箱数:", target_bin_info["num_classes"])
print("target training clip:", target_bin_info["target_clip_lower"], target_bin_info["target_clip_upper"])
show_df(target_bin_summary(target_bin_info))


# =========================
# 6. baseline: 按 nlu_score_v3 分箱估计历史 PD / good 收益率 / default 损失率
# =========================

class PDBinBaseline:
    def __init__(
        self,
        pd_col: str = PD_COL,
        target_col: str = TARGET_RATE_COL,
        n_bins: int = 10,
    ):
        self.pd_col = pd_col
        self.target_col = target_col
        self.n_bins = n_bins

        self.edges = None
        self.num_bins_actual = None
        self.stats = None
        self.global_stats = None

    def _fit_edges(self, pd_score: pd.Series):
        p = pd.to_numeric(pd_score, errors="coerce").replace([np.inf, -np.inf], np.nan)
        p_valid = p.dropna().astype(float)

        if len(p_valid) == 0 or p_valid.nunique() < 2:
            self.edges = np.asarray([0.0, 1.0], dtype=float)
            self.num_bins_actual = 1
            return

        q = min(self.n_bins, max(2, p_valid.nunique()))
        try:
            _, edges = pd.qcut(p_valid, q=q, retbins=True, duplicates="drop")
            edges = np.unique(edges.astype(float))
        except Exception:
            edges = np.unique(np.quantile(p_valid, np.linspace(0, 1, q + 1)).astype(float))

        if len(edges) < 2:
            mn = float(p_valid.min())
            mx = float(p_valid.max())
            if mn == mx:
                eps = max(1e-8, abs(mn) * 1e-6)
                mn, mx = mn - eps, mx + eps
            edges = np.asarray([mn, mx], dtype=float)

        self.edges = edges
        self.num_bins_actual = max(1, len(edges) - 1)

    def _assign_bins_from_series(self, pd_score: pd.Series) -> pd.Series:
        p = pd.to_numeric(pd_score, errors="coerce").replace([np.inf, -np.inf], np.nan)
        out = pd.Series(-1, index=p.index, dtype="int64")  # -1 表示 PD 缺失箱

        valid = p.notna()
        if valid.sum() == 0:
            return out

        if self.num_bins_actual <= 1:
            out.loc[valid] = 0
        else:
            internal_edges = self.edges[1:-1]
            ids = np.digitize(p.loc[valid].astype(float).to_numpy(), internal_edges, right=True)
            ids = np.clip(ids, 0, self.num_bins_actual - 1)
            out.loc[valid] = ids.astype(int)
        return out

    def fit(self, df_fit: pd.DataFrame):
        if self.pd_col not in df_fit.columns:
            raise ValueError(f"找不到 PD 字段: {self.pd_col}")

        self._fit_edges(df_fit[self.pd_col])

        y = pd.to_numeric(df_fit[self.target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        default_flag = make_default_flag(df_fit).astype(int)
        loss_rate_each = (-y).clip(lower=0.0)  # default 样本上的平均损失率

        tmp = pd.DataFrame({
            "pd_score": pd.to_numeric(df_fit[self.pd_col], errors="coerce"),
            "bin_id": self._assign_bins_from_series(df_fit[self.pd_col]),
            "y": y,
            "is_default": default_flag,
            "loss_rate_each": loss_rate_each,
        }, index=df_fit.index).dropna(subset=["y"])

        global_emp_pd = float(tmp["is_default"].mean())
        global_good_profit_rate = float(tmp.loc[tmp["is_default"] == 0, "y"].mean())
        global_loss_rate = float(tmp.loc[tmp["is_default"] == 1, "loss_rate_each"].mean())

        if not np.isfinite(global_good_profit_rate):
            global_good_profit_rate = float(tmp["y"].median())
        if not np.isfinite(global_loss_rate):
            global_loss_rate = float(loss_rate_each.mean())
        if not np.isfinite(global_loss_rate):
            global_loss_rate = 0.0

        global_baseline_rate = global_good_profit_rate - global_emp_pd * global_loss_rate

        self.global_stats = {
            "empirical_pd": global_emp_pd,
            "good_profit_rate": global_good_profit_rate,
            "loss_rate": global_loss_rate,
            "baseline_rate": global_baseline_rate,
        }

        rows = []
        for bin_id in sorted(tmp["bin_id"].unique()):
            sub = tmp.loc[tmp["bin_id"] == bin_id]
            emp_pd = float(sub["is_default"].mean())
            good_profit_rate = float(sub.loc[sub["is_default"] == 0, "y"].mean())
            loss_rate = float(sub.loc[sub["is_default"] == 1, "loss_rate_each"].mean())

            if not np.isfinite(good_profit_rate):
                good_profit_rate = global_good_profit_rate
            if not np.isfinite(loss_rate):
                loss_rate = global_loss_rate

            # 用户给出的 baseline:
            # Y_baseline = quota + interest - 真实PD * loss_rate * quota
            # interest 这里用同一 PD 箱内未违约样本平均收益率 * quota 表示
            # 所以 profit_rate 口径为: good_profit_rate - empirical_pd * loss_rate
            baseline_rate = good_profit_rate - emp_pd * loss_rate

            if bin_id == -1:
                pd_left, pd_right = np.nan, np.nan
            elif self.num_bins_actual <= 1:
                pd_left, pd_right = self.edges[0], self.edges[-1]
            else:
                pd_left, pd_right = self.edges[bin_id], self.edges[bin_id + 1]

            rows.append({
                "bin_id": int(bin_id),
                "pd_left": pd_left,
                "pd_right": pd_right,
                "n": int(len(sub)),
                "avg_raw_pd_score": float(sub["pd_score"].mean()),
                "empirical_default_rate": emp_pd,
                "good_profit_rate": good_profit_rate,
                "default_loss_rate": loss_rate,
                "baseline_profit_rate": baseline_rate,
            })

        self.stats = pd.DataFrame(rows).sort_values("bin_id").set_index("bin_id")
        return self

    def predict_rate(self, df_pred: pd.DataFrame) -> np.ndarray:
        if self.stats is None:
            raise ValueError("请先 fit baseline。")

        bin_ids = self._assign_bins_from_series(df_pred[self.pd_col])
        pred = np.full(len(df_pred), self.global_stats["baseline_rate"], dtype=float)

        stat_map = self.stats["baseline_profit_rate"].to_dict()
        for i, b in enumerate(bin_ids.to_numpy()):
            pred[i] = stat_map.get(int(b), self.global_stats["baseline_rate"])

        return pred


# 监控验证集时，baseline 只用 train 拟合
baseline_train_only = PDBinBaseline(
    pd_col=PD_COL,
    target_col=TARGET_RATE_COL,
    n_bins=BASELINE_PD_BINS,
).fit(train_df)

train_df["baseline_rate_monitor"] = baseline_train_only.predict_rate(train_df)
val_df["baseline_rate_monitor"] = baseline_train_only.predict_rate(val_df)

print("baseline train-only PD 分箱统计：")
show_df(baseline_train_only.stats.reset_index())

# 最终测试时，baseline 用完整 2022-01~2023-12 历史数据拟合
baseline_train_val = PDBinBaseline(
    pd_col=PD_COL,
    target_col=TARGET_RATE_COL,
    n_bins=BASELINE_PD_BINS,
).fit(dev_df)

test_df["baseline_rate"] = baseline_train_val.predict_rate(test_df)
test_df["baseline_cashflow"] = test_df[QUOTA_COL].astype(float) * (1.0 + test_df["baseline_rate"])

print("baseline train+val PD 分箱统计：")
show_df(baseline_train_val.stats.reset_index())


# =========================
# 7. PyTorch 数据集和模型
# =========================

class LoanTensorDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_for_loss: np.ndarray,
        y_raw: np.ndarray,
        quota: np.ndarray,
    ):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_class = torch.tensor(y_class, dtype=torch.long)
        self.y_for_loss = torch.tensor(y_for_loss, dtype=torch.float32)
        self.y_raw = torch.tensor(y_raw, dtype=torch.float32)
        self.quota = torch.tensor(quota, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            self.X[idx],
            self.y_class[idx],
            self.y_for_loss[idx],
            self.y_raw[idx],
            self.quota[idx],
        )


def make_arrays_for_nn(
    df_part: pd.DataFrame,
    preprocessor_obj: TabularPreprocessor,
    bin_info: Dict,
) -> Dict[str, np.ndarray]:
    X = preprocessor_obj.transform(df_part)
    y_raw = pd.to_numeric(df_part[TARGET_RATE_COL], errors="coerce").to_numpy(dtype=float)
    y_for_loss = clean_target_for_training(y_raw, bin_info).astype(np.float32)
    y_class = assign_target_bins(y_raw, bin_info).astype(np.int64)
    quota = pd.to_numeric(df_part[QUOTA_COL], errors="coerce").to_numpy(dtype=float)

    valid = (
        np.isfinite(y_raw)
        & np.isfinite(y_for_loss)
        & np.isfinite(quota)
        & (quota > 0)
    )

    return {
        "X": X[valid].astype(np.float32),
        "y_class": y_class[valid].astype(np.int64),
        "y_for_loss": y_for_loss[valid].astype(np.float32),
        "y_raw": y_raw[valid].astype(np.float32),
        "quota": quota[valid].astype(np.float32),
        "index": df_part.index.to_numpy()[valid],
    }


def make_loader(arrays: Dict[str, np.ndarray], batch_size: int, shuffle: bool) -> DataLoader:
    ds = LoanTensorDataset(
        X=arrays["X"],
        y_class=arrays["y_class"],
        y_for_loss=arrays["y_for_loss"],
        y_raw=arrays["y_raw"],
        quota=arrays["quota"],
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


class FourLayerTabularNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.20,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [512, 256, 128]

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h

        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_class_weights(y_class: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y_class, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def expected_rate_from_logits(logits: torch.Tensor, medians_tensor: torch.Tensor) -> torch.Tensor:
    prob = torch.softmax(logits, dim=1)
    return prob @ medians_tensor


def _move_batch_to_device(batch, device):
    return tuple(x.to(device) for x in batch)


def train_one_epoch(
    model,
    loader,
    optimizer,
    ce_loss_fn,
    huber_loss_fn,
    medians_tensor,
    device,
    huber_weight: float = 0.5,
    grad_clip_norm: Optional[float] = 5.0,
) -> Dict[str, float]:
    model.train()

    total_n = 0
    total_loss = 0.0
    total_ce = 0.0
    total_huber = 0.0

    all_y_raw = []
    all_pred_rate = []
    all_quota = []
    all_y_class = []
    all_pred_class = []

    for batch in loader:
        xb, y_class, y_for_loss, y_raw, quota = _move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)

        ce_loss = ce_loss_fn(logits, y_class)
        pred_rate = expected_rate_from_logits(logits, medians_tensor)
        huber_loss = huber_loss_fn(pred_rate, y_for_loss)

        loss = ce_loss + huber_weight * huber_loss
        loss.backward()

        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()

        bs = xb.shape[0]
        total_n += bs
        total_loss += float(loss.detach().cpu()) * bs
        total_ce += float(ce_loss.detach().cpu()) * bs
        total_huber += float(huber_loss.detach().cpu()) * bs

        all_y_raw.append(y_raw.detach().cpu().numpy())
        all_pred_rate.append(pred_rate.detach().cpu().numpy())
        all_quota.append(quota.detach().cpu().numpy())
        all_y_class.append(y_class.detach().cpu().numpy())
        all_pred_class.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())

    y_raw_np = np.concatenate(all_y_raw)
    pred_np = np.concatenate(all_pred_rate)
    quota_np = np.concatenate(all_quota)
    y_class_np = np.concatenate(all_y_class)
    pred_class_np = np.concatenate(all_pred_class)

    out = {
        "loss": total_loss / max(total_n, 1),
        "ce_loss": total_ce / max(total_n, 1),
        "huber_loss": total_huber / max(total_n, 1),
        "class_acc": float((y_class_np == pred_class_np).mean()),
    }
    out.update(regression_metrics(y_raw_np, pred_np, quota_np))
    return out


@torch.no_grad()
def evaluate_one_epoch(
    model,
    loader,
    ce_loss_fn,
    huber_loss_fn,
    medians_tensor,
    device,
    huber_weight: float = 0.5,
) -> Dict[str, float]:
    model.eval()

    total_n = 0
    total_loss = 0.0
    total_ce = 0.0
    total_huber = 0.0

    all_y_raw = []
    all_pred_rate = []
    all_quota = []
    all_y_class = []
    all_pred_class = []

    for batch in loader:
        xb, y_class, y_for_loss, y_raw, quota = _move_batch_to_device(batch, device)

        logits = model(xb)
        ce_loss = ce_loss_fn(logits, y_class)
        pred_rate = expected_rate_from_logits(logits, medians_tensor)
        huber_loss = huber_loss_fn(pred_rate, y_for_loss)
        loss = ce_loss + huber_weight * huber_loss

        bs = xb.shape[0]
        total_n += bs
        total_loss += float(loss.detach().cpu()) * bs
        total_ce += float(ce_loss.detach().cpu()) * bs
        total_huber += float(huber_loss.detach().cpu()) * bs

        all_y_raw.append(y_raw.detach().cpu().numpy())
        all_pred_rate.append(pred_rate.detach().cpu().numpy())
        all_quota.append(quota.detach().cpu().numpy())
        all_y_class.append(y_class.detach().cpu().numpy())
        all_pred_class.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())

    y_raw_np = np.concatenate(all_y_raw)
    pred_np = np.concatenate(all_pred_rate)
    quota_np = np.concatenate(all_quota)
    y_class_np = np.concatenate(all_y_class)
    pred_class_np = np.concatenate(all_pred_class)

    out = {
        "loss": total_loss / max(total_n, 1),
        "ce_loss": total_ce / max(total_n, 1),
        "huber_loss": total_huber / max(total_n, 1),
        "class_acc": float((y_class_np == pred_class_np).mean()),
    }
    out.update(regression_metrics(y_raw_np, pred_np, quota_np))
    return out


def train_nn_model(
    model,
    train_loader,
    train_y_class: np.ndarray,
    medians: np.ndarray,
    device: torch.device,
    val_loader: Optional[DataLoader] = None,
    max_epochs: int = 80,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    min_delta: float = 1e-4,
    huber_weight: float = 0.5,
    grad_clip_norm: Optional[float] = 5.0,
    print_every: int = 1,
    early_stopping: bool = True,
):
    model = model.to(device)
    medians_tensor = torch.tensor(medians, dtype=torch.float32, device=device)

    class_weights = build_class_weights(
        train_y_class,
        num_classes=len(medians),
        device=device,
    )

    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    huber_loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = -np.inf
    best_val_loss = np.inf
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            ce_loss_fn=ce_loss_fn,
            huber_loss_fn=huber_loss_fn,
            medians_tensor=medians_tensor,
            device=device,
            huber_weight=huber_weight,
            grad_clip_norm=grad_clip_norm,
        )

        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_stats.items()})

        if val_loader is not None:
            val_stats = evaluate_one_epoch(
                model=model,
                loader=val_loader,
                ce_loss_fn=ce_loss_fn,
                huber_loss_fn=huber_loss_fn,
                medians_tensor=medians_tensor,
                device=device,
                huber_weight=huber_weight,
            )
            row.update({f"val_{k}": v for k, v in val_stats.items()})

            # 主要按 val spearman_rate 早停；若 spearman 无法计算，则退回 val loss。
            score = val_stats.get("spearman_rate", np.nan)
            if not np.isfinite(score):
                score = -val_stats["loss"]

            improved = score > best_score + min_delta
            if improved:
                best_score = score
                best_val_loss = val_stats["loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if epoch % print_every == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_stats['loss']:.5f}, train_sp={train_stats['spearman_rate']:.4f}, train_rmse={train_stats['rmse_rate']:.5f} | "
                    f"val_loss={val_stats['loss']:.5f}, val_sp={val_stats['spearman_rate']:.4f}, val_rmse={val_stats['rmse_rate']:.5f}, "
                    f"val_cash_sp={val_stats['spearman_cashflow']:.4f}, val_acc={val_stats['class_acc']:.4f}"
                )

            if early_stopping and no_improve >= patience:
                print(
                    f"Early stopping at epoch {epoch}; "
                    f"best_epoch={best_epoch}, best_val_spearman={best_score:.4f}, best_val_loss={best_val_loss:.5f}"
                )
                history.append(row)
                break
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

            if epoch % print_every == 0:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_stats['loss']:.5f}, train_sp={train_stats['spearman_rate']:.4f}, train_rmse={train_stats['rmse_rate']:.5f}, "
                    f"train_acc={train_stats['class_acc']:.4f}"
                )

        history.append(row)

    model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    return model, history_df, best_epoch


@torch.no_grad()
def predict_nn(
    model,
    df_part: pd.DataFrame,
    preprocessor_obj: TabularPreprocessor,
    bin_info: Dict,
    device: torch.device,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    model = model.to(device)

    X = preprocessor_obj.transform(df_part)
    X_tensor = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(X_tensor, batch_size=batch_size, shuffle=False)

    medians_tensor = torch.tensor(bin_info["medians"], dtype=torch.float32, device=device)

    pred_rates = []
    probs = []

    for xb in loader:
        xb = xb.to(device)
        logits = model(xb)
        prob = torch.softmax(logits, dim=1)
        pred_rate = prob @ medians_tensor

        pred_rates.append(pred_rate.detach().cpu().numpy())
        probs.append(prob.detach().cpu().numpy())

    return np.concatenate(pred_rates), np.vstack(probs)


# =========================
# 8. 训练监控模型：train 拟合，val 监控过拟合
# =========================

train_arrays = make_arrays_for_nn(train_df, preprocessor, target_bin_info)
val_arrays = make_arrays_for_nn(val_df, preprocessor, target_bin_info)

train_loader = make_loader(train_arrays, BATCH_SIZE, shuffle=True)
val_loader = make_loader(val_arrays, BATCH_SIZE, shuffle=False)

monitor_model = FourLayerTabularNN(
    input_dim=train_arrays["X"].shape[1],
    num_classes=target_bin_info["num_classes"],
    hidden_dims=NN_HIDDEN_DIMS,
    dropout=DROPOUT,
)

monitor_model, monitor_history, best_epoch = train_nn_model(
    model=monitor_model,
    train_loader=train_loader,
    train_y_class=train_arrays["y_class"],
    medians=target_bin_info["medians"],
    device=DEVICE,
    val_loader=val_loader,
    max_epochs=MAX_EPOCHS,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    patience=PATIENCE,
    min_delta=MIN_DELTA,
    huber_weight=HUBER_LOSS_WEIGHT,
    grad_clip_norm=GRAD_CLIP_NORM,
    print_every=PRINT_EVERY,
    early_stopping=True,
)

print("best_epoch from validation:", best_epoch)
show_df(monitor_history.tail(10))

train_df["nn_pred_rate_monitor"], train_proba_monitor = predict_nn(
    monitor_model, train_df, preprocessor, target_bin_info, DEVICE
)
val_df["nn_pred_rate_monitor"], val_proba_monitor = predict_nn(
    monitor_model, val_df, preprocessor, target_bin_info, DEVICE
)

train_df["nn_pred_cashflow_monitor"] = train_df[QUOTA_COL].astype(float) * (1.0 + train_df["nn_pred_rate_monitor"])
val_df["nn_pred_cashflow_monitor"] = val_df[QUOTA_COL].astype(float) * (1.0 + val_df["nn_pred_rate_monitor"])

train_df["baseline_cashflow_monitor"] = train_df[QUOTA_COL].astype(float) * (1.0 + train_df["baseline_rate_monitor"])
val_df["baseline_cashflow_monitor"] = val_df[QUOTA_COL].astype(float) * (1.0 + val_df["baseline_rate_monitor"])


# =========================
# 9. 可选：用 train+val 重训最终 NN，然后预测 test
# =========================

if REFIT_NN_ON_TRAIN_VAL_FOR_TEST:
    print("Refit final NN on train+val, using best_epoch from validation...")

    final_preprocessor = TabularPreprocessor(
        high_missing_drop_rate=HIGH_MISSING_DROP_RATE,
        missing_indicator_min_rate=MISSING_INDICATOR_MIN_RATE,
        clip_lower_q=FEATURE_CLIP_LOWER_Q,
        clip_upper_q=FEATURE_CLIP_UPPER_Q,
        always_keep_cols=always_keep_feature_cols,
    ).fit(dev_df, exclude_cols=exclude_feature_cols)

    final_target_bin_info = fit_target_bins(
        dev_df[TARGET_RATE_COL],
        n_bins=NUM_TARGET_BINS,
        clip_for_training=CLIP_TARGET_FOR_TRAINING,
        clip_q=TARGET_CLIP_Q,
    )

    print("final target 实际分箱数:", final_target_bin_info["num_classes"])
    show_df(target_bin_summary(final_target_bin_info))

    dev_arrays = make_arrays_for_nn(dev_df, final_preprocessor, final_target_bin_info)
    dev_loader = make_loader(dev_arrays, BATCH_SIZE, shuffle=True)

    final_model = FourLayerTabularNN(
        input_dim=dev_arrays["X"].shape[1],
        num_classes=final_target_bin_info["num_classes"],
        hidden_dims=NN_HIDDEN_DIMS,
        dropout=DROPOUT,
    )

    final_epochs = max(1, int(best_epoch))
    final_model, final_train_history, _ = train_nn_model(
        model=final_model,
        train_loader=dev_loader,
        train_y_class=dev_arrays["y_class"],
        medians=final_target_bin_info["medians"],
        device=DEVICE,
        val_loader=None,
        max_epochs=final_epochs,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        huber_weight=HUBER_LOSS_WEIGHT,
        grad_clip_norm=GRAD_CLIP_NORM,
        print_every=max(1, min(5, PRINT_EVERY if PRINT_EVERY else 5)),
        early_stopping=False,
    )

    test_df["nn_pred_rate"], test_proba = predict_nn(
        final_model, test_df, final_preprocessor, final_target_bin_info, DEVICE
    )
    test_df["nn_pred_cashflow"] = test_df[QUOTA_COL].astype(float) * (1.0 + test_df["nn_pred_rate"])

    # 保存每个收益率区间的概率，方便后续做校准/解释
    for k in range(test_proba.shape[1]):
        test_df[f"nn_prob_bin_{k:02d}"] = test_proba[:, k]

else:
    print("Use monitor NN directly for test prediction without refit.")

    test_df["nn_pred_rate"], test_proba = predict_nn(
        monitor_model, test_df, preprocessor, target_bin_info, DEVICE
    )
    test_df["nn_pred_cashflow"] = test_df[QUOTA_COL].astype(float) * (1.0 + test_df["nn_pred_rate"])

    for k in range(test_proba.shape[1]):
        test_df[f"nn_prob_bin_{k:02d}"] = test_proba[:, k]


# =========================
# 10. 总体对比：Y_actual vs Y_baseline vs Y_pred
# =========================

def make_comparison_table() -> pd.DataFrame:
    rows = []

    rows.append({
        "dataset": "train",
        "model": "baseline_train_only",
        **regression_metrics(
            train_df[TARGET_RATE_COL],
            train_df["baseline_rate_monitor"],
            train_df[QUOTA_COL],
        )
    })
    rows.append({
        "dataset": "train",
        "model": "nn_monitor",
        **regression_metrics(
            train_df[TARGET_RATE_COL],
            train_df["nn_pred_rate_monitor"],
            train_df[QUOTA_COL],
        )
    })
    rows.append({
        "dataset": "val",
        "model": "baseline_train_only",
        **regression_metrics(
            val_df[TARGET_RATE_COL],
            val_df["baseline_rate_monitor"],
            val_df[QUOTA_COL],
        )
    })
    rows.append({
        "dataset": "val",
        "model": "nn_monitor",
        **regression_metrics(
            val_df[TARGET_RATE_COL],
            val_df["nn_pred_rate_monitor"],
            val_df[QUOTA_COL],
        )
    })
    rows.append({
        "dataset": "test",
        "model": "baseline_train_val",
        **regression_metrics(
            test_df[TARGET_RATE_COL],
            test_df["baseline_rate"],
            test_df[QUOTA_COL],
        )
    })
    rows.append({
        "dataset": "test",
        "model": "nn_final" if REFIT_NN_ON_TRAIN_VAL_FOR_TEST else "nn_monitor",
        **regression_metrics(
            test_df[TARGET_RATE_COL],
            test_df["nn_pred_rate"],
            test_df[QUOTA_COL],
        )
    })

    return pd.DataFrame(rows)


comparison_table = make_comparison_table()
show_df(comparison_table)

# 只看最核心的排序和误差指标
core_cols = [
    "dataset", "model", "n",
    "spearman_rate", "pearson_rate", "rmse_rate", "mae_rate",
    "spearman_cashflow", "pearson_cashflow", "rmse_cashflow", "mae_cashflow",
]
show_df(comparison_table[core_cols])


# =========================
# 11. 按月份查看 test 稳定性
# =========================

def monthly_prediction_report(
    df_eval: pd.DataFrame,
    pred_rate_cols: List[str],
    time_col: str = TIME_COL,
    target_col: str = TARGET_RATE_COL,
    quota_col: str = QUOTA_COL,
) -> pd.DataFrame:
    rows = []

    month_key = df_eval[time_col].dt.to_period("M").astype(str)
    for m, g in df_eval.groupby(month_key):
        row = {
            "month": m,
            "n": len(g),
            "actual_default_rate": float(make_default_flag(g).mean()),
            "actual_avg_rate": float(g[target_col].mean()),
            "actual_median_rate": float(g[target_col].median()),
            "actual_avg_cashflow": float((g[quota_col] * (1 + g[target_col])).mean()),
        }

        for col in pred_rate_cols:
            met = regression_metrics(g[target_col], g[col], g[quota_col])
            name = col.replace("_rate", "")
            row[f"{name}_spearman_rate"] = met["spearman_rate"]
            row[f"{name}_rmse_rate"] = met["rmse_rate"]
            row[f"{name}_mae_rate"] = met["mae_rate"]
            row[f"{name}_spearman_cashflow"] = met["spearman_cashflow"]
            row[f"{name}_rmse_cashflow"] = met["rmse_cashflow"]

        rows.append(row)

    return pd.DataFrame(rows).sort_values("month")


test_monthly_report = monthly_prediction_report(
    test_df,
    pred_rate_cols=["baseline_rate", "nn_pred_rate"],
)
show_df(test_monthly_report)


# =========================
# 12. 排序效果：按预测值分组查看真实收益率 / 违约率
# =========================

def decile_lift_table(
    df_eval: pd.DataFrame,
    pred_rate_col: str,
    n_groups: int = 10,
    target_col: str = TARGET_RATE_COL,
    quota_col: str = QUOTA_COL,
) -> pd.DataFrame:
    tmp = df_eval[[pred_rate_col, target_col, quota_col, "is_default"]].copy()
    tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna(subset=[pred_rate_col, target_col, quota_col])

    # duplicates='drop' 防止预测值重复过多时报错
    tmp["pred_group"] = pd.qcut(
        tmp[pred_rate_col].rank(method="first"),
        q=min(n_groups, len(tmp)),
        labels=False,
        duplicates="drop",
    )

    out = (
        tmp.groupby("pred_group")
           .agg(
               n=(target_col, "size"),
               pred_rate_avg=(pred_rate_col, "mean"),
               actual_rate_avg=(target_col, "mean"),
               actual_rate_median=(target_col, "median"),
               default_rate=("is_default", "mean"),
               quota_avg=(quota_col, "mean"),
           )
           .reset_index()
           .sort_values("pred_group", ascending=False)
    )
    return out


baseline_decile_test = decile_lift_table(test_df, "baseline_rate", n_groups=10)
nn_decile_test = decile_lift_table(test_df, "nn_pred_rate", n_groups=10)

print("Test baseline decile:")
show_df(baseline_decile_test)

print("Test NN decile:")
show_df(nn_decile_test)


# =========================
# 13. 可选：导出关键结果变量，方便后续分析
# =========================

# test_df 已包含：
# actual_rate, actual_cashflow,
# baseline_rate, baseline_cashflow,
# nn_pred_rate, nn_pred_cashflow,
# nn_prob_bin_00 ... nn_prob_bin_xx

result_cols = [
    TIME_COL,
    "sample_month",
    QUOTA_COL,
    PD_COL,
    TARGET_RATE_COL,
    "actual_rate",
    "actual_cashflow",
    "is_default",
    "baseline_rate",
    "baseline_cashflow",
    "nn_pred_rate",
    "nn_pred_cashflow",
] + [c for c in test_df.columns if c.startswith("nn_prob_bin_")]

test_prediction_result = test_df[result_cols].copy()
show_df(test_prediction_result.head(20))

# 如需保存：
# test_prediction_result.to_parquet("loan_cashflow_test_predictions.parquet", index=False)
# comparison_table.to_csv("loan_cashflow_model_comparison.csv", index=False)