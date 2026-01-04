import pandas as pd
import numpy as np
import os
import logging
import torch
import time
import json
import gc # [New] 引入垃圾回收機制
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
from be_great.great import GReaT

# 設置 Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# [New] 設定全域亂數種子，確保可重現性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# ==========================================
# 1. 實驗設定
# ==========================================
TARGET_DATASETS = [
    
    "parkinsons", 
    
    #"breast_cancer", 
    #"heart_cleveland", 
    #"pima_diabetes", 

    #"mammographic_mass", 
    #"ilpd", 
    #"heart_failure_clinical_records", 
    
    #"german_credit", 
    #"heart_statlog", 
    #"australian_credit"
]

DATASET_META = {
    "breast_cancer": {"target": "target"},
    "heart_cleveland": {"target": "target"},
    "pima_diabetes": {"target": "target"},
    "mammographic_mass": {"target": "target"},

    "ilpd": {"target": "target"},
    "heart_failure_clinical_records": {"target": "target"},
    "parkinsons": {"target": "target"}, # 確認這裡對應 real_train.csv 的欄位名

    "heart_statlog": {"target": "target"},
    "german_credit": {"target": "target"},
    "australian_credit": {"target": "target"}
}

# 設定訓練參數
BATCH_SIZE = 8
EPOCHS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 2. 工具函數：自適應 K 值
# ==========================================
def get_adaptive_k(df: pd.DataFrame) -> int:
    """
    根據資料集樣本數 (N) 自動決定最佳的 KNN 鄰居數 (K)。
    公式：K = clamp(round(log2(N)), min=3, max=15)
    """
    n_samples = len(df)
    k_log = np.log2(n_samples)
    k_derived = int(np.round(k_log))
    k_final = max(3, min(k_derived, 15))
    logging.info(f"   [Adaptive K] Samples={n_samples}, Log2(N)={k_log:.2f} -> Selected k={k_final}")
    return k_final

# ==========================================
# 3. 工具函數：特徵權重計算
# ==========================================
def get_feature_importance(df: pd.DataFrame, target_col: str) -> dict:
    logging.info(f"   [Analyzer] Calculating feature importance for target: '{target_col}'")
    
    # 
    
    df_encoded = df.copy()
    
    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0:
        df_encoded[cat_cols] = enc.fit_transform(df_encoded[cat_cols].astype(str))
    
    df_encoded = df_encoded.fillna(df_encoded.median(numeric_only=True))
    for col in cat_cols:
        df_encoded[col] = df_encoded[col].fillna(df_encoded[col].mode()[0])

    X = df_encoded.drop(columns=[target_col], errors='ignore')
    y = df_encoded[target_col]

    is_classification = (df[target_col].nunique() < 50) or (df[target_col].dtype == 'object')
    
    if is_classification:
        model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        
    model.fit(X, y)
    
    weights = dict(zip(X.columns, model.feature_importances_))
    # Target 權重設為最高，確保它永遠不會被刪除，且在 Hard Sorting 時排在第一個 (Descending)
    weights[target_col] = 10.0 
    return weights

# ==========================================
# 4. 工具函數：效率監控器
# ==========================================
class EfficiencyMonitor:
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.max_gpu_mem = 0
    
    def start(self):
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

    def stop(self):
        self.end_time = time.time()
        if torch.cuda.is_available():
            # 取得最大記憶體佔用 (以 MB 為單位)
            self.max_gpu_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
        return self.duration

    @property
    def duration(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0

# ==========================================
# 5. 主實驗邏輯
# ==========================================
def load_local_data(dataset_name):
    train_path = f"experiments/{dataset_name}/real_train.csv"
    if not os.path.exists(train_path):
        logging.error(f"[{dataset_name}] Train file not found at {train_path}")
        return None
    return pd.read_csv(train_path)

def save_metrics_to_txt(dataset_name, metrics, output_path):
    """將指標字典轉存為易讀的 TXT 報告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"=== Efficiency Report for {dataset_name} ===\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*40 + "\n\n")
        
        f.write("[Configuration]\n")
        f.write(f"  - Adaptive K (Neighbors): {metrics.get('graph_neighbors_k')}\n")
        f.write(f"  - Features Kept: {metrics.get('n_features_kept')}\n")
        f.write(f"  - Epochs: {EPOCHS}\n")
        f.write(f"  - Batch Size: {BATCH_SIZE}\n\n")
        
        f.write("[Training Efficiency]\n")
        f.write(f"  - Total Training Time: {metrics.get('train_time_total_sec', 0):.2f} sec\n")
        f.write(f"  - Time per Epoch:      {metrics.get('train_time_per_epoch_sec', 0):.4f} sec\n")
        f.write(f"  - Max GPU Memory:      {metrics.get('train_max_gpu_mb', 0):.2f} MB\n\n")
        
        f.write("[Sampling Efficiency]\n")
        f.write(f"  - Total Sampling Time: {metrics.get('sampling_time_total_sec', 0):.2f} sec\n")
        f.write(f"  - Throughput:          {metrics.get('sampling_throughput_samples_per_sec', 0):.2f} samples/sec\n")
        f.write(f"  - Max GPU Memory:      {metrics.get('sampling_max_gpu_mb', 0):.2f} MB\n\n")
        
        f.write("[Overall]\n")
        f.write(f"  - Total Experiment Time: {metrics.get('total_experiment_time_sec', 0):.2f} sec\n")
        f.write("="*40 + "\n")

def run_experiment(dataset_name):
    # -------------------------------------------------
    # 1. 準備資料與特徵工程
    # -------------------------------------------------
    train_data = load_local_data(dataset_name)
    if train_data is None: return

    target_col = DATASET_META[dataset_name]["target"]
    output_dir = f"experiments/{dataset_name}"
    
    # A. 計算權重
    weights = get_feature_importance(train_data, target_col)
    
    # B. [篩選邏輯] 刪除權重最低的 20% 欄位
    all_features = list(weights.keys())
    # 排序：權重由小到大 (為了切出後段班)
    sorted_features = sorted(all_features, key=lambda k: weights[k])
    
    n_drop = int(len(sorted_features) * 0.20)
    
    if n_drop > 0:
        drop_cols = sorted_features[:n_drop]
        # 保護 Target 不被刪除
        if target_col in drop_cols:
            drop_cols.remove(target_col)
            
        logging.info(f"[{dataset_name}] Dropping bottom 20% ({len(drop_cols)} cols).")
        train_data = train_data.drop(columns=drop_cols)
        
        # 更新權重字典
        for col in drop_cols:
            del weights[col]
    else:
        logging.info(f"[{dataset_name}] Dataset features too few to drop 20%.")

    # -------------------------------------------------
    # [New] 計算自適應 K 值 (Adaptive K)
    # -------------------------------------------------
    adaptive_k = get_adaptive_k(train_data)

    # -------------------------------------------------
    # 2. 模型初始化 (Graph-Enhanced GReaT)
    # -------------------------------------------------
    checkpoint_dir = os.path.join(output_dir, "checkpoint")
    model = GReaT(
        llm='distilgpt2',       
        batch_size=BATCH_SIZE,           
        epochs=EPOCHS,             
        experiment_dir=checkpoint_dir
    )

    metrics = {}

    # -------------------------------------------------
    # 3. 訓練階段 (監控效率)
    # -------------------------------------------------
    logging.info(f"[{dataset_name}] Start Training (Adaptive K={adaptive_k}, Hard Sort)...")
    train_monitor = EfficiencyMonitor()
    
    train_monitor.start()
    model.fit(
        train_data, 
        use_graph=True, 
        graph_neighbors=adaptive_k, 
        gnn_hidden_dim=128,  # 加大 GNN 維度
        feature_weights=weights,
        is_hard_sorting=True,
        pretrain_epochs=20   # [New] 開啟對齊預訓練
    )
    train_time = train_monitor.stop()
    
    metrics['train_time_total_sec'] = train_time
    metrics['train_time_per_epoch_sec'] = train_time / EPOCHS
    metrics['train_max_gpu_mb'] = train_monitor.max_gpu_mem
    metrics['graph_neighbors_k'] = adaptive_k 
    logging.info(f"[{dataset_name}] Training Done. Time: {train_time:.2f}s")

    # -------------------------------------------------
    # 4. 生成階段 (監控效率)
    # -------------------------------------------------
    n_synth = len(train_data)
    logging.info(f"[{dataset_name}] Generating {n_synth} samples...")
    
    sample_monitor = EfficiencyMonitor()
    
    sample_monitor.start()
    synthetic_data = model.sample(
        n_samples=n_synth,
        temperature=0.7,    # [Note] 因為資料已經歸一化，0.7 是安全且具多樣性的
        device=DEVICE,      
        max_length=1024      
    )
    sample_time = sample_monitor.stop()
    
    metrics['sampling_time_total_sec'] = sample_time
    metrics['sampling_throughput_samples_per_sec'] = n_synth / sample_time if sample_time > 0 else 0
    metrics['sampling_max_gpu_mb'] = sample_monitor.max_gpu_mem
    
    # -------------------------------------------------
    # 5. 總結與存檔
    # -------------------------------------------------
    metrics['total_experiment_time_sec'] = train_time + sample_time
    metrics['n_features_kept'] = train_data.shape[1]
    
    # 存檔 1: 合成資料
    synth_path = os.path.join(output_dir, "synthetic.csv")
    synthetic_data.to_csv(synth_path, index=False)
    
    # 存檔 2: 效率指標 (CSV - 機器讀)
    metric_df = pd.DataFrame([metrics])
    metric_csv_path = os.path.join(output_dir, "efficiency_metrics.csv")
    metric_df.to_csv(metric_csv_path, index=False)

    # 存檔 3: 效率報告 (TXT - 人類讀)
    metric_txt_path = os.path.join(output_dir, "efficiency_report.txt")
    save_metrics_to_txt(dataset_name, metrics, metric_txt_path)
    
    logging.info(f"[{dataset_name}] Experiment Finished. Report saved to {metric_txt_path}")
    print("="*60)
    
    # [New] 清理記憶體，防止多資料集循環時 OOM
    # 
    del model
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    print(f"Starting Efficiency-Aware Experiment on {len(TARGET_DATASETS)} Datasets...")
    
    for ds_name in TARGET_DATASETS:
        try:
            run_experiment(ds_name)
        except Exception as e:
            logging.error(f"Critical Failure in {ds_name}: {str(e)}")
            # 發生錯誤也要清理記憶體
            gc.collect()
            torch.cuda.empty_cache()
            continue