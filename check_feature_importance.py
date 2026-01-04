# filename: check_feature_importance.py
import os
import logging
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder

# 設置 Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==========================================
# 1. 實驗設定
# ==========================================
# 確保這裡的路徑與您的環境一致
ROOT_DIR = "experiments" 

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

# ==========================================
# 2. 核心分析邏輯 (與 run_experiment.py 保持完全一致)
# ==========================================
def get_feature_importance(df: pd.DataFrame, target_col: str) -> dict:
    # 複製 run_experiment.py 的邏輯以確保一致性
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

    # 判斷分類或回歸
    is_classification = (df[target_col].nunique() < 50) or (df[target_col].dtype == 'object')
    
    if is_classification:
        model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    else:
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        
    model.fit(X, y)
    
    importances = model.feature_importances_
    feature_names = X.columns
    weights = dict(zip(feature_names, importances))
    
    # 確保 Target 權重最大，不會被刪除
    weights[target_col] = 10.0 
    
    return weights

# ==========================================
# 3. 分析與預覽流程
# ==========================================
def run_analysis_only(dataset_name):
    # 1. 檢查設定
    meta = DATASET_META.get(dataset_name)
    if not meta: return

    dataset_dir = os.path.join(ROOT_DIR, dataset_name)
    train_path = os.path.join(dataset_dir, "real_train.csv")
    
    if not os.path.exists(train_path):
        logging.error(f"[{dataset_name}] 'real_train.csv' not found. Skipping.")
        return

    # 2. 讀取資料
    try:
        train_data = pd.read_csv(train_path)
    except Exception as e:
        logging.error(f"[{dataset_name}] Failed to read csv: {e}")
        return

    target_col = meta["target"]
    if target_col not in train_data.columns:
        logging.error(f"[{dataset_name}] Target '{target_col}' not found.")
        return

    logging.info(f"[{dataset_name}] Analyzing Feature Importance (Target: {target_col})...")

    # 3. 計算權重
    weights = get_feature_importance(train_data, target_col)
    
    # 4. [模擬] 刪除 20% 邏輯
    all_features = list(weights.keys())
    # 依照權重由小到大排序 (Low -> High)
    sorted_features = sorted(all_features, key=lambda k: weights[k])
    
    n_total = len(sorted_features)
    n_drop = int(n_total * 0.20)
    
    # 標記哪些會被刪除
    drop_set = set(sorted_features[:n_drop])
    if target_col in drop_set: 
        drop_set.remove(target_col) # 保護 Target

    # -----------------------------------------------------------
    # 存檔與顯示
    # -----------------------------------------------------------
    # 建立 DataFrame 方便檢視
    data = []
    for feat, w in weights.items():
        status = "DROP" if feat in drop_set else "KEEP"
        data.append({"Feature": feat, "Importance": w, "Status": status})
    
    result_df = pd.DataFrame(data)
    # 依照 Status (DROP 先) 和 Importance 排序，方便觀察邊界
    result_df = result_df.sort_values(by=['Importance'], ascending=True)
    
    # 1. 存檔
    weight_save_path = os.path.join(dataset_dir, "feature_weights_check.csv")
    result_df.to_csv(weight_save_path, index=False)
    
    # 2. 顯示結果
    print(f"\n>>> [{dataset_name}] Feature Selection Preview (Drop {n_drop}/{n_total} cols)")
    print("-" * 60)
    # 印出被刪除的 (紅色警告感)
    dropped_df = result_df[result_df['Status'] == 'DROP']
    if not dropped_df.empty:
        print(f"[WILL DROP]:\n{dropped_df[['Feature', 'Importance']].to_string(index=False)}")
    else:
        print("[WILL DROP]: None (Dataset too small)")
        
    print("-" * 20)
    # 印出保留的權重最低前 3 名 (邊界檢查)
    kept_df = result_df[result_df['Status'] == 'KEEP'].head(3)
    print(f"[KEPT - Lowest Weights]:\n{kept_df[['Feature', 'Importance']].to_string(index=False)}")
    print("=" * 60 + "\n")

# ==========================================
# 4. 主程式執行
# ==========================================
if __name__ == "__main__":
    target_datasets = [
        "breast_cancer", "heart_cleveland", "pima_diabetes", 
        "mammographic_mass", "ilpd", "heart_failure_clinical_records", 
        "german_credit", "parkinsons", "heart_statlog", "australian_credit"
    ]

    print(f"Starting Feature Importance Check on {len(target_datasets)} Datasets...")
    
    for ds_name in target_datasets:
        run_analysis_only(ds_name)