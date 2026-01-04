import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# 嘗試引入 PyG
try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
except ImportError:
    raise ImportError("Rel-GReaT requires torch_geometric. Please install via: pip install torch-geometric")

class GraphBuilder:
    """
    負責將 Tabular Data 轉換為 Graph Structure (Global Topology)。
    """
    def __init__(self, k_neighbors: int = 7):
        self.k = k_neighbors
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.scaler = StandardScaler()

    def fit_build(self, df: pd.DataFrame) -> Data:
        # 1. 預處理：將表格轉換為數值矩陣
        df_encoded = df.copy()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            df_encoded[cat_cols] = self.encoder.fit_transform(df[cat_cols])
        
        # 歸一化
        x_norm = self.scaler.fit_transform(df_encoded.values.astype(np.float32))
        
        # 2. 建構 k-NN 圖
        print(f"🕸️ Constructing k-NN Graph (k={self.k}) to capture global topology...")
        nbrs = NearestNeighbors(n_neighbors=self.k + 1, algorithm='ball_tree').fit(x_norm)
        distances, indices = nbrs.kneighbors(x_norm)

        # 3. 轉換為 PyG 格式
        src = np.repeat(np.arange(len(df)), self.k)
        dst = indices[:, 1:].flatten()
        
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        x = torch.tensor(x_norm, dtype=torch.float)

        return Data(x=x, edge_index=edge_index)


class RelationalGNN(nn.Module):
    """
    Relational GNN Encoder + Projector.
    升級版 Projector：使用 LayerNorm 確保輸出穩定性。
    """
    def __init__(self, input_dim: int, hidden_dim: int, llm_embed_dim: int):
        super().__init__()
        
        # --- GNN Encoder ---
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.act1 = nn.GELU()
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.act2 = nn.GELU()
        
        # --- Upgrade Projector (Better Normalization) ---
        # 移除了 Tanh，改用 LayerNorm + Linear 組合，讓數值分佈更自然
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2), # 內部歸一化
            nn.GELU(),
            nn.Linear(hidden_dim * 2, llm_embed_dim),
            nn.LayerNorm(llm_embed_dim)   # 輸出歸一化，為接下來的分佈對齊做準備
        )

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = self.act1(h)
        h = self.conv2(h, edge_index)
        h = self.act2(h)
        return self.projector(h)


class RelationalLLMWrapper(nn.Module):
    """
    將 GNN 與 LLM 結合的容器。
    包含：Modality Alignment (分佈對齊) 與 Manifold Anchoring。
    """
    def __init__(self, llm_model, gnn_model, graph_data):
        super().__init__()
        self.llm = llm_model
        self.gnn = gnn_model
        self.graph_x = graph_data.x
        self.graph_edge_index = graph_data.edge_index
        self.config = self.llm.config
        self.current_indices = None 
        
        # [Critical Fix] 統計 LLM Embedding 的分佈特性 (Mean, Std)
        # 這讓我們能將 GNN Embedding 強制縮放到與 LLM "視界" 相同的範圍
        with torch.no_grad():
            wte = self.llm.get_input_embeddings().weight
            self.wte_mean = wte.mean().item()
            self.wte_std = wte.std().item()
            print(f"📊 LLM WTE Stats - Mean: {self.wte_mean:.4f}, Std: {self.wte_std:.4f}")

    def freeze_llm_for_alignment(self):
        print("❄️  Backbone frozen: Only training GNN & Projector layer.")
        for param in self.llm.parameters():
            param.requires_grad = False
        for param in self.gnn.parameters():
            param.requires_grad = True

    def unfreeze_llm(self):
        print("🔥 Backbone unfrozen: Full model fine-tuning.")
        for param in self.llm.parameters():
            param.requires_grad = True

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        batch_size = inputs_embeds.shape[0]
        device = inputs_embeds.device
        
        # 1. 計算 GNN Embeddings
        if self.graph_x.device != device:
            self.graph_x = self.graph_x.to(device)
            self.graph_edge_index = self.graph_edge_index.to(device)
            self.gnn = self.gnn.to(device)
            
        all_graph_embeds = self.gnn(self.graph_x, self.graph_edge_index)
        
        # 2. [Distribution Matching] 強制對齊分佈
        # 將 GNN 輸出標準化 (Z-score)，然後平移縮放到 LLM WTE 的空間
        all_graph_embeds = (all_graph_embeds - all_graph_embeds.mean()) / (all_graph_embeds.std() + 1e-6)
        all_graph_embeds = all_graph_embeds * self.wte_std + self.wte_mean
        
        # 3. 選取 Batch 對應的 Embedding
        # (訓練時隨機選取作為 Anchoring 練習)
        random_indices = torch.randint(0, len(self.graph_x), (batch_size,), device=device)
        batch_graph_embeds = all_graph_embeds[random_indices].unsqueeze(1) # [batch, 1, hidden]

        # 4. 融合
        combined_embeds = torch.cat([batch_graph_embeds, inputs_embeds], dim=1)
        
        if attention_mask is not None:
            pad = torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)
            attention_mask = torch.cat([pad, attention_mask], dim=1)
            
        if labels is not None:
            ignore = torch.full((batch_size, 1), -100, device=device, dtype=labels.dtype)
            labels = torch.cat([ignore, labels], dim=1)

        return self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs
        )

    def generate(self, *args, **kwargs):
        return self.llm.generate(*args, **kwargs)

    def save_pretrained(self, path):
        self.llm.save_pretrained(path)