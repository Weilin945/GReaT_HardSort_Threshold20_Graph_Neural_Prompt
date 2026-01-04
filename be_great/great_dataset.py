import random
import typing as tp
import numpy as np
import torch

from datasets import Dataset
from dataclasses import dataclass
from transformers import DataCollatorWithPadding


class GReaTDataset(Dataset):
    """GReaT Dataset
    Combines:
    1. Feature Permutation (Hard/Soft Sorting)
    2. Graph Node Indexing (for Relational GNN)
    """

    def set_tokenizer(self, tokenizer, float_precision=None):
        self.tokenizer = tokenizer
        self.float_precision = float_precision
        self.feature_weights = None
        self.is_hard_sorting = False 

    def set_feature_weights(self, weights: dict):
        """Set importance weights for each feature."""
        self.feature_weights = weights

    def set_hard_sorting(self, enabled: bool):
        """Enable or disable hard sorting (deterministic order)."""
        self.is_hard_sorting = enabled

    def _format_value(self, value):
        if isinstance(value, (float, np.floating)) and self.float_precision is not None:
            formatted_value_str = f"{value:.{self.float_precision}f}"
            if '.' in formatted_value_str:
                formatted_value_str = formatted_value_str.rstrip('0').rstrip('.')
            return formatted_value_str
        return str(value).strip()

    def _getitem(
        self, key: tp.Union[int, slice, str], decoded: bool = True, **kwargs
    ) -> tp.Union[tp.Dict, tp.List]:
        row = self._data.fast_slice(key, 1)
        col_names = row.column_names
        num_cols = row.num_columns

        # --- [Logic 1] Column Permutation (Sorting) ---
        if self.feature_weights:
            # 取得權重陣列
            weights = np.array([self.feature_weights.get(name, 1.0) for name in col_names])
            
            if self.is_hard_sorting:
                # [Hard Sort] 權重大的排前面 (Descending)
                shuffle_idx = np.argsort(-weights).tolist()
            else:
                # [Soft Sort] 加權隨機
                weight_sum = weights.sum()
                probs = weights / weight_sum if weight_sum > 0 else np.ones(num_cols) / num_cols
                shuffle_idx = np.random.choice(range(num_cols), size=num_cols, replace=False, p=probs).tolist()
        else:
            # [Random] 純隨機
            shuffle_idx = list(range(num_cols))
            random.shuffle(shuffle_idx)
        # ---------------------------------------------

        shuffled_text = ", ".join(
            [
                "%s is %s"
                % (row.column_names[i], self._format_value(row.columns[i].to_pylist()[0]))
                for i in shuffle_idx
            ]
        )
        tokenized_text = self.tokenizer(shuffled_text, padding=True)
        
        # --- [Logic 2] Graph Node Index Injection ---
        # 為了讓 GNN 知道這是哪一筆資料，我們回傳原始的 row index
        if isinstance(key, int):
            tokenized_text["node_idx"] = [key]
        elif isinstance(key, str):
            tokenized_text["node_idx"] = [int(key)]
        
        return tokenized_text

    def __getitems__(self, keys: tp.Union[int, slice, str, list]):
        if isinstance(keys, list):
            return [self._getitem(key) for key in keys]
        else:
            return self._getitem(keys)


@dataclass
class GReaTDataCollator(DataCollatorWithPadding):
    def __call__(self, features: tp.List[tp.Dict[str, tp.Any]]):
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        batch["labels"] = batch["input_ids"].clone()
        
        # 處理 node_idx (堆疊成 Tensor)
        if "node_idx" in features[0]:
            node_indices = [f["node_idx"][0] for f in features]
            batch["node_idx"] = torch.tensor(node_indices, dtype=torch.long)
            
        return batch