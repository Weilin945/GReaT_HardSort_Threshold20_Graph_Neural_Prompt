import warnings
import json
import typing as tp
import logging
import re
import random
import os
import copy
import joblib

import fsspec
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, TrainerCallback

from be_great.great_dataset import GReaTDataset, GReaTDataCollator
from be_great.great_trainer import GReaTTrainer
from be_great.great_utils import _array_to_dataframe

# 引入 Rel-GReaT 的核心 GNN 模組
from .relational_modules import GraphBuilder, RelationalGNN, RelationalLLMWrapper

class RandomConditionalColumnCallback(TrainerCallback):
    def __init__(self, model, dataframe):
        self.model = model
        self.dataframe = dataframe
        
    def on_epoch_end(self, args, state, control, **kwargs):
        if hasattr(self.model, 'columns') and self.model.columns:
            random_column = random.choice(self.model.columns)
            self.model._update_conditional_information(self.dataframe, random_column)
            logging.info(f"Changed conditional column to: {random_column}")
        return control


class GReaT:
    def __init__(
        self,
        llm: str,
        experiment_dir: str = "trainer_great",
        epochs: int = 100,
        batch_size: int = 8,
        float_precision: tp.Optional[int] = None,
        **train_kwargs,
    ):
        self.llm = llm
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.llm)
        self.experiment_dir = experiment_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_hyperparameters = {"save_safetensors": False, **train_kwargs}

        self.columns = None
        self.feature_weights = None
        self.is_hard_sorting = False
        self.target_indices = {} 
        self.original_df = None 
        
        # [Custom Quantizer]
        self.bin_mapper = {} 
        self.num_bins = 100

    def fit(
        self,
        data: tp.Union[pd.DataFrame, np.ndarray],
        column_names: tp.Optional[tp.List[str]] = None,
        use_graph: bool = True,
        graph_neighbors: int = 7,
        gnn_hidden_dim: int = 128,
        feature_weights: tp.Optional[dict] = None,
        is_hard_sorting: bool = True,
        pretrain_epochs: int = 20,
        random_conditional_col: bool = True,
    ) -> GReaTTrainer:
        
        # 1. 數據載入 (原始數值)
        if isinstance(data, pd.DataFrame):
            df_raw = data.copy()
        else:
            df_raw = _array_to_dataframe(data, columns=column_names)
        
        self.original_df = df_raw.copy()
        print(f"🔍 Raw Data Preview:\n{df_raw.head(3)}")

        # 2. [Custom Quantization]
        df_text = df_raw.copy()
        num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
        if 'target' in num_cols: num_cols.remove('target') 
        
        print(f"🧩 Custom Discretization (qcut) for {len(num_cols)} columns...")
        
        for col in num_cols:
            try:
                # 使用 qcut 切分
                # duplicates='drop' 自動處理大量重複值 (如 0)
                bins, boundaries = pd.qcut(df_raw[col], q=self.num_bins, labels=False, retbins=True, duplicates='drop')
                
                # 建立 Bin -> Median 映射表
                col_mapper = {}
                temp_df = pd.DataFrame({'val': df_raw[col], 'bin': bins})
                bin_medians = temp_df.groupby('bin')['val'].median()
                
                for bin_id, median_val in bin_medians.items():
                    col_mapper[int(bin_id)] = median_val
                
                self.bin_mapper[col] = col_mapper
                
                # 轉為字串 Bin ID
                df_text[col] = bins.astype(str)
                
            except Exception as e:
                print(f"⚠️ Warning: Failed to quantize column '{col}': {e}. Treating as categorical.")
                df_text[col] = df_text[col].astype(str)

        self.columns = df_text.columns.to_list()
        self.feature_weights = feature_weights
        self.is_hard_sorting = is_hard_sorting
        self.tokenizer.column_names = self.columns

        if 'target' in df_raw.columns:
            unique_targets = sorted(df_raw['target'].unique())
            for t in unique_targets:
                self.target_indices[int(t)] = df_raw.index[df_raw['target'] == t].tolist()

        # --- GNN 建構 (使用原始數值) ---
        if use_graph:
            print(f"🕸️ Building Relational Graph using ORIGINAL NUMERICAL data...")
            graph_builder = GraphBuilder(k_neighbors=graph_neighbors)
            graph_data = graph_builder.fit_build(df_raw) 
            
            if not isinstance(self.model, RelationalLLMWrapper):
                print("🔄 Initializing Relational GNN Adapter...")
                gnn = RelationalGNN(graph_data.x.shape[1], gnn_hidden_dim, self.model.config.n_embd)
                self.model = RelationalLLMWrapper(self.model, gnn, graph_data)
                if torch.cuda.is_available(): self.model = self.model.cuda()

        # --- LLM Dataset ---
        great_ds = GReaTDataset.from_pandas(df_text) 
        great_ds.set_tokenizer(self.tokenizer)
        if feature_weights:
            great_ds.set_feature_weights(feature_weights)
            great_ds.set_hard_sorting(is_hard_sorting)

        # Stage 1: Alignment
        if use_graph and pretrain_epochs > 0:
            print(f"🚀 STAGE 1: ALIGNMENT PRETRAINING")
            self.model.freeze_llm_for_alignment()
            pretrain_args = TrainingArguments(os.path.join(self.experiment_dir, "align"), num_train_epochs=pretrain_epochs, 
                                             per_device_train_batch_size=self.batch_size, remove_unused_columns=False,
                                             learning_rate=1e-3, save_safetensors=False, report_to=[])
            GReaTTrainer(self.model, pretrain_args, train_dataset=great_ds, tokenizer=self.tokenizer, 
                         data_collator=GReaTDataCollator(self.tokenizer)).train()
            self.model.unfreeze_llm()
        
        # Stage 2: Fine-Tuning
        print(f"🚀 STAGE 2: GENERATION FINE-TUNING")
        training_args = TrainingArguments(self.experiment_dir, num_train_epochs=self.epochs, 
                                         per_device_train_batch_size=self.batch_size, remove_unused_columns=False, 
                                         **self.train_hyperparameters)
        
        callbacks = []
        if random_conditional_col:
            callbacks.append(RandomConditionalColumnCallback(self, df_text))

        trainer = GReaTTrainer(self.model, training_args, train_dataset=great_ds, tokenizer=self.tokenizer, 
                               data_collator=GReaTDataCollator(self.tokenizer), callbacks=callbacks)
        trainer.train()
        return trainer

    def sample(
        self,
        n_samples: int,
        temperature: float = 0.7, 
        device: str = "cuda",
        max_length: int = 512,
        **kwargs
    ) -> pd.DataFrame:
        
        self.model.eval()
        self.model.to(device)

        if self.is_hard_sorting and self.feature_weights:
            columns = sorted(self.columns, key=lambda x: self.feature_weights.get(x, 0), reverse=True)
        else:
            columns = self.columns

        # GNN Forward
        if isinstance(self.model, RelationalLLMWrapper):
            with torch.no_grad():
                all_struct_embeds = self.model.gnn(self.model.graph_x, self.model.graph_edge_index)
                
                # Distribution Matching
                all_struct_embeds = (all_struct_embeds - all_struct_embeds.mean()) / (all_struct_embeds.std() + 1e-6)
                all_struct_embeds = all_struct_embeds * self.model.wte_std + self.model.wte_mean

                n_classes = len(self.target_indices)
                samples_per_class = n_samples // n_classes
                final_indices = []
                for c in sorted(self.target_indices.keys()):
                    final_indices.extend(random.choices(self.target_indices[c], k=samples_per_class))
                while len(final_indices) < n_samples:
                    final_indices.append(random.choice(list(range(len(self.original_df)))))
                random.shuffle(final_indices)
                
                raw_embeds = all_struct_embeds[torch.tensor(final_indices, device=device)]
                prompt_embeds = raw_embeds + torch.randn_like(raw_embeds) * 0.005 
        else:
            prompt_embeds = torch.zeros(n_samples, self.model.config.n_embd, device=device)
            final_indices = random.choices(list(range(len(self.original_df))), k=n_samples)

        wte = self.model.llm.get_input_embeddings() if not hasattr(self.model.llm, 'transformer') else self.model.llm.transformer.wte
        wte_matrix = self.model.llm.get_input_embeddings().weight

        bos_token_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id else self.tokenizer.eos_token_id
        bos_embeds = wte(torch.tensor([bos_token_id], device=device)).unsqueeze(0).repeat(n_samples, 1, 1)
        prompt_embeds = torch.cat([prompt_embeds.unsqueeze(1), bos_embeds], dim=1) 

        fallback_counter = {col: 0 for col in columns} 
        total_attempts = 0
        total_failures = 0

        data_list = []
        print(f"🚀 Generating with Custom Quantization...")
        
        comma_token_id = self.tokenizer.encode(",")[0]

        for idx in tqdm(range(n_samples), desc="Sampling Rows"):
            current_embeds = prompt_embeds[idx].unsqueeze(0) 
            text_history = "" 
            row_data = {}

            # --- GNN Probe ---
            if idx == 0 and isinstance(self.model, RelationalLLMWrapper):
                gnn_vec = prompt_embeds[idx, 0].unsqueeze(0)
                print(f"\n{'='*20} 🕵️ GNN PROBE {'='*20}")
                print(f"Stats: Mean={gnn_vec.mean():.4f}, Std={gnn_vec.std():.4f}")
                with torch.no_grad():
                    logits = torch.matmul(gnn_vec, wte_matrix.T)
                    top_k = torch.topk(logits, k=5).indices[0]
                    words = [self.tokenizer.decode([i]) for i in top_k]
                print(f"Semantics: {words}")
                print(f"{'='*50}\n")
            
            for col_idx, col in enumerate(columns):
                total_attempts += 1
                
                # Prompt
                if col in self.bin_mapper:
                     max_bin = max(self.bin_mapper[col].keys())
                     prefix_str = f"The value of {col} (bin 0-{max_bin}) is "
                else:
                     prefix_str = f"The value of {col} is "
                
                if col_idx > 0:
                    prefix_str = " , " + prefix_str

                prefix_ids = self.tokenizer(prefix_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                prefix_embeds = wte(prefix_ids)
                current_embeds = torch.cat([current_embeds, prefix_embeds], dim=1)
                
                valid_val = None
                temp_schedule = [temperature, 0.5, 0.1]
                
                # --- Generation ---
                for attempt, temp in enumerate(temp_schedule):
                    with torch.no_grad():
                        outputs = self.model.llm.generate(
                            inputs_embeds=current_embeds,
                            max_new_tokens=5, 
                            do_sample=True,
                            temperature=temp,
                            top_k=50,
                            eos_token_id=comma_token_id, 
                            pad_token_id=self.tokenizer.eos_token_id
                        )
                    new_tokens = outputs[0] 
                    gen_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                    clean_text = re.sub(r"[^0-9]", "", gen_text.replace(col, "").replace("is", ""))
                    
                    if clean_text.isdigit():
                        valid_val = clean_text 
                        break

                # --- Rescue ---
                if valid_val is None:
                    rescue_inputs = self.tokenizer(text_history + prefix_str, return_tensors="pt").input_ids.to(device)
                    with torch.no_grad():
                        rescue_out = self.model.llm.generate(
                            input_ids=rescue_inputs, 
                            max_new_tokens=5,
                            do_sample=True,
                            temperature=0.1,
                            eos_token_id=comma_token_id,
                            pad_token_id=self.tokenizer.eos_token_id
                        )
                    clean_res = re.sub(r"[^0-9]", "", self.tokenizer.decode(rescue_out[0, rescue_inputs.shape[1]:]).strip())
                    if clean_res.isdigit(): valid_val = clean_res

                # --- Fail-safe & Lookup ---
                final_val = None
                
                if valid_val is not None:
                    if col in self.bin_mapper:
                        bin_id = int(valid_val)
                        mapper = self.bin_mapper[col]
                        # 安全查找
                        if bin_id in mapper:
                            final_val = mapper[bin_id]
                        else:
                            # 找最近的 Bin
                            closest_bin = min(mapper.keys(), key=lambda k: abs(k-bin_id))
                            final_val = mapper[closest_bin]
                    else:
                         final_val = valid_val

                if final_val is None:
                    fallback_counter[col] += 1
                    total_failures += 1
                    # 補中位數
                    if col in self.bin_mapper:
                         mid_bin = list(self.bin_mapper[col].keys())[len(self.bin_mapper[col])//2]
                         final_val = self.bin_mapper[col][mid_bin]
                         valid_val = str(mid_bin)
                    else:
                         final_val = 0
                         valid_val = "0"

                # 準備下一次輸入
                val_ids = self.tokenizer(valid_val, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                current_embeds = torch.cat([current_embeds, wte(val_ids)], dim=1)
                
                text_history += f"{prefix_str}{valid_val}"
                
                # 存入結果
                try:
                    if col != 'target':
                        row_data[col] = float(final_val)
                    else:
                        row_data[col] = int(float(final_val))
                except:
                    row_data[col] = final_val

            data_list.append(row_data)

        df_gen = pd.DataFrame(data_list)[self.columns]
        
        # [New] Percentile Clipping (99% 分位數鉗制)
        # 用來消除反轉後的極端值 (e.g. 330000)
        print("🔧 Applying Percentile Clipping to remove outliers...")
        num_cols = self.original_df.select_dtypes(include=[np.number]).columns.tolist()
        if 'target' in num_cols: num_cols.remove('target')
        
        for col in num_cols:
            if col in df_gen.columns:
                # 計算原始數據的 0.1% 和 99.9% 分位數
                # 這比 min/max 更穩健，能過濾掉訓練數據本身的噪聲
                lower = self.original_df[col].quantile(0.001)
                upper = self.original_df[col].quantile(0.999)
                
                # 鉗制
                df_gen[col] = np.clip(df_gen[col], lower, upper)

        print("\n" + "="*50)
        print("🔍 GENERATION ROBUSTNESS REPORT")
        print("="*50)
        print(f"Total Fields Generated: {total_attempts}")
        print(f"Total Fallback Events: {total_failures}")
        print(f"Overall Failure Rate: {(total_failures/total_attempts)*100:.2f}%")
        print("="*50 + "\n")

        return df_gen

    def save(self, path: str):
        if not os.path.exists(path): os.makedirs(path)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        # 保存 bin_mapper
        joblib.dump(self.bin_mapper, os.path.join(path, "bin_mapper.pkl"))
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump({
                "llm": self.llm, 
                "columns": self.columns, 
                "target_indices": self.target_indices,
                "is_hard_sorting": self.is_hard_sorting,
                "feature_weights": self.feature_weights
            }, f)

    def _update_column_information(self, df: pd.DataFrame):
        self.columns = df.columns.to_list()

    def _update_conditional_information(self, df: pd.DataFrame, conditional_col: tp.Optional[str] = None):
        self.conditional_col = conditional_col if conditional_col else df.columns[-1]