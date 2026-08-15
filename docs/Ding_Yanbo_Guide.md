# 丁彥博指導方案：CNN 平行於 FNO 的實現路徑

## 目標
在現有 CNN 成功的基礎上（N=64/128 clean MAE≈0.36°），完成：
1. **N=1024 的 CNN 實驗**
2. **與 FNO 的公平對比**
3. **為後續 SVD 前處理、通道障礙等實驗做好代碼準備**

---

## 一、現狀評估

### CNN 已成功的關鍵因素（推測）

從 6 月底的失敗（MAE≈89°）到 7 月底的成功（MAE≈0.36°），最可能的改變：

| 可能原因 | 驗證方法 | 重要性 |
|---------|---------|--------|
| **損失函數改為 circular loss** | 檢查 `val_loss` 欄位名稱 | ★★★ |
| **標籤從 unwrapped 改為 wrapped phase** | 檢查 label_semantics | ★★★ |
| **輸入從 amplitude 改為 complex (real+imag)** | 檢查 input_fingerprint | ★★ |
| **正確的資料歸一化** | 檢查 normalization_fingerprint | ★★ |

**建議**：請丁彥博確認以上細節，並記錄在實驗日誌中。這對重現性和後續 N=1024 實驗至關重要。

---

## 二、N=1024 實驗規劃

### 2.1 預期挑戰

| 挑戰 | 具體問題 | 解決方案 |
|------|---------|---------|
| **訓練時間過長** | N=128 已需 ~7 小時，N=1024 可能需要 50+ 小時 | 減少 epochs（先用 30-50 驗證），或使用更強的 GPU |
| **模型容量不足** | 當前 75K 參數對 N=128 已經提升有限 | 增加模型深度/寬度至 500K-2M 參數 |
| **記憶體不足** | N=1024 的 batch 可能無法放入 GPU | 減小 batch_size（16 或 8）或使用梯度累積 |
| **輸入維度不匹配** | CNN 的 kernel size 和 stride 可能需要調整 | 使用 adaptive pooling 或調整網絡結構 |

### 2.2 建議模型架構調整

當前模型（推測）：
```
Input: (batch, C, N) 或 (batch, C, N, N)
→ Conv layers → Flatten → FC → Output: (batch, N)
```

N=1024 建議架構：
```
Input: (batch, C, 1024) 或 (batch, C, 32, 32)
→ Conv1d/Conv2d (channels: 32→64→128→256)
→ Global Average Pooling 或 Adaptive Pooling
→ FC layers (1024→512→1024)
→ Output: wrapped phase (batch, 1024)
```

**關鍵點**：
- 使用 **dilated convolution** 或 **stride > 1** 來擴大感受野
- 或直接使用 **Fully Convolutional Network (FCN)** 架構
- 輸出層使用 `tanh` + `π` 來限制相位在 [-π, π]

### 2.3 訓練策略

| 階段 | Epochs | 學習率 | 目的 |
|------|--------|--------|------|
| 快速驗證 | 20-30 | 1e-3 | 確認模型能學到東西 |
| 完整訓練 | 100 | 1e-3 → 1e-4 | 收斂到最佳精度 |
| 微調 | 50 | 1e-4 → 1e-5 | 進一步提升精度 |

**建議**：先用 N=256 做中間驗證（訓練時間約 10 小時），確認架構有效後再跑 N=1024。

---

## 三、與 FNO 的公平對比方案

### 3.1 需要統一的條件

| 項目 | 建議統一標準 | 備註 |
|------|-------------|------|
| **訓練/驗證/測試集劃分** | 使用相同的 random seed 和比例 | 確保數據一致 |
| **評估指標** | wrapped MAE, wrapped RMSE, phase coherence | 都已實現 |
| **輸入特徵** | 相同的預處理（複數分離、歸一化等） | 關鍵！|
| **損失函數** | Circular loss (wrapped MSE) | 確保公平 |
| **噪聲模型** | 相同的 SNR 定義和加噪方式 | 避免差異 |

### 3.2 對比維度

| 維度 | CNN | FNO | 預期結果 |
|------|-----|-----|---------|
| **Clean MAE (N=64)** | 0.0063 rad | 待測 | FNO 可能更好 |
| **Clean MAE (N=128)** | 0.0049 rad | 待測 | FNO 可能更好 |
| **0dB MAE (N=64)** | 0.287 rad | 待測 | 可能接近 |
| **訓練時間 (N=64)** | ~1.4h | 待測 | CNN 可能更快 |
| **推論速度 (N=64)** | 1.65 ms | 待測 | CNN 可能更快 |
| **參數量 (N=64)** | 75K | 待測 | FNO 可能更多 |
| **Zero-shot SR** | ❌ 不支援 | ✅ 支援 | FNO 獨有優勢 |

---

## 四、SVD 前處理的實現思路

### 4.1 為什麼 SVD 有幫助？

RIS 通道矩陣 H 通常具有低秩結構（rank ≪ N）。通過 SVD：

```
H = U · Σ · V^H
```

其中 Σ 的奇異值通常快速衰減。只保留前 r 個奇異值：

```
H ≈ U_r · Σ_r · V_r^H
```

這樣可以：
1. **降噪**：濾除小奇異值對應的噪聲
2. **降維**：將 N×N 問題降為 r×r 問題
3. **加速**：訓練和推論都更快

### 4.2 SVD + CNN/FNO 的實現流程

```
Input: H (N×M complex)
↓
SVD: H = U·Σ·V^H
↓
保留前 r 個奇異值: H_r = U_r·Σ_r·V_r^H
↓
特徵提取: [U_r, Σ_r, V_r] 作為輸入特徵
↓
CNN/FNO: 預測 RIS 相位 θ
↓
Output: θ (N×1)
```

### 4.3 實現細節

- **r 的選擇**：可用交叉驗證選擇（例如 r = 4, 8, 16）
- **U_r 和 V_r 的處理**：實部和虛部分離，作為額外的輸入通道
- **Σ_r 的處理**：取對數後歸一化，作為全局特徵

---

## 五、通道加障礙的實現思路

### 5.1 場景定義

模擬 RIS 部分反射單元失效或被遮擋的情況：

```python
# 隨機遮擋 k 個 RIS 單元
obstacle_mask = torch.ones(N)
obstacle_indices = torch.randperm(N)[:k]
obstacle_mask[obstacle_indices] = 0

# 應用到通道
H_obstacle = H * obstacle_mask.unsqueeze(1)  # 遮擋列
```

### 5.2 實驗設計

| 實驗 | 遮擋比例 | 目的 |
|------|---------|------|
| 10% 遮擋 | k = 0.1N | 測試輕度故障 |
| 25% 遮擋 | k = 0.25N | 測試中度故障 |
| 50% 遮擋 | k = 0.5N | 測試嚴重故障 |

### 5.3 預期結果

- CNN 可能需要重新訓練（輸入分佈改變）
- FNO 可能具有更好的泛化能力（因為學習的是算子）

---

## 六、代碼架構建議

為了支持上述所有實驗，建議的代碼結構：

```
project/
├── data/
│   ├── load_dataset.py      # 統一的數據加載
│   ├── add_noise.py         # 噪聲添加
│   └── svd_preprocess.py    # SVD 前處理
├── models/
│   ├── cnn.py               # CNN 模型
│   ├── fno.py               # FNO 模型
│   └── base.py              # 基類（統一接口）
├── training/
│   ├── train_cnn.py         # CNN 訓練腳本
│   ├── train_fno.py         # FNO 訓練腳本
│   └── losses.py            # 損失函數（circular loss）
├── evaluation/
│   ├── metrics.py           # 評估指標
│   └── compare.py           # 模型對比腳本
└── experiments/
    ├── n64_clean.sh         # 實驗配置腳本
    ├── n1024_clean.sh
    └── with_obstacles.sh
```

---

## 七、時間規劃

| 週次 | 任務 | 負責人 | 預期產出 |
|------|------|--------|---------|
| Week 1 | N=256 快速驗證 + 模型調優 | 丁彥博 | N=256 結果 + 確定最終架構 |
| Week 2 | N=1024 完整實驗 | 丁彥博 | N=1024 結果 |
| Week 3 | SVD 前處理實驗 | 丁彥博 | SVD+CNN 結果 |
| Week 4 | 通道障礙實驗 | 丁彥博 | 障礙場景結果 |
| Week 5 | 與 FNO 公平對比 | 全組 | 對比報告 |

---

## 八、風險與對策

| 風險 | 可能性 | 對策 |
|------|--------|------|
| N=1024 訓練時間過長 | 高 | 先用 N=256 驗證；使用雲端 GPU |
| N=1024 精度不佳 | 中 | 增加模型容量；嘗試 SVD 降維 |
| XPU 記憶體不足 | 中 | 減小 batch_size；使用 gradient checkpointing |
| 與 FNO 對比不公平 | 中 | 嚴格統一數據和評估流程 |

---

*最後更新：2026-08-13*
