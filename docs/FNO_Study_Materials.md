# Xue 昕然 & 李浩銘：FNO 學習材料清單

## 目標
完整理解 Fourier Neural Operator (FNO) 的數學推導，能夠從頭實現一個 FNO，並理解其在 RIS 信道估計中的應用。

---

## 一、必讀教科書 / 論文（按優先級排序）

### ★★★ 最高優先級（必讀）

1. **原始 FNO 論文（2021）**
   - 標題：*Fourier Neural Operator for Parametric Partial Differential Equations*
   - 作者：Zongyi Li, Nikola Kovachki, et al.
   - 發表：ICLR 2021
   - 連結：https://arxiv.org/abs/2010.08895
   - **重點章節**：
     - §3.1: Neural Operator 的一般框架
     - §3.2: Fourier Neural Operator 的具體架構
     - §3.3: 從圖神經網路到神經算子的推導
     - §4: 實驗設置和結果
   - **學習目標**：理解為什麼要在傅立葉空間做卷積、mode truncation 的作用、FNO 的網絡架構圖

2. **Neural Operator 綜述（2023）**
   - 標題：*Neural Operator: Learning Maps Between Function Spaces*
   - 作者：Nikola Kovachki, Zongyi Li, et al.
   - 連結：https://arxiv.org/abs/2108.08481
   - **重點章節**：
     - §2: Operator Learning 問題的數學表述
     - §3: 不同類型的 Neural Operator（FNO, DeepONet, GNO）
     - §4: 理論保證（universal approximation）
   - **學習目標**：理解 operator learning 與普通 function approximation 的區別

### ★★ 高優先級（推薦閱讀）

3. **FNO 改進版（2021, GEA-UC Irvine）**
   - 標題：*Fourier Neural Operator with Learned Deformations for PDEs on General Geometries*
   - 連結：https://arxiv.org/abs/2207.05209
   - **重點**：如何將 FNO 擴展到非均勻網格

4. **FNO 在 RIS/通信中的應用**
   - 搜索關鍵詞："FNO channel estimation", "neural operator MIMO", "RIS deep learning"
   - 建議從 IEEE Xplore 搜索近期（2023-2025）論文

---

## 二、影片教學（YouTube / Bilibili）

### English Resources (YouTube)

| 資源 | 連結 | 時長 | 難度 | 備註 |
|------|------|------|------|------|
| **Steve Brunton: FNO Lecture** | https://www.youtube.com/watch?v=IaSfuTnsqpE | ~18 min | 中等 | ★ 強烈推薦，從物理直覺解釋 FNO |
| **Steve Brunton: Physics-Informed ML Playlist** | https://www.youtube.com/playlist?list=PLMrJAkhIeNNQ0BaEikLzD5FK4fZkMW5TC | 多集 | 入門→進階 | 完整學習路徑 |
| **Karniadakis: DeepONet & Neural Operators** | Search "Karniadakis DeepONet tutorial" | ~1 hr | 中等 | DeepONet 發明人親自講解 |
| **FNO Paper Explained (AI Explained)** | Search "Fourier Neural Operator explained" | ~15 min | 入門 | 快速理解核心概念 |
| **Neural Operators Course (TUM)** | https://github.com/yaohua32/DL4PDEs-2025 | 課程 | 入門→進階 | 慕尼黑工業大學 2025 課程，含程式碼 |

### 中文資源 (Bilibili)

| 資源 | 搜索關鍵詞 | 備註 |
|------|-----------|------|
| **傅立葉神經算子** | bilibili 搜索 "傅立葉神經算子" 或 "FNO 講解" | 目前 B 站上 FNO 專門講解較少 |
| **神經網路微分方程** | 搜索 "神經網絡解微分方程" | 相關內容較多 |
| **傅立葉變換直觀理解** | 搜索 "傅立葉變換 直觀" | 3Blue1Brown 中文翻譯版 |

**建議**：若 B 站資源不足，優先看 Steve Brunton 的 YouTube 影片（可開啟自動翻譯字幕）。

---

## 三、程式碼實現（ Hands-on ）

### 官方實現

| 資源 | 連結 | 說明 |
|------|------|------|
| **FNO 官方 PyTorch 實現** | https://github.com/neural-operator/fourier_neural_operator | 原始論文作者提供的代碼 |
| **neuraloperator 套件** | `pip install neuraloperator` | 最完整的 FNO 實現庫 |
| **TUM 課程程式碼** | https://github.com/yaohua32/DL4PDEs-2025 | 含 FNO 實作練習 |

### 推薦練習順序

1. **第一步**：跑通 FNO 官方範例（Burgers' equation）
   - 理解輸入/輸出格式
   - 觀察 Fourier layer 的具體實現
   - 調整 `modes` 參數，觀察對結果的影響

2. **第二步**：實現簡化版 FNO（從頭寫）
   - 只用 torch.fft 實現一個 Fourier layer
   - 不用任何現成庫
   - 目標：理解 `torch.fft.rfft` 和 `torch.fft.irfft` 的用法

3. **第三步**：應用到 RIS 問題
   - 輸入：通道矩陣 H (N×M 或 N×N)
   - 輸出：RIS 相位配置 θ (N×1 或 N×N)
   - 關鍵：理解如何用 FNO 做「矩陣→向量」的映射

---

## 四、關鍵數學概念（需自學）

### 4.1 前置知識（若不熟悉需補）

| 概念 | 推薦資源 | 重要性 |
|------|---------|--------|
| **傅立葉變換（連續 & 離散）** | 3Blue1Brown "But what is the Fourier Transform?" | ★★★ |
| **卷積定理** | 任意信號與系統教材 | ★★★ |
| **Banach 空間 / 算子理論** | 泛函分析教材（輕度了解即可） | ★★ |
| **FFT 算法** | 理解 O(n log n) 複雜度即可 | ★★ |

### 4.2 FNO 核心公式（必須能手推）

FNO 的一層定義：

```
v_{l+1}(x) = σ( W·v_l(x) + F^{-1}( R_φ · F(v_l) )(x) )
```

其中：
- `F`: 傅立葉變換（FFT）
- `F^{-1}`: 逆傅立葉變換（IFFT）
- `R_φ`: 在頻域的可學習權重（只保留前 k_max 個 modes）
- `W`: 空間域的局部線性變換（1×1 conv）
- `σ`: 激活函數（通常是 GELU 或 ReLU）

**學習任務**：
1. 理解為什麼要在頻域做卷積（而不是空間域）
2. 理解 mode truncation 的意義（為什麼只保留低頻 modes）
3. 理解 `W` 項的作用（處理非週期邊界條件）

---

## 五、學習計劃建議

### Week 1：打好基礎
- [ ] 觀看 Steve Brunton FNO 影片（18 min）
- [ ] 閱讀 FNO 原始論文的 §1-§3.2
- [ ] 複習傅立葉變換（若需要）

### Week 2：深入理解
- [ ] 精讀 FNO 原始論文的 §3.2-§4
- [ ] 閱讀 Neural Operator 綜述的 §2-§3
- [ ] 手推 FNO 的核心公式

### Week 3：動手實踐
- [ ] 安裝 `neuraloperator` 套件
- [ ] 跑通 Burgers' equation 範例
- [ ] 嘗試從頭實現一個簡化版 FNO layer

### Week 4：應用到項目
- [ ] 理解 RIS 問題的輸入/輸出格式
- [ ] 設計適合 RIS 的 FNO 架構
- [ ] 與張碩討論 FNO 在項目中的具體實現

---

## 六、常見問題（FAQ）

**Q1: FNO 和 CNN 有什麼本質區別？**
- CNN 學習的是空間域的局部卷積核
- FNO 學習的是頻域的全局卷積（通過 FFT）
- FNO 具有**解析度不變性**（zero-shot super-resolution）
- FNO 更適合學習 PDE 的解算子

**Q2: 為什麼 FNO 需要 2D 版本？**
- 如果輸入是 2D 空間域的場（如 N×N 通道矩陣），2D FNO 可以在兩個維度同時做 FFT
- 1D FNO 只能在一個維度上做 FFT，可能無法充分捕捉 2D 相關性

**Q3: FNO 的 modes 參數如何選擇？**
- modes 越多，模型容量越大，但計算量也越大
- 一般從 12-16 開始，根據驗證集效果調整
- 對於光滑的場，較少的 modes 就足夠

---

*最後更新：2026-08-13*
