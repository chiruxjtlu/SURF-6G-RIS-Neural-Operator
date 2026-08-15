# 2D FNO vs 1D FNO：為何需要 2D 版本？

## 問題背景

RIS（可重構智能表面）通常是一個 **2D 陣列**（例如 32×32 或 64×64 個反射單元）。因此，通道響應矩陣 H 也是 2D 的：

```
H: (N_x, N_y) 或 (N_x × N_y, M)
     ↑
   2D 空間域
```

## 1D FNO 的局限

如果目前使用的是 **1D FNO**，可能有兩種實現方式：

### 方式 A：展平為 1D
```
Input: H (N_x, N_y) → flatten → H (N_x·N_y)
↓
1D FFT along the flattened dimension
↓
Output: θ (N_x·N_y) → reshape → θ (N_x, N_y)
```

**問題**：
- 展平後破壞了 2D 空間鄰域結構
- 索引 (i,j) 和 (i,j+1) 在展平後可能相距很遠
- 無法利用 2D 空間的局部相關性

### 方式 B：只在單個維度做 FFT
```
Input: H (N_x, N_y)
↓
1D FFT along N_x dimension only
↓
Output: θ (N_x, N_y)
```

**問題**：
- 只捕捉了 x 方向的頻率信息
- y 方向的信息被忽略（只通過局部卷積 W 處理）
- 對於方形 RIS 陣列，兩個方向同樣重要

## 2D FNO 的優勢

```
Input: H (N_x, N_y)
↓
2D FFT: F(H) (N_x, N_y//2+1)  [複數頻譜]
↓
Learnable filter R_φ 保留低頻 modes
↓
2D IFFT: F^{-1}(R_φ · F(H))
↓
Output: θ (N_x, N_y)
```

### 優勢 1：保留 2D 空間結構
- (i,j) 與 (i±1,j) 和 (i,j±1) 的鄰域關係被正確處理
- 符合 RIS 的物理佈局

### 優勢 2：捕捉 2D 頻率模式
- 2D FFT 可以捕捉對角線方向、環狀等複雜模式
- 例如：平面波入射會在頻域產生特定的方向性模式

### 優勢 3：更符合物理
- 電磁波傳播本質上是 2D/3D 的
- 2D FNO 的頻域處理與物理的波動方程更一致

## 數學對比

### 1D FNO Layer
```
v_{l+1}(x) = σ( W·v_l(x) + F^{-1}(R_φ · F(v_l))(x) )
```
其中 `F` 是 1D FFT，`x` 是 1D 坐標。

### 2D FNO Layer
```
v_{l+1}(x,y) = σ( W·v_l(x,y) + F^{-1}(R_φ · F(v_l))(x,y) )
```
其中 `F` 是 **2D FFT**，`(x,y)` 是 2D 坐標，`R_φ` 是 2D 頻域的可學習權重。

關鍵區別：`R_φ` 在 2D 情況下是一個 **2D 矩陣**，只保留低頻的 (k_x, k_y) modes。

## 實現難度

| 項目 | 1D FNO | 2D FNO |
|------|--------|--------|
| PyTorch 實現 | `torch.fft.rfft` | `torch.fft.rfft2` |
| 頻域權重形狀 | `(modes, channels_in, channels_out)` | `(modes_x, modes_y, channels_in, channels_out)` |
| 計算複雜度 | O(N log N) | O(N_x·N_y·log(N_x·N_y)) |
| 記憶體需求 | 較低 | 較高 |

## 結論

**是否需要 2D FNO？**

如果 RIS 是 **1D 線性陣列**（例如 ULA）：1D FNO 足夠。

如果 RIS 是 **2D 平面陣列**（例如 UPA）：
- **強烈建議使用 2D FNO**
- 若堅持用 1D FNO，需確保展平方式能保留鄰域信息（例如用 space-filling curve）

## 建議

1. **確認 RIS 的實際佈局**：是線性陣列還是平面陣列？
2. **若為平面陣列**：優先嘗試 2D FNO
3. **若為線性陣列**：1D FNO 足夠，但需確認展平/reshape 邏輯正確

---

*最後更新：2026-08-13*
