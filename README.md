# SURF 6G Project: Neural Operator Learning for RIS Channel Estimation

**Xi'an Jiaotong-Liverpool University (XJTLU)** | Summer 2026

## Project Overview

This project explores **neural operators** (CNN, Fourier Neural Operator, MLP) as fast surrogate models for **Reconfigurable Intelligent Surface (RIS)** phase configuration in 6G wireless networks.

### Team Members
| Member | Role |
|--------|------|
| **丁彥博 (Ding Yanbo)** | CNN Implementation & Benchmarking |
| **張碩 (Zhang Shuo)** | FNO Implementation |
| **Xue 昕然** | FNO Theory & Derivation |
| **李浩銘 (Li Haoming)** | FNO Theory & Derivation |

## Problem Statement

- **Input**: Channel matrix H ∈ ℂ^(N×M)
- **Output**: RIS phase configuration θ ∈ [-π, π]^N
- **Goal**: Learn operator 𝒢: H → θ

Traditional optimization methods are computationally expensive. Neural operators provide a fast alternative.

## Repository Structure

```
SURF-6G-RIS-Neural-Operator/
├── README.md                          # This file
├── docs/
│   ├── CNN_Results_Analysis.md        # Detailed CNN result analysis
│   ├── FNO_Study_Materials.md         # Learning resources for FNO
│   ├── Ding_Yanbo_Guide.md            # Implementation guide for Ding Yanbo
│   └── 2D_FNO_Explanation.md          # Why 2D FNO is needed
├── results/
│   ├── summary_N64.csv                # CNN N=64 raw results
│   ├── summary_N128.csv               # CNN N=128 raw results
│   └── figures/                       # All visualization figures
│       ├── fig1_cnn_mae_comparison.png
│       ├── fig2_phase_coherence.png
│       ├── fig3_time_comparison.png
│       ├── fig4_noise_robustness.png
│       ├── fig5_summary_table.png
│       ├── fig6_fno_architecture.png
│       ├── fig7_radar_comparison.png
│       ├── fig8_workflow.png
│       └── fig9_comprehensive_results.png
├── poster/
│   └── SURF_6G_Poster.html            # Academic poster (open in browser)
└── notebooks/
    └── (experiment notebooks)
```

## Key Results

### CNN Performance (N=64 vs N=128)

| Scenario | CNN N=64 MAE (rad) | CNN N=128 MAE (rad) |
|----------|-------------------|---------------------|
| Clean    | 0.0063 (0.36°)    | 0.0049 (0.28°)      |
| 20 dB    | 0.0684            | 0.0650              |
| 10 dB    | 0.1339            | 0.1309              |
| 5 dB     | 0.1930            | 0.1899              |
| 0 dB     | 0.2874            | 0.2837              |

### Key Findings
- ✅ **CNN succeeded**: MAE improved from 89° (failed) to 0.36° (successful)
- ⚠️ **N=128 not cost-effective**: 4.8× training time, 19× inference latency for only 22% accuracy gain
- 🔧 **Model capacity bottleneck**: N=64 and N=128 share same 75K parameters
- 📉 **Noise robustness**: Linear degradation with decreasing SNR

## How to View the Poster

1. Clone this repository
2. Open `poster/SURF_6G_Poster.html` in Chrome/Edge
3. Press `Ctrl+P` → Save as PDF for printing

## Future Work

- [ ] **N=1024 CNN**: Scale up with increased model capacity (500K-2M params)
- [ ] **SVD Preprocessing**: Dimensionality reduction before neural operator
- [ ] **2D FNO**: Implement 2D FFT for planar RIS arrays
- [ ] **Channel Obstacles**: Test robustness with partial RIS failures
- [ ] **Fair CNN vs FNO Comparison**: Unified data pipeline

## References

1. Z. Li et al., "Fourier Neural Operator for Parametric PDEs," ICLR 2021.
2. N. Kovachki et al., "Neural Operator: Learning Maps Between Function Spaces," 2023.
3. S. L. Brunton, "Physics-Informed Machine Learning," YouTube Lecture Series.
4. Y. Zang et al., "DL4PDEs," TUM Course Materials, 2025.

## License

MIT License
