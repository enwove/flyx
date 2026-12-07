### NVIDIA GeForce RTX 5060 Ti, 8151 MiB, 610.88, 5, 8 (a desktop on it) (win32), Inkling-2-Mini-UD-IQ2_XXS.gguf, budget the card GB

R0 46 of 128 experts a layer, 512-row passes. Moves: 39.8 ms an expert a layer down, 25.4 ms back.

| experts | width | prefill (ms) | decode long / short (ms a token) |
|---|---|---|---|
| 46 | 512 | 10930 (17224 tok) | 21.4 / 18.6 |
| 32 | 512 | 12665 (17224 tok) | 25.5 / 22.5 |
| 32 | 1024 | 9217 (17224 tok) | 25.4 / 28.9 |
| 24 | 1024 | 8397 (17224 tok) | 27.8 / 25.3 |
| 16 | 1024 | 9088 (17224 tok) | 33.2 / 31.4 |
| 16 | 2048 | 7705 (17224 tok) | 33.5 / 30.2 |
| 8 | 2048 | 7050 (17224 tok) | 37.7 / 35.9 |
| 8 | 4096 | refused |  |
| 0 | 4096 | 7337 (17224 tok) | 51.0 / 50.2 |

**doc 17224-token prompt, 16-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +13.1% | +0.0% | -23.0% | -23.0% | -23.0% | -23.0% |
| bursts of 16 | +6.6% | +0.0% | -10.9% | -10.9% | -10.5% | -11.0% |
| bursts of 4 | +6.6% | +0.0% | -8.4% | -8.4% | -8.4% | -8.8% |
| alternating | +6.6% | +0.0% | +1.3% | +1.3% | +0.0% | -0.0% |
| 80% docs | +9.8% | +0.0% | -12.7% | -12.7% | -12.5% | -13.2% |
| 50% docs | +5.9% | +0.0% | -4.2% | -4.2% | -3.8% | -4.9% |
| 20% docs | +2.0% | +0.0% | -0.3% | -0.3% | +0.0% | -0.7% |

**doc 17224-token prompt, 64-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +11.9% | +0.0% | -9.2% | +9.4% | -13.7% | -13.7% |
| bursts of 16 | +6.3% | +0.0% | -4.5% | +4.9% | -6.4% | -6.9% |
| bursts of 4 | +6.3% | +0.0% | -3.1% | +4.9% | -4.3% | -5.5% |
| alternating | +6.3% | +0.0% | +2.2% | +4.9% | +0.2% | -0.0% |
| 80% docs | +9.1% | +0.0% | -4.6% | +7.2% | -6.1% | -8.0% |
| 50% docs | +5.6% | +0.0% | -1.0% | +4.4% | -0.7% | -3.1% |
| 20% docs | +2.0% | +0.0% | +0.3% | +1.5% | +0.3% | -0.4% |

**doc 17224-token prompt, 256-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +8.6% | +0.0% | +0.0% | +6.8% | +0.0% | +0.0% |
| bursts of 16 | +5.2% | +0.0% | -0.0% | +4.1% | -0.0% | -0.0% |
| bursts of 4 | +5.2% | +0.0% | -0.0% | +4.1% | -0.0% | -0.0% |
| alternating | +5.2% | +0.0% | -0.0% | +4.1% | -0.0% | -0.0% |
| 80% docs | +7.1% | +0.0% | +0.0% | +5.6% | +0.0% | +0.0% |
| 50% docs | +4.8% | +0.0% | -0.0% | +3.8% | -0.0% | -0.0% |
| 20% docs | +1.8% | +0.0% | -0.0% | +1.5% | -0.0% | -0.0% |

**moves twice as dear, doc reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -17.0% | +0.0% | -22.7% | -22.7% |
| bursts of 16 | +0.0% | +0.0% | -8.7% | +0.0% | -11.0% | -11.7% |
| bursts of 4 | +0.0% | +0.0% | -6.1% | +0.0% | -7.0% | -8.2% |
| alternating | +0.0% | +0.0% | +4.3% | +0.0% | +0.3% | +0.0% |
| 80% docs | +0.0% | +0.0% | -8.8% | +0.0% | -9.5% | -12.2% |
| 50% docs | +0.0% | +0.0% | -2.0% | +0.0% | -1.4% | -4.2% |
| 20% docs | +0.0% | +0.0% | +0.5% | +0.0% | +0.6% | -0.4% |

**doc 8000-token prompt (interpolated), reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | +0.0% | +0.0% | -10.5% | -10.5% |
| bursts of 16 | +0.0% | +0.0% | +0.0% | +0.0% | -3.5% | -3.8% |
| bursts of 4 | +0.0% | +0.0% | +0.0% | +0.0% | -1.9% | -2.5% |
| alternating | +0.0% | +0.0% | +0.0% | +0.0% | +0.2% | +0.0% |
| 80% docs | +0.0% | +0.0% | +0.0% | +0.0% | -2.9% | -4.5% |
| 50% docs | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -1.2% |
| 20% docs | +0.0% | +0.0% | +0.0% | +0.0% | +0.1% | -0.1% |

### NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, 620.70.06, 5, 16 (linux), Inkling-2-Mini-UD-IQ2_XXS.gguf, budget 4.7 GB

R0 22 of 128 experts a layer, 1024-row passes. Moves: 15.3 ms an expert a layer down, 10.3 ms back.

| experts | width | prefill (ms) | decode long / short (ms a token) |
|---|---|---|---|
| 22 | 1024 | 3606 (17224 tok) | 18.0 / 16.6 |
| 22 | 2048 | refused |  |
| 22 | 4096 | refused |  |
| 22 | 8192 | refused |  |
| 16 | 1024 | 3783 (17224 tok) | 18.3 / 17.5 |
| 16 | 2048 | refused |  |
| 16 | 4096 | refused |  |
| 16 | 8192 | refused |  |
| 11 | 1024 | 4010 (17224 tok) | 19.9 / 19.2 |
| 11 | 2048 | refused |  |
| 11 | 4096 | refused |  |
| 11 | 8192 | refused |  |
| 8 | 1024 | 4113 (17224 tok) | 21.0 / 20.5 |
| 8 | 2048 | refused |  |
| 8 | 4096 | refused |  |
| 8 | 8192 | refused |  |
| 5 | 1024 | 4262 (17224 tok) | 22.1 / 21.6 |
| 5 | 2048 | 2261 (17224 tok) | 22.3 / 21.6 |
| 5 | 4096 | refused |  |
| 5 | 8192 | refused |  |
| 0 | 1024 | 4625 (17224 tok) | 27.6 / 26.7 |
| 0 | 2048 | 2414 (17224 tok) | 27.6 / 26.8 |
| 0 | 4096 | refused |  |
| 0 | 8192 | refused |  |

**doc 17224-token prompt, 16-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +26.3% | +0.0% | -15.0% | -15.0% | -15.0% | -15.0% |
| bursts of 16 | +6.9% | +0.0% | -3.7% | -3.7% | -3.5% | -3.7% |
| bursts of 4 | +6.9% | +0.0% | -2.8% | -2.8% | -2.8% | -3.0% |
| alternating | +6.9% | +0.0% | +0.6% | +0.6% | +0.0% | -0.0% |
| 80% docs | +13.4% | +0.0% | -5.6% | -5.6% | -5.5% | -5.8% |
| 50% docs | +5.8% | +0.0% | -1.3% | -1.3% | -1.1% | -1.6% |
| 20% docs | +1.5% | +0.0% | -0.1% | -0.1% | +0.0% | -0.2% |

**doc 17224-token prompt, 64-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +20.5% | +0.0% | -3.4% | +5.8% | -6.5% | -6.5% |
| bursts of 16 | +6.4% | +0.0% | -1.0% | +1.8% | -1.7% | -1.9% |
| bursts of 4 | +6.4% | +0.0% | -0.8% | +1.8% | -1.0% | -1.5% |
| alternating | +6.4% | +0.0% | +0.2% | +1.8% | +0.1% | -0.0% |
| 80% docs | +11.7% | +0.0% | -1.4% | +3.3% | -1.7% | -2.8% |
| 50% docs | +5.5% | +0.0% | -0.4% | +1.5% | -0.3% | -0.8% |
| 20% docs | +1.5% | +0.0% | -0.0% | +0.4% | +0.0% | -0.1% |

**doc 17224-token prompt, 256-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +10.9% | +0.0% | +0.0% | +3.1% | -1.0% | -1.0% |
| bursts of 16 | +5.0% | +0.0% | +0.0% | +1.4% | -0.4% | -0.4% |
| bursts of 4 | +5.0% | +0.0% | +0.0% | +1.4% | -0.2% | -0.4% |
| alternating | +5.0% | +0.0% | +0.0% | +1.4% | +0.0% | +0.0% |
| 80% docs | +7.8% | +0.0% | +0.0% | +2.2% | -0.3% | -0.5% |
| 50% docs | +4.5% | +0.0% | +0.0% | +1.3% | -0.0% | -0.2% |
| 20% docs | +1.4% | +0.0% | +0.0% | +0.4% | +0.0% | -0.0% |

**moves twice as dear, doc reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +6.1% | +0.0% | -17.5% | -17.5% | -17.5% | -17.5% |
| bursts of 16 | +2.1% | +0.0% | -5.5% | -5.5% | -5.3% | -5.7% |
| bursts of 4 | +2.1% | +0.0% | -4.0% | -4.0% | -4.0% | -4.5% |
| alternating | +2.1% | +0.0% | +2.1% | +2.1% | +0.1% | -0.0% |
| 80% docs | +3.7% | +0.0% | -7.2% | -7.2% | -7.0% | -8.1% |
| 50% docs | +1.8% | +0.0% | -1.5% | -1.5% | -1.2% | -2.4% |
| 20% docs | +0.5% | +0.0% | +0.1% | +0.1% | +0.1% | -0.3% |

**doc 8000-token prompt (interpolated), reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +2.3% | +0.0% | -4.1% | +8.1% | -8.2% | -8.3% |
| bursts of 16 | +0.6% | +0.0% | -0.9% | +2.0% | -1.7% | -1.9% |
| bursts of 4 | +0.6% | +0.0% | -0.7% | +2.0% | -0.9% | -1.5% |
| alternating | +0.6% | +0.0% | +0.3% | +2.0% | +0.1% | +0.0% |
| 80% docs | +1.1% | +0.0% | -1.4% | +4.0% | -1.7% | -3.1% |
| 50% docs | +0.5% | +0.0% | -0.2% | +1.7% | -0.2% | -0.8% |
| 20% docs | +0.1% | +0.0% | +0.0% | +0.4% | +0.1% | -0.1% |

### NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, 620.70.06, 5, 16 (linux), Inkling-2-Mini-UD-IQ2_XXS.gguf, budget 7.5 GB

R0 58 of 128 experts a layer, 1024-row passes. Moves: 22.3 ms an expert a layer down, 21.8 ms back.

| experts | width | prefill (ms) | decode long / short (ms a token) |
|---|---|---|---|
| 77 | 1024 | refused |  |
| 77 | 2048 | refused |  |
| 77 | 4096 | refused |  |
| 77 | 8192 | refused |  |
| 58 | 1024 | 2447 (17224 tok) | 10.3 / 9.3 |
| 58 | 2048 | refused |  |
| 58 | 4096 | refused |  |
| 58 | 8192 | refused |  |
| 38 | 1024 | 2812 (17224 tok) | 12.6 / 11.7 |
| 38 | 2048 | 1829 (17224 tok) | 12.3 / 11.6 |
| 38 | 4096 | refused |  |
| 38 | 8192 | refused |  |
| 19 | 1024 | 3579 (17224 tok) | 16.6 / 15.4 |
| 19 | 2048 | 1941 (17224 tok) | 16.4 / 15.2 |
| 19 | 4096 | 1656 (17224 tok) | 16.3 / 15.3 |
| 19 | 8192 | refused |  |
| 8 | 1024 | 4077 (17224 tok) | 19.8 / 18.9 |
| 8 | 2048 | 2121 (17224 tok) | 19.8 / 18.6 |
| 8 | 4096 | 1638 (17224 tok) | 19.3 / 18.2 |
| 8 | 8192 | refused |  |
| 0 | 1024 | 4574 (17224 tok) | 26.2 / 25.2 |
| 0 | 2048 | 2363 (17224 tok) | 26.2 / 25.2 |
| 0 | 4096 | 1705 (17224 tok) | 26.1 / 25.1 |
| 0 | 8192 | refused |  |

**doc 17224-token prompt, 16-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -22.1% | -0.0% | -26.0% | -26.0% |
| bursts of 16 | +0.0% | +0.0% | -7.0% | -0.0% | -7.5% | -7.8% |
| bursts of 4 | +0.0% | +0.0% | -4.5% | -0.0% | -4.4% | -4.6% |
| alternating | +0.0% | +0.0% | +5.3% | -0.0% | +0.5% | -0.0% |
| 80% docs | +0.0% | +0.0% | -8.2% | -0.0% | -7.4% | -9.1% |
| 50% docs | +0.0% | +0.0% | -0.7% | -0.0% | -0.3% | -2.2% |
| 20% docs | +0.0% | +0.0% | +0.7% | -0.0% | +0.5% | -0.1% |

**doc 17224-token prompt, 64-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -0.0% | +0.0% | -15.6% | -15.6% |
| bursts of 16 | +0.0% | +0.0% | -0.0% | +0.0% | -5.2% | -5.5% |
| bursts of 4 | +0.0% | +0.0% | -0.0% | +0.0% | -3.1% | -3.5% |
| alternating | +0.0% | +0.0% | -0.0% | +0.0% | +0.2% | -0.0% |
| 80% docs | +0.0% | +0.0% | -0.0% | +0.0% | -5.1% | -6.4% |
| 50% docs | +0.0% | +0.0% | -0.0% | +0.0% | -0.0% | -1.6% |
| 20% docs | +0.0% | +0.0% | -0.0% | -0.0% | +0.5% | -0.1% |

**doc 17224-token prompt, 256-token reply; chat 27-token prompt, 512-token reply** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -0.0% | -0.0% | -2.1% | -2.1% |
| bursts of 16 | +0.0% | +0.0% | +0.0% | -0.0% | -0.5% | -0.8% |
| bursts of 4 | +0.0% | +0.0% | +0.0% | -0.0% | +0.2% | +0.0% |
| alternating | +0.0% | +0.0% | -0.0% | -0.0% | +0.3% | -0.0% |
| 80% docs | +0.0% | +0.0% | -0.0% | -0.0% | +0.4% | -0.5% |
| 50% docs | +0.0% | +0.0% | +0.0% | -0.0% | +0.3% | -0.1% |
| 20% docs | +0.0% | +0.0% | +0.0% | -0.0% | +0.2% | +0.0% |

**moves twice as dear, doc reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -0.0% | +0.0% | -15.3% | -15.3% |
| bursts of 16 | +0.0% | +0.0% | -0.0% | +0.0% | -3.5% | -4.7% |
| bursts of 4 | +0.0% | +0.0% | -0.0% | +0.0% | +0.7% | -0.4% |
| alternating | +0.0% | +0.0% | -0.0% | +0.0% | +0.6% | -0.0% |
| 80% docs | +0.0% | +0.0% | -0.0% | +0.0% | -0.0% | -4.1% |
| 50% docs | +0.0% | +0.0% | -0.0% | +0.0% | +1.0% | -0.6% |
| 20% docs | +0.0% | +0.0% | -0.0% | -0.0% | +0.3% | -0.0% |

**doc 8000-token prompt (interpolated), reply 64** (total time against `return`; negative is faster)

| trace | stay | return | myopic | ski | forecast | optimum |
|---|---|---|---|---|---|---|
| docs only | +0.0% | +0.0% | -0.0% | +0.0% | -6.7% | -6.7% |
| bursts of 16 | +0.0% | +0.0% | -0.0% | -0.0% | -0.9% | -1.1% |
| bursts of 4 | +0.0% | +0.0% | +0.0% | -0.0% | +0.2% | +0.0% |
| alternating | +0.0% | +0.0% | +0.0% | -0.0% | +0.4% | +0.0% |
| 80% docs | +0.0% | +0.0% | +0.0% | -0.0% | +1.0% | -0.5% |
| 50% docs | +0.0% | +0.0% | +0.0% | -0.0% | +0.5% | -0.1% |
| 20% docs | +0.0% | +0.0% | -0.0% | -0.0% | +0.2% | -0.0% |

