# Résultats analytiques — Modèle mémoire VRAM (Étape 1 / L1.3)

- **PRM commun** : `Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B` (~2.88 GiB en `bf16`)
- **Overhead moteur supposé** : 1.50 GiB
- **Périmètre** : 2 paires appariées **100 % Mamba-2 vs Transformer** natives vLLM V1 / SGLang (`bf16` poids & KV, `fp32` état SSM Mamba-2, `bf16` conv1d).

## 1. Caractéristiques par modèle (extraites des configs officielles HF)

| Modèle | Paire | Params (B) | Poids BF16 (GiB) | k BF16 (KiB/tok) | État fixe s FP32 (MiB) | Branche 4K / 8K (MiB) | Dispo L4 24 Go (GiB) | N_max 24 Go (4K / 8K, ρ=50%) | N_max 16 Go (4K / 8K, ρ=50%) | N_max état 10 Go (8K, ρ=50%) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| **Qwen3-4B** | pair_4b_sequential | 4.02 | 7.49 | 144.0 | 0.00 | 576 / 1152 | 12.13 | 42 / 20 | 13 / 6 | 16 |
| **Nemotron-3-Nano-4B** | pair_4b_sequential | 3.97 | 7.40 | 16.0 | 80.31 | 144 / 208 | 12.22 | 111 / 86 | 38 / 29 | 70 |
| **SmolLM3-3B** | pair_3b_parallel | 3.08 | 5.73 | 72.0 | 0.00 | 288 / 576 | 13.90 | 97 / 48 | 40 / 19 | 34 |
| **Falcon-H1-3B-Instruct** | pair_3b_parallel | 3.15 | 5.87 | 32.0 | 129.12 | 257 / 385 | 13.76 | 72 / 54 | 30 / 22 | 39 |

### Détails architecturaux audités

- **Qwen3-4B** (`Qwen/Qwen3-4B`, source params: `safetensors_meta`): GQA 36L, kv_heads=8, head_dim=128
- **Nemotron-3-Nano-4B** (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, source params: `safetensors_meta`): Nemotron-H 42L (4 attn, 21 Mamba-2, 17 MLP), kv_heads=8, head_dim=128, Mamba-2 (heads=96, d_head=80, d_state=128, conv_dim=9728)
- **SmolLM3-3B** (`HuggingFaceTB/SmolLM3-3B`, source params: `safetensors_meta`): GQA 36L, kv_heads=4, head_dim=128
- **Falcon-H1-3B-Instruct** (`tiiuae/Falcon-H1-3B-Instruct`, source params: `safetensors_meta`): Falcon-H1 32L parallel, kv_heads=2, head_dim=128, Mamba-2 (heads=32, d_head=128, d_state=256, conv_dim=4608)

## 2. Longueur de croisement L* (tokens) : Hybride Mamba-2 vs Transformer

Format de chaque cellule : **branche indépendante (ρ=0%)** / **arbre N=16 (ρ=50%)** en `KV=BF16` (et `KV=FP8` entre parenthèses pour ρ=0%).

| Hybride \ Transformer | Qwen3-4B | SmolLM3-3B |
| :--- | ---: | ---: |
| **Nemotron-3-Nano-4B** | 642 / 1209 *(fp8: 1285)* | 1468 / 2764 *(fp8: 2937)* |
| **Falcon-H1-3B-Instruct** | 1181 / 2222 *(fp8: 2361)* | 3306 / 6222 *(fp8: 6611)* |

## 3. Enseignements clés des 2 paires Mamba-2 vs Transformer

1. **Paire 4B séquentielle (`Nemotron-3-Nano-4B` vs `Qwen3-4B`)** : poids quasi identiques (`7.40` vs `7.49 GiB`), mode `<think>` des deux côtés. `Nemotron-3-Nano-4B` réduit la pente KV de **9×** (`16.0` vs `144.0 KiB/tok`) pour un état fixe Mamba-2 de `80.31 MiB/branche`. Le croisement $L^\star$ tombe à **642 tokens** sans partage (**1209 tokens** en arbre à $\rho=50\%$), et à 16 Go contraint sur des branches de 8K ($\rho=50\%$) l'hybride permet environ **4,8× plus de branches** que `Qwen3-4B` (29 vs 6).
2. **Paire 3B parallèle (`Falcon-H1-3B-Instruct` vs `SmolLM3-3B`)** : poids très proches (`5.87` vs `5.73 GiB`). Comme `Falcon-H1-3B` conserve une attention parallèle dans les 32 couches (`32.0 KiB/tok`) et un grand état Mamba-2 (`d_state=256`, `129.12 MiB/branche`), son croisement $L^\star$ face à `SmolLM3-3B` (`72.0 KiB/tok`) se situe beaucoup plus loin : **3306 tokens** sans partage et **6222 tokens** en arbre $\rho=50\%$.
3. **Complémentarité scientifique** : les deux paires encadrent parfaitement les régimes de longueur MATH — la paire 4B bascule dès les raisonnements moyens (~1,2K tokens en arbre), tandis que la paire 3B bascule uniquement sur les longs raisonnements (>6K tokens en arbre), tout en offrant un filet de sécurité CoT sans `<think>` pour le PRM.
