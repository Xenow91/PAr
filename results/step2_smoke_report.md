# Compte-rendu — Étape 2 : Smoke Test Moteurs & Compatibilité (WBS L1.1)

- **Date** : 8 décembre 2026
- **Environnement** : Google Colab Pro — **NVIDIA Tesla T4** (15 GiB VRAM, architecture Turing `CC 7.5`)
- **Moteur / Librairies** : **vLLM V1 (`v0.35.0`)**, `transformers 5.x`
- **Protocole exécuté** (`src/smoke_test_worker.py` en sous-processus isolés, CSV brut archivé dans `results/step2_smoke_t4_vllm.csv`) :
  - Garde-fous automatiques T4 (`CC < 8.0` / VRAM $< 18\text{ Go}$) : précision `float16`, `max_model_len = 4096`, `enforce_eager = True`, `gpu_memory_utilization = 0.85`.
  - Test de branchement `1 -> 4` sur un prompt mathématique partagé (~400 tokens, `max_tokens = 128`, `temperature = 0.8`) avec `enable_prefix_caching = True`.
  - Test séparé du PRM 1,5B en `float16` sur une trace mathématique en 3 étapes (`use_cache = False`).

---

## 1. Tableau récapitulatif Go / No-Go (**5 / 5 OK**)

| Modèle / Rôle | Famille / Paire | Moteur | Statut | Prefix cache | VRAM totale utilisée (MiB / GiB) | Débit 4 branches (tok/s) | Notes d'exécution (T4) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen3-4B`** | Transformer (Paire 4B) | `vllm` | **OK** | `True` | `12 031` (`11,75 GiB`) | **`51,13`** | Backend natif `Qwen3ForCausalLM` + `TRITON_ATTN`. Rapide même sur T4. |
| **`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`** | Hybride séq. Mamba-2 (Paire 4B) | `vllm` | **OK** | `True` | `11 677` (`11,40 GiB`) | `1,01` | Backend natif `NemotronHForCausalLM` (`MAMBA2_ATTN` + `TRITON_ATTN`). Compilation `ptxas` + exécution eager très lente sur Turing (`sm_75`). |
| **`HuggingFaceTB/SmolLM3-3B`** | Transformer (Paire 3B) | `vllm` | **OK** | `True` | `12 017` (`11,74 GiB`) | `8,73` | Passe via le backend générique `TransformersForCausalLM` de vLLM (plus lent que `Qwen3-4B`). |
| **`tiiuae/Falcon-H1-3B-Instruct`** | Hybride parall. Mamba-2 (Paire 3B) | `vllm` | **OK** | `True` | `11 909` (`11,63 GiB`) | **`25,63`** | Backend natif `FalconH1ForCausalLM`. Bon débit même sur T4. |
| **`Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B`** | PRM commun (1,5B) | `transformers` | **OK** | — | `3 191` (`3,12 GiB`) | — | Chargement + forward pass OK avec `use_cache=False` sous `transformers 5.x`. |

> **Remarque sur `think_tag = False`** : lors du smoke test, les générateurs ont reçu un prompt brut sans appel à `apply_chat_template`, et sur une fenêtre courte (`128` tokens). Les modes `<think>` seront activés et évalués proprement à l'Étape 3 via le template officiel de chaque modèle.  
> **Remarque sur `vram_used_mib`** : pour vLLM, la valeur `~11,4–11,7 GiB` reflète la réservation du pool mémoire (`gpu_memory_utilization=0.85` sur 14,56 GiB) incluant poids + pool KV/SSM préalloué, et non le coût marginal d'une seule requête.

---

## 2. Confrontation préliminaire au modèle analytique (Étape 1 vs logs vLLM)

Les poids réels chargés par vLLM en `float16` et la VRAM totale du PRM confirment à **< 1 %** nos estimations analytiques de `results/analytical/summary_table.md` :

| Modèle | Poids analytiques `16-bit` (Étape 1) | Poids réels mesurés (`vLLM model_runner` / `nvidia-smi`) | Écart |
| :--- | :---: | :---: | :---: |
| **`Qwen3-4B`** | `7,49 GiB` | `7,56 GiB` | `+0,9 %` |
| **`Nemotron-3-Nano-4B`** | `7,40 GiB` | `7,47 GiB` | `+0,9 %` |
| **`SmolLM3-3B`** | `5,73 GiB` | `5,76 GiB` | `+0,5 %` |
| **`Skywork PRM 1,5B`** | `2,88 GiB` *(poids seuls)* | `3,12 GiB` *(VRAM totale process)* | Cohérent (poids + contexte PyTorch) |

Détail utile relevé dans les logs vLLM sur les deux Transformers (T4, `gpu_memory_utilization=0.85`) :
- `Qwen3-4B` : `3,80 GiB` alloués au KV cache (`432` blocs, `27 648` tokens, soit **6,75×** requêtes simultanées à 4K).
- `SmolLM3-3B` : `5,62 GiB` alloués au KV cache (`1 280` blocs, `81 920` tokens, soit **20,0×** requêtes simultanées à 4K — ~3× plus que `Qwen3-4B`, cohérent avec poids plus petits + `k_T` divisé par 2).

---

## 3. Enseignements techniques majeurs (à retenir pour L1.4 & RVP2)

1. **vLLM V1 (`v0.35.0`) gère nativement le partage de préfixe hybride Mamba-2 + Attention** :
   - Les anciens arguments `swap_space` (V0) et `mamba_cache_mode="align"` ne font plus partie d'`EngineArgs` : `enable_prefix_caching=True` active directement le gestionnaire hybride unifié.
2. **Coûts réels d'alignement mémoire observés sur `Nemotron-3-Nano-4B` (pépite pour L1.4 !)** :
   - Pour aligner la granularité des pages KV d'attention avec la taille de page des états Mamba-2, les logs vLLM rapportent explicitement :
     - `Setting attention block size to 1024 tokens` (vs granularité fine sur Transformer pur),
     - `Padding mamba page size by 5.11%`,
     - `Add 3 padding layers, may waste at most 14.29% KV cache memory`.
   - C'est un **facteur système concret** qui pénalise l'hybride dans la pratique sur préfixes partagés courts et qui expliquera directement les écarts entre le modèle analytique idéal (L1.3) et les mesures réelles (L1.4).
3. **Compatibilité PRM Skywork sous `transformers 5.x`** :
   - Le code distant `modeling_qwen2_rm.py` appelle `DynamicCache.from_legacy_cache(...)` (supprimé dans `transformers 5.x`) lorsque `use_cache=True`.
   - Forcer `model.config.use_cache = False` et `use_cache=False` lors du scoring résout le bug tout en supprimant une allocation inutile de KV cache dans le PRM.
4. **Limites strictes de la T4 (`CC 7.5`)** :
   - Pas de `bfloat16` natif, pas de FlashAttention-2, pas de FlashInfer, exécution forcée en `enforce_eager=True`, et compilation `ptxas` Triton très pénalisante pour Mamba-2 SSD (`Nemotron-3-Nano-4B` limité à `1,01 tok/s` en eager sur T4).
   - La T4 a parfaitement rempli son rôle de **validation de compatibilité**, mais les benchmarks de débit et de saturation mémoire (Étape 4) devront tourner sur **L4 / G4 / A100 (`CC >= 8.0`)**.

---

## 4. Décision & prochaines étapes

- **Décision Go / No-Go** : **GO** pour conserver **vLLM V1** comme moteur commun aux deux architectures (Transformer + Hybride Mamba-2) et **Skywork-o1-Open-PRM-Qwen-2.5-1.5B** comme vérifieur commun. *(Test SGLang optionnel si disponible facilement sur L4/G4, non bloquant désormais.)*
- **Prochaine étape — Étape 3 (`WBS L2.1 → L2.2`)** :
  - Générer 5 problèmes MATH par modèle avec leur vrai `chat_template` (et tester `/think` vs `/no_think` sur `Qwen3-4B`, `Nemotron-3-Nano-4B`, `SmolLM3-3B` et CoT classique sur `Falcon-H1-3B`).
  - Vérifier le découpage en étapes (`\n\n` vs regroupement de tokens) et la pertinence + le pic VRAM des scores retournés par le `v_head` du PRM Skywork.
  - **Figer la paire de modèles définitive** avant de lancer le micro-benchmark mémoire réel (Étape 4 / L1.4) sur L4 / G4.
