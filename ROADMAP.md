# Fiche de route — PAr 170 : Transformer vs Hybride Mamba–Attention sous contrainte VRAM

**Sujet** : Lois d'échelle à l'inférence sous contrainte mémoire saturée : analyse comparative Transformer vs Hybride Mamba–Attention pour le raisonnement par exploration arborescente guidée par PRM (*Test-Time Compute*).  
**Objectif hebdomadaire immédiat** : atteindre **l'Étape 4** (courbe de croisement $L^\star$ mesurée sur GPU + paire de modèles figée) sur **Google Colab Pro (L4 24 Go)** avant de soumettre la demande d'heures de calcul cluster.

---

## Shortlist retenue (cible 24 Go, 100 % Mamba-2 vs Transformer)

| Slug | Modèle Hugging Face | Paire / Rôle | Architecture |
| :--- | :--- | :--- | :--- |
| `qwen3_4b` | `Qwen/Qwen3-4B` | Paire 1 — Transformer (4B, `<think>`) | Dense GQA (mode `think` / `no_think`) |
| `nemotron3_nano_4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Paire 1 — Hybride séquentiel (4B, `<think>`) | Mamba-2 (21L) + Attention GQA (4L) + MLP (17L) |
| `smollm3_3b` | `HuggingFaceTB/SmolLM3-3B` | Paire 2 — Transformer (3B, CoT/`no_think`) | Dense GQA + NoPE (mode `think` / `no_think`) |
| `falcon_h1_3b` | `tiiuae/Falcon-H1-3B-Instruct` | Paire 2 — Hybride parallèle (3B, CoT) | Têtes Mamba-2 + Attention en parallèle (32L) |
| **PRM** (`skywork_prm_1_5b`) | `Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B` | Vérifieur commun (1,5B) | PRM partagé pour tous les modèles |

---

## Plan d'exécution par étapes

### Étape 0 — Socle du dépôt Git *(PC local, 0 GPU)*
- **Rôle WBS** : L0.4 (outillage & reproductibilité).
- **Actions** : structurer `docs/`, `configs/`, `src/`, `notebooks/`, `results/`, `.gitignore`, `README.md`, `ROADMAP.md`.
- **Critère Go / No-Go** : dépôt propre prêt à être cloné sur Colab Pro et relié à Google Drive.

### Étape 1 — Modèle analytique mémoire & longueur de croisement $L^\star$ *(PC local CPU — WBS L1.3)*
- **Actions** :
  1. Télécharger les `config.json` et métadonnées officielles Hugging Face (`src/fetch_configs.py`).
  2. Calculer pour chaque modèle : poids `bf16`, pente KV $k_T$ / $k_H$ (`bf16` et `fp8`), éventuelle SWA, état fixe $s$ (SSM `fp32` + conv `bf16`), $L^\star$ sans et avec partage de préfixe en arbre ($\rho \in \{0, 0.25, 0.5, 0.75\}$), et $N_{\max}(L)$ à 24 Go / 16 Go / 10 Go état seul (`src/analytical_memory.py`).
- **Livrables** : `results/analytical/summary_table.{csv,md}` et 3 figures PNG.
- **Critère Go / No-Go** : constantes vérifiées sur les configs officielles, ordres de grandeur VRAM validés avant toute dépense d'unités Colab.

### Étape 2 — Smoke test moteurs & compatibilité L4 *(Colab Pro L4 24 Go — WBS L1.1)*
- **Actions** : exécuter `notebooks/01_step2_colab_smoke_test.ipynb` via `src/smoke_test_worker.py` en sous-processus isolés sur **vLLM** puis **SGLang** (et fallback HF si besoin), ainsi que le chargement/scoring du **PRM 1,5B**.
- **Livrables** : rapports JSON par `(moteur, modèle)` sauvegardés sur Google Drive + tableau Go / No-Go.
- **Critère Go / No-Go** : identifier **au moins 1 moteur commun** (vLLM V1 ou SGLang) supportant le partage de préfixe pour la paire Transformer + Hybride retenue.

### Étape 3 — Test préalable PRM & découpage en étapes *(Colab Pro L4 24 Go — WBS L2.1 → L2.2)*
- **Actions** : générer 5 réponses MATH par modèle survivant, tester le découpage (`\n\n`, gestion des blocs `<think>`, seuil minimal de tokens par étape) et analyser les scores du PRM 1,5B (incluant le pic VRAM du scoring PRM).
- **Livrables** : traces annotées + règle de découpage validée.
- **Critère Go / No-Go** : **paire définitive de modèles + PRM + règle de découpage figés**.

### Étape 4 — Micro-benchmark mémoire réel & courbe $L^\star$ mesurée *(Colab Pro L4 24 Go — WBS L1.2 + L1.4)*
- **Actions** : balayer $(N, L)$ en mesurant `max_memory_allocated` et l'occupation des pools KV/SSM (HF sans partage vs moteur choisi avec partage de préfixe), puis confronter au modèle analytique de l'Étape 1.
- **Livrables** : **jalon fin décembre** — constantes réelles $(k_T, k_H, s)$, courbe $L^\star$ mesurée et estimation chiffrée pour la demande de calcul cluster.
- **Critère Go / No-Go** : écart modèle analytique / mesure expliqué et courbe de croisement exploitable pour RVP2.

### Étape 5 — Arbre minimal & baselines *(Colab Pro debug → Cluster GPU $\ge$ CC 7.0 — WBS L2.3 → L3)*
- **Actions** :
  1. Adapter `search-and-learn` avec `math-verify`, logging complet (mémoire, tokens, latence, scores PRM) et garde-fou anti-préemption/swap silencieux.
  2. Obtenir les baselines (greedy, vote majoritaire, best-of-$N$) et valider le beam search sur un sous-ensemble de 10–50 problèmes MATH.
  3. Lancer la campagne complète (WBS L3 : grille budget VRAM $\times$ largeur $\times$ algo sur MATH-500 + AIME) sur le cluster obtenu.
- **Critère Go / No-Go** : pipeline end-to-end reproductible prêt pour L3, la carte des régimes et le rapport/article final.
