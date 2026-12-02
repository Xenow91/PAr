# PAr 170 — Transformer vs Hybride Mamba–Attention sous contrainte VRAM

Projet d'Application Recherche (LIRIS / École Centrale de Lyon, 2026–2027) : comparaison empirique et modélisation des lois d'échelle à l'inférence (*Test-Time Compute*) en recherche arborescente guidée par PRM à budget VRAM fixé.

## Structure du dépôt

```text
.
├── docs/                  # Fiche de projet et supports de présentation (RVP1)
├── configs/
│   ├── shortlist.yaml     # Liste des modèles candidats, PRM et budgets VRAM
│   └── hf_configs/        # Configs Hugging Face téléchargées (config.json + métadonnées)
├── src/
│   ├── fetch_configs.py       # Téléchargement des configs officielles HF (CPU)
│   ├── analytical_memory.py   # Modèle analytique VRAM, L* et partage de préfixe (CPU)
│   └── smoke_test_worker.py   # Worker isolé de smoke test (Colab Pro L4 / GPU)
├── notebooks/
│   └── 01_step2_colab_smoke_test.ipynb   # Notebook Colab Pro L4 pour l'Étape 2 (L1.1)
├── results/
│   └── analytical/        # Tableaux CSV/Markdown et figures générées à l'Étape 1
├── ROADMAP.md             # Fiche de route détaillée (Étapes 0 à 5)
└── README.md
```

## Étape 1 — Modèle analytique en local (sans GPU NVIDIA)

Sur un PC Windows/Linux classique avec Python ($\ge$ 3.10), `pyyaml`, `numpy`, `matplotlib` :

```bash
# 1. Récupérer les configs officielles Hugging Face
python src/fetch_configs.py

# 2. Calculer les constantes mémoire (k_T, k_H, s), L* et générer les graphiques
python src/analytical_memory.py
```

Les sorties sont enregistrées dans `results/analytical/` (`summary_table.md`, `summary_table.csv` et 3 figures PNG).

## Étape 2 — Smoke tests moteurs sur Google Colab Pro (L4 24 Go)

1. Ouvrir `notebooks/01_step2_colab_smoke_test.ipynb` dans Google Colab avec un runtime **GPU L4 (24 Go)**.
2. Monter Google Drive pour persister les rapports JSON (`PAr_results/step2_smoke/`).
3. Tester **vLLM** dans une première session, puis **redémarrer le runtime** avant d'installer et tester **SGLang** (ne pas mélanger les deux installations dans le même environnement).
4. Chaque test s'exécute dans un sous-processus isolé via `src/smoke_test_worker.py` afin d'éviter toute fragmentation CUDA d'un modèle à l'autre.
