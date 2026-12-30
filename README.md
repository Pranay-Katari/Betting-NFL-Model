# NFL pass tracking

## Early prediction experiments

Use the same environment and cached weeks as the baseline. Install the updated requirements first. Each new experiment needs a unique name under reports/experiments. Training defaults to validation reporting. Use the held-out test only after locking the configuration.

```bash
python optimize.py --name weighted_v1 --stage weighted
python optimize.py --name geometry_v1 --stage geometry
python optimize.py --name roles_v1 --stage roles
python optimize.py --name attention_v1 --stage attention
python optimize.py --name graph_v1 --stage graph
python optimize.py --name search --stage attention --tune 20 --epochs 100
python optimize.py --name stacked --stage attention --params reports/experiments/search/best.json --ensemble
python compare.py
```

Stages are cumulative. Weighted training uses 2 through +1 s, 1.5 through +2 s, 1 through +3 s and 0.5 thereafter. Geometry adds 12 frame-local separation and pressure proxies. Roles adds eight position maps alongside the existing QB channel. Attention uses a causal mask. Graph adds distance-weighted player and ball messages. The original run.py still defaults to its original architecture and loss. For a more controlled comparison match its batch size with a JSON parameter file containing {"batch":32}. The new default is 16 to limit memory.

The checkpoint score averages completion log loss plus 0.02 times yardage CRPS at snap and +1 s. This fixed score keeps trials comparable when task weights vary. Early stopping defaults to eight epochs without improvement. Optuna searches learning rate, decay, dropout, width, depth, batch size and both task weights with median pruning. Use --seed and --fold for repeat runs. Compare.py reports fold-zero validation results, including partially trained runs. Rerun it after training.

With --ensemble, three grouped folds generate out-of-fold features. Inner game splits select checkpoints. Each fold fits separate trees and four embedding clusters per horizon, ordered by average nearest defender distance to the QB. These are unlabeled regimes, not calibrated man/zone probabilities. A logistic model combines completion logits and regime probabilities. A likelihood-fitted blend combines the neural yardage mixture with a Gaussian centered on the tree prediction. Only valid horizons enter fitting and scoring. XGBoost runs in a separate Python process to avoid OpenMP conflicts. Use --test on a fresh final run for held-out results. The showcase stays excluded. Synthetic smoke tests use --demo --epochs 1 after fixture.py.

## First nine-week run

The [evaluation](reports/nfl/full-17-0/evaluation.md) covers 1,037 passes in 18 held-out games. At a 0.5 threshold the network classified 695 correctly at the snap and 696 one second later, compared with 682 for always predicting completion. These are single-split results. The proposed optimization experiments have not been run.

Download the repository and open [the replay](reports/nfl/full-17-0/index.html) locally. The trained checkpoint, clustering models and aggregate metrics are included. Raw CSVs and cached training tensors are excluded.

Python 3.12. Run from this directory with the project virtual environment active. Install with `python -m pip install -r requirements.txt`. Runs use CUDA, then MPS, then CPU. Synthetic checks always use CPU.

## Reproduce the smoke test

```
python fixture.py
python -m unittest -v
python run.py --demo
```

Open reports/synthetic/full-17-0/index.html locally. The 96 artificial plays have generated outcomes and coverage tags. They exercise the pipeline only. The synthetic fixture starts at the tensor stage. A separate unit test covers raw play packing.

## Real experiment

```
python download.py 9
python dataset.py
python run.py
python run.py --evaluate
python run.py --grid
```

The downloader targets the [2025 archive](https://www.kaggle.com/datasets/ameau01/nfl-big-data-bowl-2025-archived-data). The integer selects the first N weeks. Alternatively supply games.csv, plays.csv, players.csv, optional player_play.csv and tracking_week_N.csv in data/raw. Use the 2025 column layout and contiguous play rows. Inspect the printed filter counts. The preprocessor keeps complete, incomplete and intercepted passes, filtering sacks and scrambles. Interceptions count as noncompletions. Preserve up to 15 pre-snap and 100 post-snap frames plus the snap to avoid truncating the end. Missing early frames are masked. Raw inputs are read only during preprocessing. Keep only intended week shards in data/processed. 

The default run trains the full network on one split. Evaluation reloads a matching checkpoint, refits training-only clustering and baselines, and regenerates reports. The grid runs nine architectures × three game folds × two seeds sequentially. Each directory under reports/nfl records the config, split IDs in showcase/test/validation/train order, checkpoint, losses and predictions. Same settings reuse output paths. Full training requires substantial memory. Reduce batch in config.yaml if needed. Grid cells cover 45 × 53.3 yards with default 45 × 27, fine 45 × 54 and coarse 23 × 27 resolution.

## Interpretation

Read evaluation.md and metrics15/25.csv at snap and +1 s. The second comparison includes only plays still observed. The neural yardage head is a Gaussian mixture. Boosting uses a Gaussian residual scale estimated on validation plays. Delta is neural minus tracking, gmm_delta is tracking with soft cluster probabilities minus tracking. Require upper 95% paired game bootstrap bounds below zero for both CRPS and log loss. Check ECE against 0.03 and compare folds separately. Running curves change sample composition as plays finish. Final-frame accuracy is descriptive and can reflect visible outcomes.

Grid CSVs compare BIC, validation likelihood and silhouette. Validity JSON records ARI/NMI when labels exist, mean GMM bootstrap ARI with preprocessing fixed, and yardage heterogeneity. Profiles use training plays. Blitz is a proxy for five or more initial rushers. The replay compares a training cluster's modal annotation to available play labels. Clusters are exploratory. No broadcast annotations are inferred.

## Current evidence

The manually supplied 2025 archive (2022 season) is read from archive (2) when data/raw lacks games.csv. All nine weeks yielded 8,450 unique passes across 136 games. The first full split reserves Pittsburgh at Philadelphia for replay, 99 games for training and 18 each for validation and testing.

Run `python run.py --pilot` for the one-epoch Week 1 check in reports/pilot/full-17-0. Its two test games and 50 bootstrap draws are insufficient for conclusions. The initial pilot includes Other in coverage comparisons. Subsequent man/zone evaluations exclude Other. The full configuration uses 500 draws. Check loss.csv for completed epochs and evaluation.md for completed evaluation.
