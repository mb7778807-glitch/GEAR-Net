# Frozen v1 model components

This package exposes the upstream GEAR-Net models as Python functions. It covers maize, faba bean, apple, wheat and INIA rice. Run the synthetic check from the repository root on a compute host with Python 3.10+, NumPy, pandas and PyTorch.

```bash
python -B -m model.smoke_test
```

The example uses eight artificial materials. It checks the three genetic inputs, zero initial residual gain, additive scaling, weather response, output shapes and both label masks. Passing this check provides no evidence about paper scores or agreement with archived checkpoints.

## Load a crop

Run from the repository root. The example reconstructs the two aligned SNP views and the whole-cohort marker principal components. This projection uses unlabeled genotypes from the full study cohort. It is a transductive preprocessing step.

```python
from model.inputs import load_crop
from model.genotypes import study_views

study = load_crop("rice", fold=1)
views = study_views(study)
frame, ids, tasks = study.frame, study.ids, study.tasks
fit, valid, test = study.fit, study.valid, study.test
```

The task list includes all positive-support columns, with a separate flag for M2 target eligibility. Select M2 targets by the registered plan in [m2.csv](../datasets/splits/m2.csv). Never use a material fold as an M2 environment split. Use [Config](training.py) for the reference neural training settings. Keep the cohort, folds and marker projection fixed across repetitions.

## Calling the model

The following example assumes aligned arrays and splits from the preceding contract. It trains the neural branch of one material fold and selects the native additive head for one supported task.

```python
from model.training import Config, train_m1, predict_neural
from model.additive import fit_head, expand_head, select_alpha
import numpy as np

args = Config(device="cuda:0")
net, data, stages = train_m1(study.model_crop, views, frame, ids, tasks, fit, valid, test, 1, args)
tid = tasks[0]["task_id"]
neural = predict_neural(net, data, tid)
y = data["values"][tid]
x = data["inputs"][1]
inputs = (x, data["norm"]["marker_std"], y, fit, valid,
          data["means"][tid], data["stds"][tid])
head, selection = fit_head(*inputs)
unexpanded = head(x).detach().cpu().numpy()
ix = valid[np.isfinite(y[valid])]
alpha = select_alpha(y[ix], neural[ix], unexpanded[ix])["alpha"]
base = neural + alpha * (unexpanded - neural)
expanded = expand_head(*inputs, selection)
genetic = neural + alpha * (expanded(x).detach().cpu().numpy() - neural)
```

Fit or retrieve the M1 response using the unexpanded `base`. Freeze its output and weight before applying the expanded genetic prediction. On TEST, add the weighted response to `genetic`. A held material has no self-history. The original four-crop freeze reused previous encoder and response fits when expanding additive coverage. A new seeded training run can differ from those saved fits.

For M2 call `training.train_m2(views, frame, ids, tasks, fit, valid, envs, outer, held, args)` for each planned source pair, then use `held=None` for the outer fit. All tasks exclude the forbidden environments. Each task also omits its own environment from its training average. The perturbation check covers these training values. History, weather and validation cohorts require the same restrictions at their own construction steps.

Load each entry of `stages[-1]["states"]` into the returned network with `net.load_state_dict(state)` before calling `predict_neural`. The five candidates are epochs 0, 2, 4, 8 and 12. Use `protocols.choose_m2_genetics` with three held source cases per task. It selects the epoch across traits and the blend per task with the unexpanded head. Apply these choices to the expanded head. Use only the matching source cohorts for downstream history and weather calibration. Keep outer observations separate until final scoring.

## Weather response

`environment.build_grouped_seq_array` accepts a mapping from environment name to a day-by-channel matrix, ordered environment names, channel names and the allowed source environments for scaling. Supply equal day counts. The five groups cover light, temperature, water, humidity and radiation. Missing groups are skipped. Use the resulting array and its `group_slices` and `group_names` as `groups.values`, `groups.slices` and `groups.names` in a nested dictionary.

`environment.fit_environment(packet, args)` expects this `groups` dictionary, a seed, source-row index arrays `train` and `valid`, aligned `source_y` and `row_base`, and a `rows` dictionary containing integer `env_id`, the selected `pc` columns and `resid = source_y - row_base`. The function restores the best validation RMSE checkpoint and selects a scalar weight. Multiply the output of `predict_response` by that weight once. The input to the prediction projection is always zero. Its learned bias remains active.

## History and weather

The [history readout](readout.py) preserves the two source-history representations. [Weather features](weather.py) use five time windows and apply a per-material mask before normalizing weights. Pass only permitted source columns with environment names to `fusion.build_history`. An inner case excludes the target and the held environment simultaneously. The function rejects a forbidden column.

Use `fusion.select_history` for the initial multiplier. After fitting the response, `fusion.calibrate` chooses a weather coefficient on three source cases, then selects centered genetic scaling and history preservation. The target dictionary contains only the prediction inputs and contrast. The [numerical tests](test_fusion.py) demonstrate the interface.

```sh
python -B -m unittest model.test_inputs model.test_fusion
```

The code exposes training components and the selection rules. The screened task set has its own contiguous indexing. Original cluster launch scripts and checkpoint files are excluded.
