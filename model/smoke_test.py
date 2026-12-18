"""Run with python -m model.smoke_test on a compute host. Uses no research data."""

import numpy as np
import pandas as pd
import torch

from .additive import AdditiveTask
from .environment import GroupedResponse, build_grouped_seq_array
from .genetics import make_genetic
from .protocols import m1_values, m2_values
from .training import Config


def main():
    torch.set_num_threads(1)
    args = Config(device="cpu", hidden_dim=16, task_dim=4)
    rng = np.random.default_rng(73)
    ids = np.arange(8)
    envs = ["A", "B", "C", "D"]
    tasks = [dict(task_id=i, trait="height", env=e, col=f"height_{e}")
             for i, e in enumerate(envs)]
    frame = pd.DataFrame({t["col"]: rng.normal(size=8) for t in tasks}, index=ids)
    masked = m1_values(frame, ids, tasks, ids[:4], ids[4:6], ids[6:])
    assert all(np.isnan(y[6:]).all() for y in masked.values())
    _, columns = m2_values(frame, ids, tasks, envs, "A", "B")
    assert set(columns["0"]) == {"height_C", "height_D"}

    model = make_genetic(12, 3, len(tasks), args, args.seed).eval()
    x = torch.randn(8, 128)
    marker = torch.randn(8, 12)
    pc = torch.randn(8, 3)
    index = torch.arange(8) % 4
    head = AdditiveTask(dict(w=torch.ones(12), b=0.), torch.ones(12), 0., 1.)
    daily = {e: rng.normal(size=(10, 5)) for e in envs}
    bank, _ = build_grouped_seq_array(
        daily, envs, ["DL", "TMAX", "PRECIP", "HUMIDITY", "RAD_SUM"], envs[1:],
    )
    response = GroupedResponse(bank, 3, hidden_dim=16, conv_layers=1).eval()
    with torch.no_grad():
        neural = model(x, marker, pc, index)
        additive = head(marker)
        weather = response(index, pc)
        assert model.marker_branch.residual_gain.item() == 0
        torch.testing.assert_close(additive, marker.sum(1) / 12**.5)
        for output in (neural, additive, weather):
            assert tuple(output.shape) == (8,) and torch.isfinite(output).all()
    print("PASS: synthetic genetic, additive, grouped weather and label isolation checks")


if __name__ == "__main__":
    main()
