"""Original CPU IGPO regression checks for either vendored model tree."""
import os
import numpy as np
import torch
from verl.trainer.ppo import igpo_ig

def test_segmentation():
    m = torch.tensor([1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1])
    runs = igpo_ig._mask_runs(m)
    assert runs == [(0, 3), (5, 7), (8, 11)], runs
    print("PASS segmentation", runs)


def test_estimator():
    # 2 groups x 2 rollouts, resp_len 6. Group 'a': outcomes 1, 0.
    tlr = torch.zeros(4, 6)
    tlr[0, 5] = 1.0
    tlr[1, 5] = 0.0
    tlr[2, 5] = 1.0
    tlr[3, 5] = 1.0
    rm = torch.ones(4, 6)
    ig = torch.zeros(4, 6)
    ig[0, 2] = 0.5   # row0 turn boundary at 2
    ig[1, 2] = -0.5
    idx = np.array(["a", "a", "b", "b"])
    from verl.trainer.ppo.core_algos import compute_igpo_outcome_advantage

    os.environ["XV_IGPO_GAMMA"] = "1.0"
    os.environ["XV_IGPO_NORM_MODE"] = "separate"
    adv, ret = compute_igpo_outcome_advantage(tlr, rm, idx, batch={"igpo_ig_scores": ig})
    # group a: outcome z: (1-0.5)/(std=.707)= .707 ; (0-.5)/.707 = -.707
    # ig pool group a: [0.5,-0.5] -> z: .707, -.707
    # row0: spans [0..2] = ig_z + outcome_z (gamma 1) = 1.414 ; [3..5] = .707
    assert abs(adv[0, 0].item() - 1.414) < 0.01, adv[0]
    assert abs(adv[0, 4].item() - 0.707) < 0.01, adv[0]
    assert abs(adv[1, 0].item() + 1.414) < 0.01, adv[1]
    # group b: no IG, identical outcomes -> z=0 everywhere
    assert adv[2].abs().max().item() < 1e-6, adv[2]
    print("PASS estimator toy case")
    print("  row0 adv:", adv[0].tolist())


