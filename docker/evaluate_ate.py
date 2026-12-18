"""Absolute trajectory error (RMSE, rigid Horn alignment) of a TUM-format trajectory, as in TUM evaluate_ate.py."""
import argparse
import json

import numpy as np


def read_traj(path):
    traj = {}
    with open(path) as f:
        for line in f:
            parts = line.replace(',', ' ').split()
            if len(parts) < 8 or line.startswith('#'):
                continue
            traj[float(parts[0])] = np.array([float(v) for v in parts[1:4]])
    return traj


def match(est, gt, max_difference=0.02):
    gt_stamps = np.array(sorted(gt))
    pairs = []
    for t in sorted(est):
        i = int(np.argmin(np.abs(gt_stamps - t)))
        if abs(gt_stamps[i] - t) < max_difference:
            pairs.append((t, gt_stamps[i]))
    return pairs


def align(model, data):
    """Rigid alignment of model (3xN) onto data (3xN); returns aligned model."""
    mu_m, mu_d = model.mean(1, keepdims=True), data.mean(1, keepdims=True)
    w = (data - mu_d) @ (model - mu_m).T
    u, _, vt = np.linalg.svd(w)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    rot = u @ s @ vt
    return rot @ (model - mu_m) + mu_d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groundtruth')
    parser.add_argument('estimate')
    parser.add_argument('--json', default='')
    args = parser.parse_args()
    gt, est = read_traj(args.groundtruth), read_traj(args.estimate)
    pairs = match(est, gt)
    if len(pairs) < 3:
        raise SystemExit('too few matched poses: %d' % len(pairs))
    model = np.array([est[a] for a, _ in pairs]).T
    data = np.array([gt[b] for _, b in pairs]).T
    err = np.linalg.norm(align(model, data) - data, axis=0)
    res = {'poses_estimated': len(est), 'poses_matched': len(pairs),
           'ate_rmse_m': float(np.sqrt(np.mean(err ** 2))), 'ate_mean_m': float(err.mean()),
           'ate_median_m': float(np.median(err)), 'ate_max_m': float(err.max())}
    print(json.dumps(res))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
