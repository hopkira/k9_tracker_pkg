"""Fixed-height ranging solver. Pure numpy/scipy; no ROS or temporal prior."""
from itertools import combinations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


@dataclass
class Fix:
    position: np.ndarray
    residuals: np.ndarray
    inliers: np.ndarray
    rms: float
    condition: float
    status: str


def solve(anchors, ranges, height=.65, sigma=.08, gate=.20,
          ambiguity_distance=.40, ambiguity_cost=.10, max_condition=30.):
    """Ten triples for five ranges; multi-start candidates, consensus, refinement.

    Residual is predicted minus observed range. Thresholds are provisional.
    Returns (Fix or None, reason). A valid fix needs >=3 non-collinear XY anchors.
    """
    a = np.asarray(anchors, dtype=float)
    r = np.asarray(ranges, dtype=float)
    if a.shape != (len(r), 3) or len(r) < 3 or len(r) > 5:
        return None, 'need_three_to_five_ranges'
    if not np.isfinite(a).all() or not np.isfinite(r).all() or np.any(r <= 0):
        return None, 'invalid_ranges'
    if sigma <= 0 or gate <= 0 or not np.isfinite(height):
        raise ValueError('invalid solver parameters')
    if np.linalg.matrix_rank(a[:, :2] - a[0, :2], tol=1e-6) < 2:
        return None, 'collinear_anchors'

    def residual(xy, idx):
        pos = np.array([xy[0], xy[1], height])
        return np.linalg.norm(a[idx] - pos, axis=1) - r[idx]

    def jacobian(xy, idx):
        delta = xy-a[idx, :2]
        distance = np.sqrt(np.sum(delta**2, axis=1)+(height-a[idx, 2])**2)
        return delta/np.maximum(distance[:, None], 1e-9)

    all_idx = np.arange(len(r))
    candidates = []
    for triple in combinations(all_idx, 3):
        idx = np.array(triple)
        if np.linalg.matrix_rank(a[idx, :2]-a[idx[0], :2], tol=1e-6) < 2:
            continue
        # Squared-range linear solution is only a seed, never the final fit.
        b = a[idx]
        rhs = (r[idx[0]]**2-r[idx[1:]]**2
               + np.sum(b[1:, :2]**2, axis=1)-np.sum(b[0, :2]**2)
               + (height-b[1:, 2])**2-(height-b[0, 2])**2)
        seed = np.linalg.lstsq(2*(b[1:, :2]-b[0, :2]), rhs, rcond=None)[0]
        # Two mirrored seeds from the widest pair cover both circle branches.
        i, j = max(combinations(idx, 2), key=lambda pair:
                   np.linalg.norm(a[pair[0], :2]-a[pair[1], :2]))
        delta = a[j, :2]-a[i, :2]
        baseline = np.linalg.norm(delta)
        direction = delta/baseline
        normal = np.array([-direction[1], direction[0]])
        ri2 = max(0., r[i]**2-(height-a[i, 2])**2)
        rj2 = max(0., r[j]**2-(height-a[j, 2])**2)
        along = (ri2-rj2+baseline**2)/(2*baseline)
        middle = a[i, :2]+along*direction
        across = np.sqrt(max(0., ri2-along**2))
        # Nonintersecting noisy circles still need seeds on both sides.
        if across < .05:
            across = max(.1, float(np.median(r[idx]))*.5)
        starts = [seed, middle+across*normal, middle-across*normal]
        for start in starts:
            fit = least_squares(lambda xy: residual(xy, idx), start,
                                jac=lambda xy: jacobian(xy, idx), max_nfev=60)
            if not fit.success or not np.isfinite(fit.x).all():
                continue
            if any(np.linalg.norm(fit.x-c)<.02 for c in candidates):
                continue
            candidates.append(fit.x)
    # In survey_006 the reported range errors are predominantly positive
    # (multipath / body occlusion).  Allow a wider negative residual before
    # rejecting a candidate, while keeping the positive residual gate tight:
    # a measurement much longer than prediction is more plausible than a
    # prediction much longer than a direct range measurement.
    def inlier_mask(errors):
        return (errors >= -0.35) & (errors <= gate)

    def cost_for(errors):
        asym = np.where(
            errors > 0.0,
            errors / gate,
            (errors / 0.35) * 0.75,
        )
        return float(np.mean(np.minimum(asym * asym, 1.0)))

    ranked = []
    for xy in candidates:
        errors = residual(xy, all_idx)
        mask = inlier_mask(errors)
        if mask.sum() < 3:
            continue
        # Refit a stable consensus with robust loss, then score ALL ranges.
        for _ in range(3):
            idx = all_idx[mask]
            weights = np.where(
                errors[idx] < 0.0, 0.55, 1.0
            )
            fit = least_squares(
                lambda x: residual(x, idx) * weights / sigma,
                xy,
                jac=lambda x: jacobian(x, idx) * weights[:, None] / sigma,
                loss='soft_l1', f_scale=1., max_nfev=60,
            )
            if not fit.success:
                break
            xy = fit.x
            errors = residual(xy, all_idx)
            updated = inlier_mask(errors)
            if np.array_equal(mask, updated):
                break
            mask = updated
            if mask.sum() < 3:
                break
        if not fit.success or mask.sum() < 3:
            continue
        cost = cost_for(errors)
        ranked.append((-int(mask.sum()), cost, xy.copy(), errors, mask.copy()))
    if not ranked:
        return None, 'no_consensus'
    ranked.sort(key=lambda c: c[:2])
    best = ranked[0]
    for other in ranked[1:]:
        if (other[0] == best[0] and other[1]-best[1] <= ambiguity_cost
                and np.linalg.norm(other[2]-best[2]) > ambiguity_distance):
            return None, 'ambiguous'
    _, _, xy, errors, mask = best
    pos = np.array([*xy, height])
    distance = np.linalg.norm(a[mask]-pos, axis=1)
    jac = (pos[:2]-a[mask, :2])/np.maximum(distance[:, None], 1e-9)
    sv = np.linalg.svd(jac, compute_uv=False)
    condition = float(sv[0]/max(sv[-1], 1e-12))
    if condition > max_condition:
        return None, 'weak_geometry'
    return Fix(pos, errors, mask, float(np.sqrt(np.mean(errors[mask]**2))),
               condition, 'ok' if mask.sum() >= 4 else 'degraded'), 'accepted'
