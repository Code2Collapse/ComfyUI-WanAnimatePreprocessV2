"""L7.19: temporal filtering of body + hand keypoints, and single-subject person tracking.

Pure numpy, no ComfyUI import, so every guarantee is testable offline. Used by PoseAndFaceDetectionV2 only when the
user picks a non-default option (keypoint_smoothing != "off", person_selection != "largest"); the defaults never call
into this module, so default output stays bit-identical.

Methods (written from the papers, no code copied):

* One-Euro filter - Casiez, Roussel, Vogel, "1 Euro Filter: A Simple Speed-based Low-pass Filter for Noisy Input in
  Interactive Systems", CHI 2012, doi:10.1145/2207676.2208639. Same formula as gaze_blendshape.OneEuroFilter, but
  vectorised over all joints/axes and run forward + backward (zero-phase), like nodes._smooth_1d.
* Kalman - constant-velocity model with continuous white-noise acceleration, measurement variance scaled by 1/confidence,
  missing frames predicted through (no update), then a Rauch-Tung-Striebel backward pass (offline, zero lag on average).
* Person tracking - SORT-style single-target association (IoU with a motion-predicted box, Bewley et al. 2016,
  arXiv:1602.00763) with an observation-based velocity over several frames as in OC-SORT (Cao et al., CVPR 2023,
  arXiv:2203.14360). ByteTrack (arXiv:2110.06864) associates low-score boxes too; the YOLO wrapper here already keeps
  every box above detection_threshold (default 0.05), so there is no separate low-score stage.

Coordinates are normalised by a per-clip person scale (median person-box height in pixels) before filtering, so the
parameters mean the same thing at any resolution: meas/process std are in "person heights", one-euro speed in person
heights per second.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

# COCO-WholeBody 133: 0-16 body, 17-22 feet, 23-90 face (68), 91-111 left hand, 112-132 right hand.
# The face is deliberately NOT smoothed: its 68 points carry the expression the face encoder must see, and the crop
# path already has its own filters (crop_mode / smoothing_method).
BODY_FEET_IDX = tuple(range(0, 23))
HAND_IDX = tuple(range(91, 133))
BODY_HAND_IDX = BODY_FEET_IDX + HAND_IDX

KEYPOINT_SMOOTHING_METHODS = ("off", "one_euro", "kalman")
PERSON_SELECTION_MODES = ("largest", "track")


# ---------------------------------------------------------------------------------------------------------------------
# One-Euro (vectorised, gap-aware, zero-phase)
# ---------------------------------------------------------------------------------------------------------------------
def _alpha(cutoff, freq):
    tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
    te = 1.0 / max(freq, 1e-6)
    return 1.0 / (1.0 + tau / te)


def _one_euro_pass(z, valid, freq, min_cutoff, beta, d_cutoff=1.0):
    """Causal one-euro over axis 0 of ``z`` (T, N). Invalid samples are left as they are and reset the state, so a
    gap never smears a stale position into the next run."""
    T = z.shape[0]
    out = z.copy()
    x_prev = np.zeros(z.shape[1:], np.float64)
    dx_prev = np.zeros(z.shape[1:], np.float64)
    live = np.zeros(z.shape[1:], bool)
    a_d = _alpha(d_cutoff, freq)
    for t in range(T):
        v = valid[t]
        x = z[t]
        dx = (x - x_prev) * freq
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        a = _alpha(min_cutoff + beta * np.abs(dx_hat), freq)
        x_hat = a * x + (1.0 - a) * x_prev
        cont = v & live            # continuing a run: filtered value
        start = v & ~live          # first sample of a run: passes through, starts the state
        res = np.where(cont, x_hat, x)
        out[t] = np.where(v, res, z[t])
        x_prev = np.where(cont, x_hat, np.where(start, x, x_prev))
        dx_prev = np.where(cont, dx_hat, np.where(start, 0.0, dx_prev))
        live = v
    return out


def one_euro_zero_phase(z, valid, *, freq=30.0, min_cutoff=1.0, beta=1.0):
    z = np.asarray(z, np.float64)
    valid = np.asarray(valid, bool)
    fwd = _one_euro_pass(z, valid, freq, min_cutoff, beta)
    bwd = _one_euro_pass(z[::-1], valid[::-1], freq, min_cutoff, beta)[::-1]
    return np.where(valid, 0.5 * (fwd + bwd), z)


# ---------------------------------------------------------------------------------------------------------------------
# Kalman constant-velocity + RTS smoother (vectorised over N independent scalar tracks)
# ---------------------------------------------------------------------------------------------------------------------
def kalman_rts(z, weight, *, dt=1.0 / 30.0, meas_std=0.01, process_std=2.0):
    """Smooth ``z`` (T, N). ``weight`` (T, N) in [0, 1]: 0 = missing (predict only), otherwise the measurement variance
    is meas_std**2 / weight (a low-confidence keypoint is trusted less). Missing samples are returned unchanged."""
    z = np.asarray(z, np.float64)
    w = np.asarray(weight, np.float64)
    T, N = z.shape
    valid = w > 0
    q = float(process_std) ** 2
    Q00, Q01, Q11 = q * dt ** 3 / 3.0, q * dt ** 2 / 2.0, q * dt
    R = (float(meas_std) ** 2) / np.maximum(w, 1e-3)

    # filtered and predicted states / covariances (P symmetric: store 00, 01, 11)
    xf = np.zeros((T, N, 2)); Pf = np.zeros((T, N, 3))
    xp = np.zeros((T, N, 2)); Pp = np.zeros((T, N, 3))
    x = np.zeros((N, 2)); P = np.zeros((N, 3))
    live = np.zeros(N, bool)
    for t in range(T):
        # predict (F = [[1, dt], [0, 1]])
        x_pr = np.stack([x[:, 0] + dt * x[:, 1], x[:, 1]], 1)
        p00 = P[:, 0] + 2 * dt * P[:, 1] + dt * dt * P[:, 2] + Q00
        p01 = P[:, 1] + dt * P[:, 2] + Q01
        p11 = P[:, 2] + Q11
        # tracks that have not started yet: initialise on the first valid measurement
        init = valid[t] & ~live
        x_pr[init, 0] = z[t, init]; x_pr[init, 1] = 0.0
        p00 = np.where(init, R[t], p00)
        p01 = np.where(init, 0.0, p01)
        p11 = np.where(init, 1.0, p11)  # (person heights / s)^2: a loose prior on the speed
        xp[t, :, :] = x_pr; Pp[t] = np.stack([p00, p01, p11], 1)
        # update (H = [1, 0])
        upd = valid[t] & live
        S = p00 + R[t]
        k0 = p00 / S; k1 = p01 / S
        innov = z[t] - x_pr[:, 0]
        xu = np.stack([x_pr[:, 0] + k0 * innov, x_pr[:, 1] + k1 * innov], 1)
        u00 = (1 - k0) * p00; u01 = (1 - k0) * p01; u11 = p11 - k1 * p01
        x = np.where(upd[:, None], xu, x_pr)
        P = np.where(upd[:, None], np.stack([u00, u01, u11], 1), np.stack([p00, p01, p11], 1))
        live = live | valid[t]
        xf[t] = x; Pf[t] = P

    # RTS backward pass: C = Pf F^T Pp(t+1)^-1
    xs = xf.copy()   # the mean recursion needs only Pf and Pp, not the smoothed covariance
    for t in range(T - 2, -1, -1):
        a00, a01, a11 = Pf[t, :, 0], Pf[t, :, 1], Pf[t, :, 2]
        # Pf F^T = [[a00 + dt a01, a01], [a01 + dt a11, a11]]
        m00, m01, m10, m11 = a00 + dt * a01, a01, a01 + dt * a11, a11
        b00, b01, b11 = Pp[t + 1, :, 0], Pp[t + 1, :, 1], Pp[t + 1, :, 2]
        det = np.maximum(b00 * b11 - b01 * b01, 1e-18)
        i00, i01, i11 = b11 / det, -b01 / det, b00 / det
        c00 = m00 * i00 + m01 * i01; c01 = m00 * i01 + m01 * i11
        c10 = m10 * i00 + m11 * i01; c11 = m10 * i01 + m11 * i11
        d0 = xs[t + 1, :, 0] - xp[t + 1, :, 0]
        d1 = xs[t + 1, :, 1] - xp[t + 1, :, 1]
        ok = live_from(valid, t)  # only smooth tracks that have started by t+1 and t
        ns0 = xf[t, :, 0] + c00 * d0 + c01 * d1
        ns1 = xf[t, :, 1] + c10 * d0 + c11 * d1
        xs[t, :, 0] = np.where(ok, ns0, xf[t, :, 0])
        xs[t, :, 1] = np.where(ok, ns1, xf[t, :, 1])
    return np.where(valid, xs[:, :, 0], z)


def live_from(valid, t):
    """True for tracks that had a valid sample at or before t (their state at t is real, not the zero init)."""
    return valid[: t + 1].any(axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# Public: smooth a (T, 133, 3) keypoint sequence
# ---------------------------------------------------------------------------------------------------------------------
def smooth_keypoint_sequence(kp2ds, method="off", *, scale=1.0, fps=30.0, joints=BODY_HAND_IDX,
                             one_euro_min_cutoff=1.0, one_euro_beta=3.0,
                             kalman_meas_std=0.01, kalman_process_std=2.0):
    """Return the keypoints with body + hand joints temporally smoothed.

    ``kp2ds`` (T, K, 3) pixel x, y, confidence. A keypoint whose confidence is 0 (pose_threshold zeroes those) is
    missing: it is neither used nor changed. Confidence is never modified. ``method == "off"`` returns the SAME array
    object (the default path does no work at all). ``scale`` = person height in pixels (normaliser).
    """
    if method == "off" or method is None:
        return kp2ds
    if method not in KEYPOINT_SMOOTHING_METHODS:
        raise ValueError(f"keypoint_smoothing must be one of {KEYPOINT_SMOOTHING_METHODS}, got {method!r}")
    kp = np.asarray(kp2ds)
    if kp.ndim != 3 or kp.shape[0] < 3 or kp.shape[2] < 3:
        return kp2ds
    J = [j for j in joints if j < kp.shape[1]]
    if not J:
        return kp2ds
    s = float(scale) if scale and scale > 0 else 1.0
    T = kp.shape[0]
    conf = kp[:, J, 2].astype(np.float64)                              # (T, nJ)
    xy = kp[:, J, :2].astype(np.float64) / s                            # (T, nJ, 2)
    z = xy.reshape(T, -1)                                               # (T, nJ*2), x/y interleaved per joint
    c2 = np.repeat(conf, 2, axis=1)
    valid = c2 > 0
    if method == "one_euro":
        sm = one_euro_zero_phase(z, valid, freq=float(fps), min_cutoff=float(one_euro_min_cutoff),
                                 beta=float(one_euro_beta))
    else:
        sm = kalman_rts(z, np.clip(c2, 0.0, 1.0), dt=1.0 / max(float(fps), 1e-3),
                        meas_std=float(kalman_meas_std), process_std=float(kalman_process_std))
    out = kp.copy()
    out[:, J, :2] = (sm.reshape(T, len(J), 2) * s).astype(out.dtype)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Person selection / tracking
# ---------------------------------------------------------------------------------------------------------------------
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _area(b):
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


class _Track:
    __slots__ = ("tid", "hist", "hist_t", "last", "coast")

    def __init__(self, tid, box, t):
        self.tid, self.hist, self.hist_t, self.last, self.coast = tid, [box], [t], box, 0


class PersonTrackSelector:
    """Follow ONE person through a clip, by tracking EVERY detected person and reporting one of the tracks.

    Tracking all of them is what makes a crossing work: when the other person walks in front of the target, their box
    is claimed by their OWN track (it overlaps their own prediction best), so it is not handed to the target.

    * Frame of first detection: the target is the largest box - the same person the default 'largest' mode picks.
    * Each frame, every (track, detection) pair inside the gate is scored: IoU with the track's motion-predicted box
      minus ``dist_weight`` x centre distance / box diagonal. Velocity is observation-based over the last
      ``vel_window`` matched frames (OC-SORT), so a single noisy box does not fling the prediction. Gate: IoU >=
      ``iou_min`` or distance <= ``gate_diag``; apparent height within ``size_ratio_max``; and, while the track is
      moving, the implied motion must not point backwards (OC-SORT's observation-centric momentum, as a hard gate).
    * Pairs are assigned greedily, best score first (a handful of people per frame; Hungarian buys nothing here).
    * Unmatched target: its predicted box is returned ("coast") for up to ``max_coast`` frames; after that the target
      is re-acquired on the largest box.
    """

    def __init__(self, iou_min=0.05, gate_diag=0.6, dist_weight=0.5, vel_window=3, max_coast=15,
                 min_speed_diag=0.02, size_ratio_max=1.6, size_weight=1.0, ambiguity_margin=0.1, high_score=0.5):
        self.high_score = float(high_score)
        self.size_weight = float(size_weight)
        self.ambiguity_margin = float(ambiguity_margin)
        self.iou_min = float(iou_min)
        self.gate_diag = float(gate_diag)
        self.dist_weight = float(dist_weight)
        self.vel_window = int(vel_window)
        self.max_coast = int(max_coast)
        self.min_speed_diag = float(min_speed_diag)
        self.size_ratio_max = float(size_ratio_max)
        self.tracks: List[_Track] = []
        self.target: Optional[int] = None
        self.next_id = 0
        self.t = -1
        self.reacquired = 0

    @staticmethod
    def _boxes(dets) -> List[np.ndarray]:
        out = []
        for d in dets or []:
            b = d.get("bbox") if isinstance(d, dict) else d
            if b is None or len(b) < 4:
                continue
            b = np.asarray(b, np.float64)
            if len(b) >= 5 and b[4] <= 0:     # the wrapper's "no detection" full-frame placeholder has score -1
                continue
            if b[2] - b[0] <= 1 or b[3] - b[1] <= 1:
                continue
            out.append(b)
        return out

    def _velocity(self, tr):
        """Centre velocity (px/frame) from OBSERVED boxes over up to vel_window frames, or None."""
        if len(tr.hist) < 2:
            return None
        k = min(self.vel_window, len(tr.hist) - 1)
        a, z = tr.hist[-1 - k], tr.hist[-1]
        dtf = max(tr.hist_t[-1] - tr.hist_t[-1 - k], 1)
        return np.array([((z[0] + z[2]) - (a[0] + a[2])) / 2, ((z[1] + z[3]) - (a[1] + a[3])) / 2]) / dtf

    def _predict(self, tr):
        b = tr.last[:4].copy()
        v = self._velocity(tr)
        if v is not None:
            steps = self.t - tr.hist_t[-1]
            b = b + np.array([v[0], v[1], v[0], v[1]]) * steps   # centre moves, size held
        return b

    def _score(self, tr, pred, vel, b):
        diag = math.hypot(pred[2] - pred[0], pred[3] - pred[1]) or 1.0
        pc = ((pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2)
        iou = _iou(pred, b)
        d = math.hypot((b[0] + b[2]) / 2 - pc[0], (b[1] + b[3]) / 2 - pc[1]) / diag
        if iou < self.iou_min and d > self.gate_diag:
            return None
        r = max(float(b[3] - b[1]), 1.0) / max(float(tr.last[3] - tr.last[1]), 1.0)
        if r > self.size_ratio_max or r < 1.0 / self.size_ratio_max:
            return None
        if vel is not None:
            lc = np.array([(tr.last[0] + tr.last[2]) / 2, (tr.last[1] + tr.last[3]) / 2])
            vc = (np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - lc) / max(self.t - tr.hist_t[-1], 1)
            nv, nc = float(np.linalg.norm(vel)), float(np.linalg.norm(vc))
            floor = self.min_speed_diag * diag
            if nv > floor and nc > floor and float(np.dot(vel, vc)) / (nv * nc) < -0.5:
                return None
        # two people at a crossing coincide in position but rarely in apparent size: size agreement breaks the tie
        return iou - self.dist_weight * d - self.size_weight * abs(math.log(r))

    def _new_track(self, box):
        tr = _Track(self.next_id, box, self.t)
        self.next_id += 1
        self.tracks.append(tr)
        return tr

    def select(self, dets) -> Optional[np.ndarray]:
        self.t += 1
        boxes = self._boxes(dets)
        # ByteTrack's two tiers: confident boxes are matched first and are the only ones that may start a track;
        # low-score boxes (a partly occluded person, or a false positive) may only continue an existing track.
        high = [len(b) < 5 or b[4] >= self.high_score for b in boxes]
        preds = {tr.tid: self._predict(tr) for tr in self.tracks}
        pairs = []
        for tr in self.tracks:
            vel = self._velocity(tr)
            for j, b in enumerate(boxes):
                if not high[j]:
                    continue
                s = self._score(tr, preds[tr.tid], vel, b)
                if s is not None:
                    pairs.append((s, tr.tid, j))
        pairs.sort(key=lambda p: -p[0])
        used_t, used_d, match, blocked, contested = set(), set(), {}, set(), set()
        for s, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            if tid == self.target and any(o != tid and j2 == j and s2 >= s - self.ambiguity_margin
                                          for s2, o, j2 in pairs):
                # The box fits another person's track about as well: taking it is a coin toss that would hand the
                # target to the other person. Coast instead (the target's own box returns a few frames later).
                used_t.add(tid); blocked.add(tid); contested.add(j)
                continue
            used_t.add(tid); used_d.add(j); match[tid] = j
        # Second stage (ByteTrack-style, relaxed gate): a box left over that clearly overlaps an unmatched track's
        # prediction continues that track instead of starting a duplicate track of the same person.
        for tr in self.tracks:
            if tr.tid in match or tr.tid in blocked:
                continue
            best_j, best_iou = None, 0.3
            for j, b in enumerate(boxes):
                if j not in used_d:
                    iou = _iou(preds[tr.tid], b)
                    if iou > best_iou:
                        best_j, best_iou = j, iou
            if best_j is not None:
                used_d.add(best_j); match[tr.tid] = best_j
        for tr in list(self.tracks):
            if tr.tid in match:
                b = boxes[match[tr.tid]]
                tr.last = b; tr.coast = 0
                tr.hist.append(b); tr.hist_t.append(self.t)
                if len(tr.hist) > self.vel_window + 1:
                    tr.hist.pop(0); tr.hist_t.pop(0)
            else:
                tr.coast += 1
                if tr.coast > self.max_coast:
                    self.tracks.remove(tr)
        for j, b in enumerate(boxes):
            if high[j] and j not in used_d and j not in contested:   # a contested box is someone's, never a new person
                self._new_track(b)

        tgt = next((tr for tr in self.tracks if tr.tid == self.target), None)
        if tgt is None:
            if not boxes:
                return None
            if self.target is not None:
                self.reacquired += 1
            big = max(boxes, key=_area)     # same subject the default 'largest' mode picks
            tgt = next((tr for tr in self.tracks if tr.hist_t[-1] == self.t and tr.last is big), None)
            if tgt is None:                 # a low-score box or a contested one: start the target's track on it
                tgt = self._new_track(big)
            self.target = tgt.tid
            return tgt.last
        if tgt.coast == 0:
            return tgt.last
        out = preds[tgt.tid]
        return np.concatenate([out[:4], tgt.last[4:5]]) if len(tgt.last) >= 5 else out



def select_largest(dets) -> Optional[np.ndarray]:
    """Reference model of the default: the YOLO wrapper (single_person=True) returns the largest box only."""
    boxes = PersonTrackSelector._boxes(dets)
    return max(boxes, key=_area) if boxes else None


__all__ = [
    "BODY_FEET_IDX", "HAND_IDX", "BODY_HAND_IDX", "KEYPOINT_SMOOTHING_METHODS", "PERSON_SELECTION_MODES",
    "one_euro_zero_phase", "kalman_rts", "smooth_keypoint_sequence", "PersonTrackSelector", "select_largest",
]
