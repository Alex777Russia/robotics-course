from typing import Callable

import numpy as np

from lib.broom_racing import Configuration, XYZConfiguration

SAFE_KAPPA = 0.95
PITCH_MIN = -np.pi / 4
PITCH_MAX = np.pi / 4
FLIGHT_SPEED = 1.0
FINE_STEPS = 500
FAST_STEPS = 50


def _wrap_angle(angle: float) -> float:
    return ((angle + np.pi) % (2 * np.pi)) - np.pi


def _delta_angle(target: float, current: float) -> float:
    return _wrap_angle(target - current)


def _heading_vector(theta: float, phi: float) -> np.ndarray:
    cp = np.cos(phi)
    return np.array(
        [
            np.cos(theta) * cp,
            np.sin(theta) * cp,
            np.sin(phi),
        ],
        dtype=np.float64,
    )


class _ArcLengthBuilder:
    def __init__(self, start: Configuration):
        self.x = float(start.x)
        self.y = float(start.y)
        self.z = float(start.z)
        self.theta = float(start.theta)
        self.phi = float(start.phi)
        self.length = 0.0
        self._samples: list[tuple[float, float, float, float, float, float]] = [
            (0.0, self.x, self.y, self.z, self.theta, self.phi)
        ]

    def checkpoint(self):
        return (
            self.x,
            self.y,
            self.z,
            self.theta,
            self.phi,
            self.length,
            len(self._samples),
        )

    def restore(self, snapshot) -> None:
        self.x, self.y, self.z, self.theta, self.phi, self.length, keep = snapshot
        self._samples = self._samples[:keep]

    def configuration(self) -> Configuration:
        return Configuration(self.x, self.y, self.z, self.theta, self.phi)

    def turn_heading(
        self,
        dtheta: float,
        *,
        curvature: float = SAFE_KAPPA,
        steps: int = FINE_STEPS,
    ) -> None:
        if abs(dtheta) < 1e-12:
            return

        cos_pitch = float(np.cos(self.phi))
        if cos_pitch < 1e-3:
            return

        arc = abs(dtheta) * cos_pitch / curvature
        if arc < 1e-12:
            return

        ds = arc / steps
        theta0 = self.theta
        sin_pitch = float(np.sin(self.phi))

        for i in range(steps):
            local_t = (i + 0.5) / steps
            theta_mid = theta0 + local_t * dtheta

            self.x += ds * FLIGHT_SPEED * np.cos(theta_mid) * cos_pitch
            self.y += ds * FLIGHT_SPEED * np.sin(theta_mid) * cos_pitch
            self.z += ds * FLIGHT_SPEED * sin_pitch
            self.length += ds

            theta_next = theta0 + (i + 1) * dtheta / steps
            self._samples.append((self.length, self.x, self.y, self.z, theta_next, self.phi))

        self.theta = theta0 + dtheta

    def fly_segment(
        self,
        distance: float,
        target_phi: float,
        *,
        curvature: float = SAFE_KAPPA,
        steps: int = FINE_STEPS,
    ) -> None:
        if distance < 1e-12:
            return

        phi0 = self.phi
        phi_goal = float(np.clip(target_phi, PITCH_MIN, PITCH_MAX))
        dphi = phi_goal - phi0

        if abs(dphi) > distance * curvature:
            dphi = np.sign(dphi) * distance * curvature
            phi_goal = phi0 + dphi

        ds = distance / steps
        ct = float(np.cos(self.theta))
        st = float(np.sin(self.theta))

        for i in range(steps):
            local_t = (i + 0.5) / steps
            phi_mid = float(np.clip(phi0 + local_t * dphi, PITCH_MIN, PITCH_MAX))

            self.x += ds * FLIGHT_SPEED * ct * np.cos(phi_mid)
            self.y += ds * FLIGHT_SPEED * st * np.cos(phi_mid)
            self.z += ds * FLIGHT_SPEED * np.sin(phi_mid)
            self.length += ds

            phi_next = float(np.clip(phi0 + (i + 1) * dphi / steps, PITCH_MIN, PITCH_MAX))
            self._samples.append((self.length, self.x, self.y, self.z, self.theta, phi_next))

        self.phi = float(np.clip(phi_goal, PITCH_MIN, PITCH_MAX))

    def make_curve(self) -> Callable[[np.ndarray], Configuration]:
        total = max(self.length, 1e-10)
        samples = np.asarray(self._samples, dtype=np.float64).copy()
        samples[:, 0] /= total
        params = samples[:, 0]

        def curve(s: np.ndarray) -> Configuration:
            q = float(np.clip(np.atleast_1d(s)[0], 0.0, 1.0))

            if len(samples) == 1:
                _, x, y, z, theta, phi = samples[0]
                return Configuration(float(x), float(y), float(z), float(theta), float(phi))

            left_idx = int(np.searchsorted(params, q, side="right") - 1)
            left_idx = max(0, min(left_idx, len(samples) - 2))
            right_idx = left_idx + 1

            a = samples[left_idx]
            b = samples[right_idx]

            if abs(b[0] - a[0]) < 1e-14:
                return Configuration(float(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5]))

            t = float((q - a[0]) / (b[0] - a[0]))
            return Configuration(
                float(a[1] + t * (b[1] - a[1])),
                float(a[2] + t * (b[2] - a[2])),
                float(a[3] + t * (b[3] - a[3])),
                float(a[4] + t * (b[4] - a[4])),
                float(a[5] + t * (b[5] - a[5])),
            )

        return curve


def _apply_recipe(
    path: _ArcLengthBuilder,
    cruise_theta: float,
    cruise_phi: float,
    straight_len: float,
    final_theta: float,
    final_phi: float,
    *,
    steps: int,
) -> None:
    path.turn_heading(_delta_angle(cruise_theta, _wrap_angle(path.theta)), steps=steps)

    dphi1 = cruise_phi - path.phi
    if abs(dphi1) > 0.01:
        path.fly_segment(abs(dphi1) / SAFE_KAPPA + 0.05, cruise_phi, steps=steps)

    if straight_len > 0.01:
        path.fly_segment(straight_len, cruise_phi, steps=steps)

    dphi2 = final_phi - path.phi
    if abs(dphi2) > 0.01:
        path.fly_segment(abs(dphi2) / SAFE_KAPPA + 0.05, final_phi, steps=steps)

    path.turn_heading(_delta_angle(final_theta, _wrap_angle(path.theta)), steps=steps)


def _prefix_shift(
    start_theta: float,
    start_phi: float,
    cruise_theta: float,
    cruise_phi: float,
    *,
    steps: int,
) -> np.ndarray:
    probe = _ArcLengthBuilder(Configuration(0.0, 0.0, 0.0, start_theta, start_phi))
    probe.turn_heading(_delta_angle(cruise_theta, _wrap_angle(probe.theta)), steps=steps)

    if abs(cruise_phi - probe.phi) > 0.01:
        probe.fly_segment(abs(cruise_phi - probe.phi) / SAFE_KAPPA + 0.05, cruise_phi, steps=steps)

    return np.array([probe.x, probe.y, probe.z], dtype=np.float64)


def _suffix_shift(
    cruise_theta: float,
    cruise_phi: float,
    final_theta: float,
    final_phi: float,
    *,
    steps: int,
) -> np.ndarray:
    probe = _ArcLengthBuilder(Configuration(0.0, 0.0, 0.0, cruise_theta, cruise_phi))

    if abs(final_phi - probe.phi) > 0.01:
        probe.fly_segment(abs(final_phi - probe.phi) / SAFE_KAPPA + 0.05, final_phi, steps=steps)

    probe.turn_heading(_delta_angle(final_theta, _wrap_angle(probe.theta)), steps=steps)
    return np.array([probe.x, probe.y, probe.z], dtype=np.float64)


def _distance_to_xyz(path: _ArcLengthBuilder, gx: float, gy: float, gz: float) -> float:
    return float(np.sqrt((path.x - gx) ** 2 + (path.y - gy) ** 2 + (path.z - gz) ** 2))


def _try_local_correction(
    path: _ArcLengthBuilder,
    checkpoint,
    gx: float,
    gy: float,
    gz: float,
    cruise_theta: float,
    cruise_phi: float,
    straight_len: float,
    final_theta: float,
    final_phi: float,
) -> bool:
    target_xyz = np.array([gx, gy, gz], dtype=np.float64)
    tail_shift = _suffix_shift(
        cruise_theta,
        cruise_phi,
        final_theta,
        final_phi,
        steps=FINE_STEPS,
    )

    for _ in range(3):
        path.restore(checkpoint)

        path.turn_heading(_delta_angle(cruise_theta, _wrap_angle(path.theta)))

        if abs(cruise_phi - path.phi) > 0.01:
            path.fly_segment(abs(cruise_phi - path.phi) / SAFE_KAPPA + 0.05, cruise_phi)

        if straight_len > 0.01:
            path.fly_segment(straight_len, cruise_phi)

        before_tail = np.array([path.x, path.y, path.z], dtype=np.float64)
        desired_before_tail = target_xyz - tail_shift
        correction = desired_before_tail - before_tail
        correction_norm = float(np.linalg.norm(correction))

        if correction_norm > 0.01:
            corr_theta = float(np.arctan2(correction[1], correction[0]))
            corr_xy = float(np.hypot(correction[0], correction[1]))
            corr_phi = float(np.clip(np.arctan2(correction[2], corr_xy), PITCH_MIN, PITCH_MAX))

            path.turn_heading(_delta_angle(corr_theta, _wrap_angle(path.theta)))

            if abs(corr_phi - path.phi) > 0.01:
                path.fly_segment(abs(corr_phi - path.phi) / SAFE_KAPPA + 0.05, corr_phi)

            path.fly_segment(correction_norm, corr_phi)

            path.turn_heading(_delta_angle(cruise_theta, _wrap_angle(path.theta)))

            if abs(cruise_phi - path.phi) > 0.01:
                path.fly_segment(abs(cruise_phi - path.phi) / SAFE_KAPPA + 0.05, cruise_phi)

        if abs(final_phi - path.phi) > 0.01:
            path.fly_segment(abs(final_phi - path.phi) / SAFE_KAPPA + 0.05, final_phi)

        path.turn_heading(_delta_angle(final_theta, _wrap_angle(path.theta)))

        if _distance_to_xyz(path, gx, gy, gz) < 0.02:
            return True

    return False


def _try_direct_connection(
    path: _ArcLengthBuilder,
    gx: float,
    gy: float,
    gz: float,
    final_theta: float,
    final_phi: float,
    init_theta: float,
    init_phi: float,
) -> bool:
    checkpoint = path.checkpoint()
    origin = np.array([path.x, path.y, path.z], dtype=np.float64)
    goal = np.array([gx, gy, gz], dtype=np.float64)

    best_err = float("inf")
    best_recipe = (init_theta, init_phi, float(np.linalg.norm(goal - origin)))

    cruise_theta = init_theta
    cruise_phi = init_phi

    for _ in range(50):
        lead = _prefix_shift(path.theta, path.phi, cruise_theta, cruise_phi, steps=FAST_STEPS)
        tail = _suffix_shift(cruise_theta, cruise_phi, final_theta, final_phi, steps=FAST_STEPS)

        residual = goal - origin - lead - tail
        residual_xy = float(np.hypot(residual[0], residual[1]))
        residual_norm = float(np.linalg.norm(residual))

        if residual_norm < 1e-3:
            straight_len = 0.01
            break

        direction = _heading_vector(cruise_theta, cruise_phi)
        straight_len = max(0.01, float(np.dot(residual, direction)))

        predicted = origin + lead + straight_len * direction + tail
        err = float(np.linalg.norm(goal - predicted))

        if err < best_err:
            best_err = err
            best_recipe = (cruise_theta, cruise_phi, straight_len)

        if err < 0.005:
            break

        new_theta = float(np.arctan2(residual[1], residual[0])) if residual_xy > 0.1 else cruise_theta
        if residual_xy > 0.1:
            new_phi = float(np.clip(np.arctan2(residual[2], residual_xy), PITCH_MIN, PITCH_MAX))
        else:
            new_phi = float(PITCH_MAX if residual[2] > 0 else PITCH_MIN if residual[2] < 0 else 0.0)

        cruise_theta = cruise_theta + 0.5 * _delta_angle(new_theta, cruise_theta)
        cruise_phi = float(np.clip(cruise_phi + 0.5 * (new_phi - cruise_phi), PITCH_MIN, PITCH_MAX))

    cruise_theta, cruise_phi, straight_len = best_recipe
    path.restore(checkpoint)
    _apply_recipe(
        path,
        cruise_theta,
        cruise_phi,
        straight_len,
        final_theta,
        final_phi,
        steps=FINE_STEPS,
    )

    err = _distance_to_xyz(path, gx, gy, gz)
    if err < 0.02:
        return True

    if 0.02 < err < 5.0:
        if _try_local_correction(
            path,
            checkpoint,
            gx,
            gy,
            gz,
            cruise_theta,
            cruise_phi,
            straight_len,
            final_theta,
            final_phi,
        ):
            return True

    path.restore(checkpoint)
    return False


def _plan_with_detour(
    path: _ArcLengthBuilder,
    gx: float,
    gy: float,
    gz: float,
    final_theta: float,
    final_phi: float,
) -> None:
    checkpoint = path.checkpoint()
    start_cfg = Configuration(path.x, path.y, path.z, path.theta, path.phi)
    start_xyz = np.array([start_cfg.x, start_cfg.y, start_cfg.z], dtype=np.float64)
    goal_xyz = np.array([gx, gy, gz], dtype=np.float64)

    dz = gz - start_cfg.z
    descent_phi = PITCH_MIN if dz < 0 else PITCH_MAX
    sin_descent = float(np.sin(descent_phi))
    cos_descent = float(np.cos(descent_phi))

    goal_xy = np.array([gx - start_cfg.x, gy - start_cfg.y], dtype=np.float64)
    goal_xy_dist = float(np.linalg.norm(goal_xy))
    horiz_per_vert = abs(cos_descent / sin_descent)
    horiz_needed = abs(dz) * horiz_per_vert

    best_err = float("inf")
    best_plan = None

    def evaluate_candidate(
        away_theta: float,
        away_len: float,
        descent_theta: float,
        descent_len: float,
    ):
        sim = _ArcLengthBuilder(start_cfg)

        if away_len > 0.01:
            sim.turn_heading(_delta_angle(away_theta, _wrap_angle(sim.theta)), steps=FAST_STEPS)
            sim.fly_segment(away_len, 0.0, steps=FAST_STEPS)

        sim.turn_heading(_delta_angle(descent_theta, _wrap_angle(sim.theta)), steps=FAST_STEPS)

        if abs(descent_phi - sim.phi) > 0.01:
            sim.fly_segment(abs(descent_phi - sim.phi) / SAFE_KAPPA + 0.05, descent_phi, steps=FAST_STEPS)

        if descent_len > 0.01:
            sim.fly_segment(descent_len, descent_phi, steps=FAST_STEPS)

        cruise_theta = final_theta
        cruise_phi = final_phi
        straight_len = 0.01

        for _ in range(10):
            remain = goal_xyz - np.array([sim.x, sim.y, sim.z], dtype=np.float64)
            remain_xy = float(np.hypot(remain[0], remain[1]))
            remain_norm = float(np.linalg.norm(remain))

            if remain_norm < 0.01:
                break

            theta_to_goal = float(np.arctan2(remain[1], remain[0])) if remain_xy > 0.01 else final_theta
            phi_to_goal = float(
                np.clip(np.arctan2(remain[2], remain_xy) if remain_xy > 0.01 else 0.0, PITCH_MIN, PITCH_MAX)
            )

            lead = _prefix_shift(sim.theta, sim.phi, theta_to_goal, phi_to_goal, steps=FAST_STEPS)
            tail = _suffix_shift(theta_to_goal, phi_to_goal, final_theta, final_phi, steps=FAST_STEPS)

            residual = remain - lead - tail
            residual_xy = float(np.hypot(residual[0], residual[1]))

            if residual_xy > 0.1:
                cruise_theta = float(np.arctan2(residual[1], residual[0]))
                cruise_phi = float(np.clip(np.arctan2(residual[2], residual_xy), PITCH_MIN, PITCH_MAX))
            else:
                cruise_theta = theta_to_goal
                cruise_phi = phi_to_goal

            straight_len = max(0.01, float(np.dot(residual, _heading_vector(cruise_theta, cruise_phi))))

        _apply_recipe(
            sim,
            cruise_theta,
            cruise_phi,
            straight_len,
            final_theta,
            final_phi,
            steps=FAST_STEPS,
        )

        err = float(np.linalg.norm(goal_xyz - np.array([sim.x, sim.y, sim.z], dtype=np.float64)))
        return err, (cruise_theta, cruise_phi, straight_len)

    goal_theta_xy = float(np.arctan2(goal_xy[1], goal_xy[0])) if goal_xy_dist > 0.01 else 0.0
    away_options = [
        goal_theta_xy + np.pi,
        goal_theta_xy + np.pi / 2,
        goal_theta_xy - np.pi / 2,
        goal_theta_xy + 3 * np.pi / 4,
        goal_theta_xy - 3 * np.pi / 4,
    ]

    base_away = max(0.0, horiz_needed - goal_xy_dist)

    for away_theta in away_options:
        for away_scale in [0.0, 0.5, 1.0, 1.5, 2.0]:
            away_len = base_away * away_scale + 1.0

            after_away = start_xyz + np.array(
                [away_len * np.cos(away_theta), away_len * np.sin(away_theta), 0.0],
                dtype=np.float64,
            )
            vec_to_goal = goal_xyz - after_away
            descent_theta = float(np.arctan2(vec_to_goal[1], vec_to_goal[0]))

            nominal_descent_len = abs(dz) / abs(sin_descent) if abs(sin_descent) > 0.1 else 10.0

            for descent_scale in [0.7, 0.85, 1.0, 1.15, 1.3]:
                descent_len = nominal_descent_len * descent_scale
                err, tail_params = evaluate_candidate(away_theta, away_len, descent_theta, descent_len)

                if err < best_err:
                    best_err = err
                    best_plan = (away_theta, away_len, descent_theta, descent_len, tail_params)

                if err < 0.02:
                    break

            if best_err < 0.02:
                break

        if best_err < 0.02:
            break

    if best_plan is None:
        fallback_away = goal_theta_xy + np.pi
        fallback_away_len = horiz_needed
        fallback_descent_theta = goal_theta_xy
        fallback_descent_len = abs(dz) / abs(sin_descent) if abs(sin_descent) > 0.1 else 10.0
        _, tail_params = evaluate_candidate(
            fallback_away,
            fallback_away_len,
            fallback_descent_theta,
            fallback_descent_len,
        )
        best_plan = (
            fallback_away,
            fallback_away_len,
            fallback_descent_theta,
            fallback_descent_len,
            tail_params,
        )

    away_theta, away_len, descent_theta, descent_len, (cruise_theta, cruise_phi, straight_len) = best_plan

    path.restore(checkpoint)

    if away_len > 0.01:
        path.turn_heading(_delta_angle(away_theta, _wrap_angle(path.theta)))
        path.fly_segment(away_len, 0.0)

    path.turn_heading(_delta_angle(descent_theta, _wrap_angle(path.theta)))

    if abs(descent_phi - path.phi) > 0.01:
        path.fly_segment(abs(descent_phi - path.phi) / SAFE_KAPPA + 0.05, descent_phi)

    if descent_len > 0.01:
        path.fly_segment(descent_len, descent_phi)

    _apply_recipe(
        path,
        cruise_theta,
        cruise_phi,
        straight_len,
        final_theta,
        final_phi,
        steps=FINE_STEPS,
    )


def _connect_to_target(
    path: _ArcLengthBuilder,
    gx: float,
    gy: float,
    gz: float,
    final_theta: float,
    final_phi: float,
) -> None:
    dx = gx - path.x
    dy = gy - path.y
    dz = gz - path.z

    flat_dist = float(np.hypot(dx, dy))
    total_dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
    if total_dist < 1e-3:
        return

    direct_theta = float(np.arctan2(dy, dx)) if flat_dist > 1e-9 else final_theta
    raw_phi = (
        float(np.arctan2(dz, flat_dist))
        if flat_dist > 1e-9
        else float(PITCH_MAX if dz > 0 else PITCH_MIN if dz < 0 else 0.0)
    )
    cruise_phi = float(np.clip(raw_phi, PITCH_MIN, PITCH_MAX))

    if abs(raw_phi) <= PITCH_MAX + 0.05:
        if _try_direct_connection(
            path,
            gx,
            gy,
            gz,
            final_theta,
            final_phi,
            direct_theta,
            cruise_phi,
        ):
            return

    _plan_with_detour(path, gx, gy, gz, final_theta, final_phi)


def gate_pass(
    start: Configuration,
    goal: Configuration,
) -> Callable[[np.ndarray], Configuration]:
    path = _ArcLengthBuilder(start)
    _connect_to_target(path, goal.x, goal.y, goal.z, goal.theta, goal.phi)
    return path.make_curve()


def catch_snitch(
    start: Configuration,
    goal_xyz: XYZConfiguration,
) -> Callable[[np.ndarray], Configuration]:
    dx = goal_xyz.x - start.x
    dy = goal_xyz.y - start.y
    dz = goal_xyz.z - start.z
    flat = float(np.hypot(dx, dy))

    goal_theta = float(np.arctan2(dy, dx)) if flat > 1e-6 else start.theta
    if flat > 1e-6:
        goal_phi = float(np.clip(np.arctan2(dz, flat), PITCH_MIN, PITCH_MAX))
    else:
        goal_phi = float(PITCH_MAX if dz > 0 else PITCH_MIN if dz < 0 else 0.0)

    path = _ArcLengthBuilder(start)
    _connect_to_target(path, goal_xyz.x, goal_xyz.y, goal_xyz.z, goal_theta, goal_phi)
    return path.make_curve()


def _has_heading(cfg) -> bool:
    return hasattr(cfg, "theta") and hasattr(cfg, "phi")


def catch_ball_and_gate(
    start: Configuration,
    intermediate_goal,
    final_goal,
) -> Callable[[np.ndarray], Configuration]:
    if _has_heading(intermediate_goal) and not _has_heading(final_goal):
        gate = intermediate_goal
        ball = final_goal
    else:
        ball = intermediate_goal
        gate = final_goal

    dx_bg = gate.x - ball.x
    dy_bg = gate.y - ball.y
    dz_bg = gate.z - ball.z
    flat_bg = float(np.hypot(dx_bg, dy_bg))

    ball_to_gate_theta = float(np.arctan2(dy_bg, dx_bg)) if flat_bg > 1e-6 else gate.theta
    ball_to_gate_phi = float(np.clip(np.arctan2(dz_bg, flat_bg), PITCH_MIN, PITCH_MAX)) if flat_bg > 1e-6 else 0.0

    dx_sb = ball.x - start.x
    dy_sb = ball.y - start.y
    dz_sb = ball.z - start.z
    flat_sb = float(np.hypot(dx_sb, dy_sb))
    start_to_ball_theta = float(np.arctan2(dy_sb, dx_sb)) if flat_sb > 1e-6 else start.theta

    turn_at_ball = abs(_delta_angle(ball_to_gate_theta, start_to_ball_theta))
    turn_at_gate = abs(_delta_angle(gate.theta, ball_to_gate_theta))

    if turn_at_ball > np.pi / 2 and turn_at_gate > np.pi / 2:
        interm_theta = gate.theta
        interm_phi = gate.phi
    elif turn_at_gate > 2.5:
        interm_theta = gate.theta
        interm_phi = ball_to_gate_phi
    else:
        interm_theta = ball_to_gate_theta
        interm_phi = ball_to_gate_phi

    path = _ArcLengthBuilder(start)
    _connect_to_target(path, ball.x, ball.y, ball.z, interm_theta, interm_phi)
    _connect_to_target(path, gate.x, gate.y, gate.z, gate.theta, gate.phi)
    return path.make_curve()
