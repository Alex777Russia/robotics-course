from functools import lru_cache
from pathlib import Path

import numpy as np
import pytorch_kinematics as pk
import sympy
import torch
from scipy.optimize import minimize

SO101_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

URDF_PATH = Path(__file__).resolve().parent.parent / "assets" / "so101" / "robot.urdf"


class _SymbolicSO101:
    BASE_X = sympy.Rational(388353, 10_000_000)
    SHOULDER_R = sympy.Rational(69, 1000)
    SHOULDER_Z = sympy.Rational(117, 1000)
    UPPER_ARM = sympy.Rational(11257, 100000)
    FOREARM = sympy.Rational(1349, 10000)
    TOOL_REACH = sympy.Rational(1645, 10000)
    WRIST_ROLL_HOME_BIAS = sympy.Rational(97359, 2_000_000)


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


@lru_cache(maxsize=1)
def _serial_chain() -> pk.SerialChain:
    raw_urdf = URDF_PATH.read_bytes()
    full_chain = pk.build_chain_from_urdf(raw_urdf)
    return pk.SerialChain(full_chain, "gripper_frame_link", "base_link")


@lru_cache(maxsize=1)
def _joint_bounds() -> tuple[np.ndarray, np.ndarray]:
    low, high = _serial_chain().get_joint_limits()
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)


def _joint_bounds_tensor() -> torch.Tensor:
    low, high = _joint_bounds()
    return torch.as_tensor(np.stack([low, high], axis=1), dtype=torch.float32)


def _target_pose_matrix(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array(
        [
            [c, s, 0.0, x],
            [s, -c, 0.0, y],
            [0.0, 0.0, -1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _vector_to_joint_dict(values: np.ndarray | list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return {name: float(arr[i]) for i, name in enumerate(SO101_JOINT_NAMES)}


def _fk_matrix(q: np.ndarray, chain: pk.SerialChain | None = None) -> np.ndarray:
    serial = _serial_chain() if chain is None else chain
    q_tensor = torch.as_tensor(np.asarray(q, dtype=np.float32).reshape(1, -1))
    tf = serial.forward_kinematics(q_tensor)
    return tf.get_matrix()[0].detach().cpu().numpy()


@lru_cache(maxsize=1)
def _compiled_analytical():
    sx, sy, sz, syaw = sympy.symbols("x y z yaw", real=True)
    exprs = so101_downturned_ik_symbolic(sx, sy, sz, syaw)
    ordered = [exprs[name] for name in SO101_JOINT_NAMES]
    return sympy.lambdify((sx, sy, sz, syaw), ordered, "numpy")


def so101_downturned_ik_symbolic(
    x: sympy.Symbol,
    y: sympy.Symbol,
    z: sympy.Symbol,
    yaw: sympy.Symbol,
) -> dict[str, sympy.Expr]:
    geom = _SymbolicSO101

    shoulder_pan = sympy.atan2(-y, x - geom.BASE_X)

    radial_distance = sympy.sqrt((x - geom.BASE_X) ** 2 + y**2)
    shoulder_radial_offset = geom.SHOULDER_R - geom.BASE_X

    wrist_target_z = z + geom.TOOL_REACH
    plane_x = radial_distance - shoulder_radial_offset
    plane_z = wrist_target_z - geom.SHOULDER_Z

    wrist_distance_sq = plane_x**2 + plane_z**2
    wrist_distance = sympy.sqrt(wrist_distance_sq)

    ray_angle_from_vertical = sympy.atan2(plane_x, plane_z)

    shoulder_cos = (
        geom.UPPER_ARM**2 + wrist_distance_sq - geom.FOREARM**2
    ) / (2 * geom.UPPER_ARM * wrist_distance)
    shoulder_internal = sympy.acos(shoulder_cos)
    shoulder_lift = ray_angle_from_vertical - shoulder_internal

    elbow_cos = (
        geom.UPPER_ARM**2 + geom.FOREARM**2 - wrist_distance_sq
    ) / (2 * geom.UPPER_ARM * geom.FOREARM)
    elbow_internal = sympy.acos(elbow_cos)
    elbow_flex = elbow_internal - sympy.pi / 2

    wrist_flex = sympy.pi / 2 - shoulder_lift - elbow_flex
    wrist_roll = yaw - shoulder_pan + sympy.pi - geom.WRIST_ROLL_HOME_BIAS

    return {
        "shoulder_pan": shoulder_pan,
        "shoulder_lift": shoulder_lift,
        "elbow_flex": elbow_flex,
        "wrist_flex": wrist_flex,
        "wrist_roll": wrist_roll,
    }


def analytical_ik_so101_downturned(
    x: float,
    y: float,
    z: float,
    yaw: float,
) -> dict[str, float] | None:
    fn = _compiled_analytical()
    q = np.asarray(fn(x, y, z, yaw), dtype=np.float64)

    if not np.all(np.isfinite(q)):
        return None

    low, high = _joint_bounds()
    wrist_roll_idx = SO101_JOINT_NAMES.index("wrist_roll")
    q[wrist_roll_idx] = _wrap_to_pi(q[wrist_roll_idx])

    if np.any(q < low) or np.any(q > high):
        return None

    return _vector_to_joint_dict(q)


class _FallbackIKScorer:
    def __init__(self, chain: pk.SerialChain, goal_xyz: np.ndarray, yaw: float):
        self.chain = chain
        self.goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        self.cy = float(np.cos(yaw))
        self.sy = float(np.sin(yaw))

    def objective(self, q: np.ndarray) -> float:
        mat = _fk_matrix(q, self.chain)
        pos = mat[:3, 3]
        rot = mat[:3, :3]

        pos_term = float(np.sum((pos - self.goal_xyz) ** 2))
        orient_term = float(np.sum((rot[:, 2] - np.array([0.0, 0.0, -1.0])) ** 2))
        orient_term += float(np.sum((rot[:, 0] - np.array([self.cy, self.sy, 0.0])) ** 2))
        return pos_term + 0.1 * orient_term

    def acceptable(self, q: np.ndarray, pos_tol: float, rot_tol: float) -> bool:
        mat = _fk_matrix(q, self.chain)
        pos = mat[:3, 3]
        rot = mat[:3, :3]

        pos_err = float(np.linalg.norm(pos - self.goal_xyz))
        z_axis_err = float(np.linalg.norm(rot[:, 2] - np.array([0.0, 0.0, -1.0])))
        x_axis = rot[:, 0]
        yaw_err = float(np.arccos(np.clip(x_axis[0] * self.cy + x_axis[1] * self.sy, -1.0, 1.0)))

        return pos_err < pos_tol and z_axis_err < 0.02 and yaw_err < rot_tol


def numerical_ik_so101_downturned(
    x: float,
    y: float,
    z: float,
    yaw: float,
) -> dict[str, float] | None:
    serial = _serial_chain()
    low, high = _joint_bounds()
    goal_xyz = np.array([x, y, z], dtype=np.float64)

    pos_tol = 1e-3
    rot_tol = 5e-2

    target_tf = pk.Transform3d(
        matrix=torch.as_tensor(_target_pose_matrix(x, y, z, yaw)).unsqueeze(0)
    )

    pinv_solver = pk.PseudoInverseIK(
        serial,
        num_retries=2000,
        max_iterations=500,
        early_stopping_any_converged=True,
        joint_limits=_joint_bounds_tensor(),
        pos_tolerance=pos_tol,
        rot_tolerance=rot_tol,
    )

    result = pinv_solver.solve(target_tf)
    candidates = result.solutions[0]
    pos_errors = result.err_pos[0]
    rot_errors = result.err_rot[0]

    good = (pos_errors < pos_tol) & (rot_errors < rot_tol)
    if bool(good.any()):
        merged_error = pos_errors + rot_errors
        masked = torch.where(good, merged_error, torch.full_like(merged_error, torch.inf))
        best_idx = int(masked.argmin().item())
        best_q = candidates[best_idx].detach().cpu().numpy()
        return _vector_to_joint_dict(best_q)

    scorer = _FallbackIKScorer(serial, goal_xyz, yaw)
    bounds = list(zip(low, high))

    base_x = float(_SymbolicSO101.BASE_X)
    pan_seed = np.arctan2(-y, x - base_x)

    for shoulder in np.linspace(-1.5, 1.5, 11):
        for elbow in np.linspace(-1.2, 1.2, 9):
            wrist = np.clip(np.pi / 2 - shoulder - elbow, low[3], high[3])
            for roll in np.linspace(-2.5, 2.5, 7):
                q0 = np.clip(
                    np.array([pan_seed, shoulder, elbow, wrist, roll], dtype=np.float64),
                    low,
                    high,
                )
                try:
                    opt = minimize(
                        scorer.objective,
                        q0,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": 100, "ftol": 1e-10},
                    )
                except Exception:
                    continue

                if scorer.acceptable(opt.x, pos_tol, rot_tol):
                    return _vector_to_joint_dict(opt.x)

    return None
