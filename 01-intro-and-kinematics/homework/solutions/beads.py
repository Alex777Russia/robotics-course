import numpy as np
from scipy.spatial.transform import Rotation as R

JOINT_LIMIT_RADIUS = np.pi / 3


def _angles_to_vertices(link_lengths: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Преобразует длины звеньев и углы суставов в 3D-координаты вершин цепочки."""
    n_links = len(link_lengths)
    n_joints = len(angles)

    if n_joints == 0:
        return np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, float(link_lengths[0])],
            ],
            dtype=np.float64,
        )

    # Добавляем третий угол = 0 для XYZ-представления
    euler_xyz = np.column_stack(
        [
            angles.astype(np.float64),
            np.zeros(n_joints, dtype=np.float64),
        ]
    )
    local_rotations = R.from_euler("xyz", euler_xyz)

    # Безопасное накопление вращений
    cum_rots = [local_rotations[0]]
    for i in range(1, n_joints):
        cum_rots.append(cum_rots[-1] * local_rotations[i])

    # Базовые векторы звеньев (все изначально направлены по Z)
    link_vectors = np.zeros((n_links, 3), dtype=np.float64)
    link_vectors[:, 2] = link_lengths

    # Применяем накопленные вращения к каждому звену
    rotated_links = np.zeros_like(link_vectors)
    rotated_links[0] = link_vectors[0]
    for i in range(n_joints):
        rotated_links[i + 1] = cum_rots[i].apply(link_vectors[i + 1])

    cumulative_positions = np.cumsum(rotated_links, axis=0)
    return np.vstack([np.zeros((1, 3), dtype=np.float64), cumulative_positions])


def _bounding_radius(link_lengths: np.ndarray, angles: np.ndarray) -> float:
    """Вычисляет радиус минимальной описанной сферы (аппроксимация через центр масс)."""
    pts = _angles_to_vertices(link_lengths, angles)
    center = pts.mean(axis=0)
    return float(np.max(np.linalg.norm(pts - center, axis=1)))


def _joint_limits_ok(angles: np.ndarray, cos_threshold: float) -> bool:
    """Проверяет ограничение сферической шапки: cos(θ₁)cos(θ₂) >= cos(π/3)."""
    if len(angles) == 0:
        return True
    cap_values = np.cos(angles[:, 0]) * np.cos(angles[:, 1])
    return bool(np.all(cap_values >= cos_threshold - 1e-8))


def _self_collision_free(points: np.ndarray) -> bool:
    """Проверяет отсутствие пересечений несмежных бусин (радиус 1 → мин. расстояние 2)."""
    count = len(points)
    if count <= 2:
        return True

    diff = points[:, None, :] - points[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)

    # Маска для несмежных пар (i, j где j > i + 1)
    non_adjacent_mask = np.triu(np.ones((count, count), dtype=bool), k=2)
    return bool(np.all(dist_sq[non_adjacent_mask] >= 1.9999**2))


def _candidate_valid(link_lengths: np.ndarray, angles: np.ndarray, cos_threshold: float) -> bool:
    """Полная валидация конфигурации: лимиты суставов + отсутствие коллизий."""
    if not _joint_limits_ok(angles, cos_threshold):
        return False
    pts = _angles_to_vertices(link_lengths, angles)
    return _self_collision_free(pts)


def _spiral_family(
    joint_count: int,
    bend: float,
    twist: float,
    phase: float = 0.0,
) -> np.ndarray:
    """Генерирует спиральную конфигурацию с заданным изгибом, кручением и фазой."""
    idx = np.arange(joint_count, dtype=np.float64)
    phases = phase + twist * idx
    return np.column_stack(
        [
            bend * np.cos(phases),
            bend * np.sin(phases),
        ]
    )


def optimal_bead_config(link_lengths: np.ndarray) -> np.ndarray:
    """
    Находит конфигурацию углов, минимизирующую радиус описанной сферы
    при соблюдении ограничений на суставы и самопересечения.
    """
    n_links = len(link_lengths)
    n_joints = n_links - 1

    if n_joints == 0:
        return np.zeros((0, 2), dtype=np.float64)

    cos_limit = float(np.cos(JOINT_LIMIT_RADIUS))
    max_bend = float(JOINT_LIMIT_RADIUS * 0.99)

    best_radius = float("inf")
    best_angles = None

    def consider(angles: np.ndarray) -> None:
        nonlocal best_radius, best_angles
        if not _candidate_valid(link_lengths, angles, cos_limit):
            return
        radius = _bounding_radius(link_lengths, angles)
        if radius < best_radius:
            best_radius = radius
            best_angles = angles.copy()

    # Этап 1: грубый поиск по сетке параметров спирали
    coarse_bends = np.linspace(0.2, max_bend, 12)
    coarse_twists = np.linspace(0.5, 2.2, 15)
    coarse_phases = np.linspace(0.0, 2 * np.pi, 8)

    for bend in coarse_bends:
        for twist in coarse_twists:
            for phase in coarse_phases:
                consider(_spiral_family(n_joints, bend, twist, phase))

    # Фоллбэк, если ни одна конфигурация не прошла валидацию
    if best_angles is None:
        best_angles = np.zeros((n_joints, 2), dtype=np.float64)
        best_radius = _bounding_radius(link_lengths, best_angles)

    # Этап 2: тонкий поиск вокруг лучшего найденного решения
    seed_bend = float(np.linalg.norm(best_angles[0]))
    if n_joints > 1:
        a0 = float(np.arctan2(best_angles[0, 1], best_angles[0, 0]))
        a1 = float(np.arctan2(best_angles[1, 1], best_angles[1, 0]))
        seed_twist = a1 - a0
        if seed_twist <= 0:
            seed_twist += 2 * np.pi
    else:
        seed_twist = 1.0
    seed_phase = float(np.arctan2(best_angles[0, 1], best_angles[0, 0]))

    fine_bends = np.linspace(max(0.1, seed_bend - 0.15), min(max_bend, seed_bend + 0.15), 8)
    fine_twists = np.linspace(max(0.3, seed_twist - 0.2), min(2.5, seed_twist + 0.2), 8)
    fine_phases = np.linspace(seed_phase - 0.4, seed_phase + 0.4, 6)

    for bend in fine_bends:
        for twist in fine_twists:
            for phase in fine_phases:
                consider(_spiral_family(n_joints, bend, twist, phase))

    return best_angles
