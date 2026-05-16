"""Ball-and-Socket соединение. Задача 2.2."""
import numpy as np
from dataclasses import dataclass

from lib.basic_structs import Vec3
from lib.phys.phys_objects import RigidBody
from lib.phys.constraints.constraints import BallAndSocketPoint, Constraint


def _skew(v: np.ndarray) -> np.ndarray:
    """
    Антисимметричная (кососимметричная) матрица вектора v.

    Свойство: _skew(v) @ u  ≡  v × u

        ⎡ 0   -vz   vy ⎤
        ⎢ vz   0   -vx ⎥
        ⎣-vy   vx   0  ⎦
    """
    vx, vy, vz = v
    return np.array([
        [ 0,   -vz,  vy],
        [ vz,   0,  -vx],
        [-vy,   vx,  0 ],
    ], dtype=float)


def _rotate_local_to_world(rotation_matrix: np.ndarray, local_vec: Vec3) -> np.ndarray:
    """Переводит вектор из локальной системы тела в мировую."""
    return rotation_matrix @ local_vec


def _find_local_anchor(body: RigidBody, anchor_world: np.ndarray) -> np.ndarray:
    """
    Вычисляет положение якоря в локальной системе тела.

        r_local = Rᵀ · (r_world - r_COM)
    """
    offset_world = anchor_world - body.pose.p
    return body.pose.q.rotation_matrix.T @ offset_world


# ---------------------------------------------------------------------------
# Якобиан одного тела для Ball-and-Socket
# ---------------------------------------------------------------------------

def _jacobian_block(sign: float, r_f: np.ndarray) -> np.ndarray:
    """
    Строит блок 3×6 якобиана для одного тела.

    Дифференциал ограничения по скоростям тела (ṙ, ω):

        ±ṙ  ±  ω × r_f  =  ±ṙ  ∓  [r_f]× · ω

    Знак sign = +1 для body_2, sign = -1 для body_1.

    Блок: [ sign·I₃ | -sign·[r_f]× ]

    Пояснение знака перед skew:
        ω × r_f = -[r_f]× · ω,  поэтому
        +ω × r_f  →  -[r_f]× · ω  →  столбцы 3..5 = -[r_f]×  (для body_2)
        -ω × r_f  →  +[r_f]× · ω  →  столбцы 3..5 = +[r_f]×  (для body_1)
    """
    I3 = np.eye(3)
    block = np.zeros((3, 6))
    block[:, 0:3] = sign * I3
    block[:, 3:6] = -sign * _skew(r_f)
    return block


@dataclass
class BallAndSocketJoint(Constraint):
    """
    Шаровое шарнирное соединение двух твёрдых тел.

    Ограничение запрещает относительное смещение якорных точек,
    разрешая произвольные вращения:

        C = (r₂ + r_{f₂}) - (r₁ + r_{f₁}) = 0

    Якорь задаётся в локальной системе body_1; положение якоря
    в локальной системе body_2 вычисляется автоматически при инициализации.
    """

    body_1: RigidBody
    body_2: RigidBody
    anchor_point_body_1_local: Vec3

    # Мировые смещения якорных точек (обновляются каждый шаг)
    _anchor_world_1: np.ndarray = None
    _anchor_world_2: np.ndarray = None

    def __post_init__(self):
        # Положение якоря в мировых координатах при инициализации
        anchor_world = (
            self.body_1.pose.p
            + _rotate_local_to_world(
                self.body_1.pose.q.rotation_matrix,
                self.anchor_point_body_1_local
            )
        )
        # Запоминаем положение якоря в локальной системе body_2
        self.anchor_point_body_2_local = _find_local_anchor(self.body_2, anchor_world)

    @property
    def constrained_bodies(self):
        return [self.body_1, self.body_2]

    @property
    def dim_size(self) -> int:
        return 3  # Три трансляционных степени свободы заблокированы

    def update(self, t_0: float, t_1: float) -> None:
        """Пересчитывает смещения якорных точек в мировых координатах."""
        R1 = self.body_1.pose.q.rotation_matrix
        R2 = self.body_2.pose.q.rotation_matrix
        self._anchor_world_1 = _rotate_local_to_world(R1, self.anchor_point_body_1_local)
        self._anchor_world_2 = _rotate_local_to_world(R2, self.anchor_point_body_2_local)

        self.body_1_fixed_point_world = self._anchor_world_1
        self.body_2_fixed_point_world = self._anchor_world_2

    def get_C(self) -> np.ndarray:
        """
        Вектор нарушения ограничения (3D).

        C = (r₂ + r_{f₂}) - (r₁ + r_{f₁})

        C = 0 означает, что якорные точки совпадают.
        """
        pos_1 = np.array(self.body_1.pose.p)
        pos_2 = np.array(self.body_2.pose.p)
        return (pos_2 + self._anchor_world_2) - (pos_1 + self._anchor_world_1)

    def get_J_updates(self) -> dict:
        """
        Блоки якобиана 3×6 для каждого тела.

        Дифференцируя C по времени:

            Ċ = ṙ₂ + ω₂ × r_{f₂}  -  ṙ₁  -  ω₁ × r_{f₁}  =  J·V

        Блоки:
            J₁ = [-I₃ |  [r_{f₁}]×]   (знак -1 для body_1)
            J₂ = [ I₃ | -[r_{f₂}]×]   (знак +1 для body_2)
        """
        J1 = _jacobian_block(sign=-1.0, r_f=self._anchor_world_1)
        J2 = _jacobian_block(sign=+1.0, r_f=self._anchor_world_2)
        return {
            self.body_1.name: J1,
            self.body_2.name: J2,
        }

    def get_J_dot_V(self) -> np.ndarray:
        """Не требуется для импульсной формулировки."""
        return np.zeros(self.dim_size)


__all__ = ["BallAndSocketPoint", "BallAndSocketJoint"]
