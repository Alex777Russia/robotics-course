"""Метод штрафных функций для обработки контактов. Задача 3."""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from lib.phys.phys_objects import RigidBody, Particle
from lib.phys.contact_forces.handler import ContactHandlerBase
from lib.phys.collisions.collision_detector import Collision


def _contact_velocity(obj, r: np.ndarray) -> np.ndarray:
    """
    Скорость точки контакта тела.

    Для твёрдого тела:
        v_contact = v_COM + ω × r

    Для частицы (нет вращения):
        v_contact = v_COM
    """
    v = np.array(obj.body_velocity)
    if isinstance(obj, RigidBody):
        omega = np.array(obj.angular_velocity)
        v = v + np.cross(omega, r)
    return v


def _normal_force(v_rel: np.ndarray, n: np.ndarray,
                  depth: float, k_s: float, k_d: float) -> Tuple[np.ndarray, float]:
    """
    Нормальная сила пружины-демпфера.

        Fₙ = -(k_s·d + k_d·vₙ) · n̂

    Args:
        v_rel: Относительная скорость в точке контакта (obj_a - obj_b)
        n: Нормаль контакта (от obj_b к obj_a)
        depth: Глубина проникновения
        k_s: Жёсткость пружины
        k_d: Коэффициент демпфирования

    Returns:
        (F_n_vec, F_n_magnitude): вектор силы и её скалярная величина
    """
    v_n = np.dot(v_rel, n)               # проекция относительной скорости на нормаль
    magnitude = -(k_s * depth + k_d * v_n)
    return magnitude * n, magnitude


def _coulomb_clamp(f: np.ndarray, normal_magnitude: float, mu: float) -> np.ndarray:
    """
    Ограничивает вектор силы трения законом Кулона.

        f_clamped = min(|f|, μ·|Fₙ|) · f̂

    При очень малой силе трения возвращает нулевой вектор (избегаем деления на 0).
    """
    limit = mu * abs(normal_magnitude)
    f_norm = np.linalg.norm(f)
    if f_norm > limit and f_norm > 1e-10:
        f = limit * (f / f_norm)
    return f


def _apply_force_and_torque(obj, force: np.ndarray, r: np.ndarray) -> None:
    """
    Прибавляет силу к аккумулятору тела и, если тело является RigidBody,
    добавляет соответствующий момент τ = r × F.
    """
    obj.force_accumulator += force
    if isinstance(obj, RigidBody):
        obj.torque_accumulator += np.cross(r, force)


@dataclass
class PenaltyMethod(ContactHandlerBase):
    """
    Обработчик контактов на основе метода штрафных функций.

    Каждый контакт моделируется пружиной-демпфером вдоль нормали,
    дополненной ограниченным вязким трением (модель Кулона).

    Атрибуты:
        k_s      — жёсткость контактной пружины
        k_d      — коэффициент демпфирования
        mu       — коэффициент трения Кулона (|f| ≤ μ·|Fₙ|)
        k_drag   — коэффициент вязкого трения
    """

    k_s: float = 10_000.0
    k_d: float = 20.0
    mu: float = 0.5
    k_drag: float = 10.0

    def step(self, collisions: List[Collision], t_0: float, t_1: float) -> None:
        """
        Вычисляет и применяет контактные силы для всех столкновений.

        Для каждой пары (obj_a, obj_b) вычисляются:
          1. Нормальная сила  Fₙ = -(k_s·d + k_d·vₙ)·n̂
          2. Сила трения      f  = clamp(-k_drag·v_rel,  μ·|Fₙ|)

        Силы и моменты добавляются только к obj_a.
        """
        for col in collisions:
            self._handle_single_collision(col)

    def _handle_single_collision(self, col: Collision) -> None:
        obj_a = col.obj_a
        obj_b = col.obj_b

        r_a = np.array(col.point_a)   # от ЦМ obj_a до точки контакта
        r_b = np.array(col.point_b)   # от ЦМ obj_b до точки контакта
        n   = np.array(col.normal)    # нормаль: obj_b → obj_a
        d   = col.depth               # глубина проникновения

        # Относительная скорость в точке контакта
        v_rel = _contact_velocity(obj_a, r_a) - _contact_velocity(obj_b, r_b)

        # Нормальная сила
        F_n, F_n_magnitude = _normal_force(v_rel, n, d, self.k_s, self.k_d)
        _apply_force_and_torque(obj_a, F_n, r_a)

        # Сила трения
        f_viscous = -self.k_drag * v_rel
        f_friction = _coulomb_clamp(f_viscous, F_n_magnitude, self.mu)
        _apply_force_and_torque(obj_a, f_friction, r_a)
