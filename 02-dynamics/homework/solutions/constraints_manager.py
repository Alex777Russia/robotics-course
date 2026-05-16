"""Импульсный менеджер ограничений. Задача 2.1."""
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import cg

from lib.phys.constraints.manager import ConstraintsManager


def _solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Решает симметричную положительно определённую систему A·x = b
    методом сопряжённых градиентов.

    Raises:
        AssertionError: если решатель не сошёлся.
    """
    x, info = cg(A, b, atol=1e-5)
    assert info == 0, f"Итерационный решатель не сошёлся (код {info})"
    return x


def _predict_velocity(V: np.ndarray, W: np.ndarray,
                      F: np.ndarray, dt: float) -> np.ndarray:
    """
    Предсказывает скорость после применения только внешних сил.

        V₁ = V₀ + W·F·Δt

    Это «свободная» скорость — без поправки ограничений.
    """
    return V + W @ F * dt


def _baumgarte_rhs(J: np.ndarray, V_free: np.ndarray,
                   C: np.ndarray, beta: float, dt: float) -> np.ndarray:
    """
    Строит правую часть импульсной системы:

        rhs = -J·V₁ - (β/Δt)·C

    Член -(β/Δt)·C — стабилизация Баумгарте на уровне скоростей:
    он формирует целевую скорость коррекции позиционного дрейфа.
    """
    return -J @ V_free - (beta / dt) * C


@dataclass
class ConstraintsManagerImpulseBased(ConstraintsManager):
    """
    Решатель ограничений в импульсной формулировке (velocity-level).

    Алгоритм за один шаг Δt = t₁ - t₀:

        1. Предсказать «свободную» скорость:
               V₁ = V₀ + W·F·Δt

        2. Найти импульс λ, обнуляющий скорость нарушения ограничения:
               J·W·Jᵀ · λ = -J·V₁ - (β/Δt)·C

        3. Перевести импульс в обобщённую силу:
               Fᶜ = Jᵀ·λ / Δt

    Параметр β ∈ [0, 1] задаёт долю позиционного дрейфа,
    корректируемую за один шаг (0 — нет коррекции, 1 — полная).
    """

    beta_baumgarte: float = 0.5

    def calc_forces(self, t_0: float, t_1: float):
        """
        Вычисляет обобщённые силы ограничений для текущего шага.

        Returns:
            np.ndarray с силами для всех тел, или None если ограничений нет.
        """
        if not self.constraints:
            return None

        dt = t_1 - t_0

        # --- Обновление вспомогательных матриц ---
        self.update_constraints(t_0, t_1)
        self.update_W()
        self.update_J()

        W = self.W
        J = self.J
        C = self.get_C()
        V = self.get_V()
        F = self.get_F()

        # --- Решение системы ---
        V_free = _predict_velocity(V, W, F, dt)
        K = J @ W @ J.T                                    # симметричная матрица системы
        rhs = _baumgarte_rhs(J, V_free, C, self.beta_baumgarte, dt)
        lam = _solve_linear_system(K, rhs)                 # множители Лагранжа (импульсы)

        # --- Перевод импульса в силу ---
        return J.T @ lam / dt
