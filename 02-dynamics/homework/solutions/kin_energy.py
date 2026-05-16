"""Мониторинг кинетической энергии системы твёрдых тел. Задача 1.1."""
from typing import List

from lib.phys.physics_world import PhysicsEngine
from lib.phys.phys_objects import RigidBody


def _translational_component(body) -> float:
    """Поступательная часть кинетической энергии: ½mv²"""
    import numpy as np
    m = 1.0 / body.inv_mass
    v = body.body_velocity
    return 0.5 * m * np.dot(v, v)


def _rotational_component(body) -> float:
    """Вращательная часть кинетической энергии: ½ω·L"""
    import numpy as np
    omega = body.angular_velocity
    L = body.angular_momentum
    return 0.5 * np.dot(omega, L)


def _is_static(body) -> bool:
    """Проверяет, является ли тело статическим (бесконечная масса)."""
    return body.inv_mass == 0


class EnergyAccumulator:
    """
    Накапливает историю кинетической энергии и отображает её на графике.

    Итерируется по всем динамическим телам системы и суммирует
    поступательную и вращательную составляющие кинетической энергии.
    """

    def __init__(self, live_plot: bool = True):
        self.kin_e_history: List[float] = []
        self._curve = None

        if live_plot:
            import vpython as vp
            self._curve = vp.gcurve(color=vp.color.black, label="E<sub>kin</sub>")

    def record(self, engine: PhysicsEngine) -> None:
        """Вызывается после каждого шага симуляции."""
        energy = self.calc_kinetic_energy(engine.bodies)
        self.kin_e_history.append(energy)
        if self._curve is not None:
            self._curve.plot(engine.time, energy)

    def calc_kinetic_energy(self, bodies: List[RigidBody]) -> float:
        """
        Полная кинетическая энергия системы.

            E = Σᵢ [ ½mᵢvᵢ² + ½ωᵢ·Lᵢ ]

        Статические тела (inv_mass == 0) исключаются из суммы.
        """
        total = 0.0
        for body in bodies:
            if _is_static(body):
                continue
            total += _translational_component(body) + _rotational_component(body)
        return total

    def __call__(self, engine: PhysicsEngine) -> None:
        self.record(engine)


class KinEnergyCallback(EnergyAccumulator):
    """
    Обёртка над EnergyAccumulator с интерфейсом, ожидаемым PhysicsEngine.

    Добавляется в список engine.callbacks; вызывается автоматически
    после каждого шага симуляции.
    """

    def __init__(self, draw_graph: bool = True):
        super().__init__(live_plot=draw_graph)
        self.energy = self._curve
