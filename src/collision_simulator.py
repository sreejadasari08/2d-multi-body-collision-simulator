import math
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from IPython.display import HTML, display

# -----------------------------
# Global simulation dimensions
# -----------------------------
WIDTH = 10.0
HEIGHT = 7.0
SOLVER_ITERATIONS = 8
POSITION_CORRECTION = 0.8
POSITION_SLOP = 1e-5
COLORS = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:cyan"
]


@dataclass
class Disk:
    disk_id: int
    position: np.ndarray
    velocity: np.ndarray
    radius: float
    mass: float
    omega: float = 0.0
    restitution: float = 0.9
    friction: float = 0.25
    color: str = "tab:blue"
    angle: float = 0.0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float)
        self.velocity = np.asarray(self.velocity, dtype=float)
        if self.position.shape != (2,) or self.velocity.shape != (2,):
            raise ValueError("Position and velocity must be 2D vectors.")
        if not np.all(np.isfinite(self.position)) or not np.all(np.isfinite(self.velocity)):
            raise ValueError("Position and velocity must contain finite values.")
        if self.mass <= 0 or self.radius <= 0:
            raise ValueError("Mass and radius must be positive.")
        if not 0 <= self.restitution <= 1:
            raise ValueError("Restitution must be between 0 and 1.")
        if self.friction < 0:
            raise ValueError("Friction cannot be negative.")
        if not np.isfinite(self.omega):
            raise ValueError("Angular velocity must be finite.")

    @property
    def inertia(self) -> float:
        return 0.5 * self.mass * self.radius**2


def create_disks(number: int, mass: float, radius: float,
                 speed: float, restitution: float, friction: float) -> List[Disk]:
    """Create a reproducible ring of disks moving generally toward the centre."""
    if not 2 <= number <= len(COLORS):
        raise ValueError(f"Number of disks must be between 2 and {len(COLORS)}.")
    if mass <= 0 or radius <= 0 or speed < 0:
        raise ValueError("Mass and radius must be positive; speed cannot be negative.")
    if not 0 <= restitution <= 1 or friction < 0:
        raise ValueError("Restitution must be in [0, 1] and friction non-negative.")

    centre = np.array([WIDTH / 2, HEIGHT / 2], dtype=float)
    ring_radius = 2.2
    disks = []
    for i in range(number):
        theta = 2 * np.pi * i / number
        radial = np.array([np.cos(theta), np.sin(theta)])
        tangent = np.array([-radial[1], radial[0]])
        position = centre + ring_radius * radial
        direction = -radial + 0.12 * ((-1)**i) * tangent
        direction /= np.linalg.norm(direction)
        velocity = speed * direction
        disks.append(Disk(
            disk_id=i + 1,
            position=position,
            velocity=velocity,
            radius=radius,
            mass=mass,
            omega=0.2 * (-1)**i,
            restitution=restitution,
            friction=friction,
            color=COLORS[i]
        ))

    # Ensure the initial layout is valid and non-overlapping.
    for i, disk in enumerate(disks):
        x, y = disk.position
        if not (disk.radius <= x <= WIDTH - disk.radius and
                disk.radius <= y <= HEIGHT - disk.radius):
            raise ValueError("A disk starts outside the container. Reduce radius or change layout.")
        for other in disks[:i]:
            if np.linalg.norm(disk.position - other.position) < disk.radius + other.radius:
                raise ValueError("Initial disks overlap. Reduce radius or number of disks.")
    return disks


def calculate_system_metrics(disks: List[Disk]) -> Tuple[float, np.ndarray, float]:
    """Return total kinetic energy, linear momentum and angular momentum about origin."""
    total_energy = 0.0
    total_momentum = np.zeros(2, dtype=float)
    total_angular_momentum = 0.0
    for disk in disks:
        vx, vy = disk.velocity
        x, y = disk.position
        total_energy += 0.5 * disk.mass * (vx*vx + vy*vy)
        total_energy += 0.5 * disk.inertia * disk.omega**2
        total_momentum += disk.mass * disk.velocity
        total_angular_momentum += disk.mass * (x*vy - y*vx)
        total_angular_momentum += disk.inertia * disk.omega
    return total_energy, total_momentum, total_angular_momentum


def resolve_wall_collisions(disks: List[Disk], width: float, height: float,
                            time_now: float, events: List[Dict[str, Any]]) -> None:
    """Resolve frictionless wall impacts using each disk's restitution."""
    for disk in disks:
        r, m, e = disk.radius, disk.mass, disk.restitution
        # x-axis walls
        if disk.position[0] < r:
            disk.position[0] = r
            if disk.velocity[0] < 0:
                old_v = disk.velocity[0]
                disk.velocity[0] = -e * old_v
                jn = m * (disk.velocity[0] - old_v)
                events.append({"time": time_now, "type": "wall", "body1": disk.disk_id,
                               "body2": None, "wall": "left", "normal_impulse": abs(jn),
                               "tangential_impulse": 0.0})
        if disk.position[0] > width - r:
            disk.position[0] = width - r
            if disk.velocity[0] > 0:
                old_v = disk.velocity[0]
                disk.velocity[0] = -e * old_v
                jn = m * (disk.velocity[0] - old_v)
                events.append({"time": time_now, "type": "wall", "body1": disk.disk_id,
                               "body2": None, "wall": "right", "normal_impulse": abs(jn),
                               "tangential_impulse": 0.0})
        # y-axis walls
        if disk.position[1] < r:
            disk.position[1] = r
            if disk.velocity[1] < 0:
                old_v = disk.velocity[1]
                disk.velocity[1] = -e * old_v
                jn = m * (disk.velocity[1] - old_v)
                events.append({"time": time_now, "type": "wall", "body1": disk.disk_id,
                               "body2": None, "wall": "bottom", "normal_impulse": abs(jn),
                               "tangential_impulse": 0.0})
        if disk.position[1] > height - r:
            disk.position[1] = height - r
            if disk.velocity[1] > 0:
                old_v = disk.velocity[1]
                disk.velocity[1] = -e * old_v
                jn = m * (disk.velocity[1] - old_v)
                events.append({"time": time_now, "type": "wall", "body1": disk.disk_id,
                               "body2": None, "wall": "top", "normal_impulse": abs(jn),
                               "tangential_impulse": 0.0})


def resolve_disk_collisions(disks: List[Disk], time_now: float,
                             events: List[Dict[str, Any]],
                             solver_iterations: int = SOLVER_ITERATIONS) -> None:
    """Resolve currently overlapping disk pairs with sequential accumulated impulses.

    Convention: n points from disk A to disk B; t = (-n_y, n_x).
    Jt is the tangential impulse applied to A in +t direction; B receives -Jt*t.
    With this convention, Jt_required = v_t_relative / k_t.
    """
    contacts = []
    for i in range(len(disks)):
        for j in range(i + 1, len(disks)):
            a, b = disks[i], disks[j]
            delta = b.position - a.position
            distance = float(np.linalg.norm(delta))
            min_distance = a.radius + b.radius
            if distance > min_distance + 1e-12:
                continue

            if distance < 1e-12:
                normal = np.array([1.0, 0.0])
            else:
                normal = delta / distance
            tangent = np.array([-normal[1], normal[0]])

            # Position correction prevents deep persistent overlap.
            penetration = min_distance - distance
            inv_mass_sum = 1.0/a.mass + 1.0/b.mass
            correction_mag = (max(penetration - POSITION_SLOP, 0.0)
                              * POSITION_CORRECTION / inv_mass_sum)
            a.position -= (correction_mag / a.mass) * normal
            b.position += (correction_mag / b.mass) * normal

            vn_before = float(np.dot(b.velocity - a.velocity, normal))
            vt_before = (float(np.dot(b.velocity - a.velocity, tangent))
                         - a.radius*a.omega - b.radius*b.omega)
            e = min(a.restitution, b.restitution)
            mu = math.sqrt(a.friction * b.friction)
            target_vn = -e * min(vn_before, 0.0)

            contacts.append({
                "i": i, "j": j, "normal": normal, "tangent": tangent,
                "target_vn": target_vn, "vn_before": vn_before,
                "vt_before": vt_before, "jn": 0.0, "jt": 0.0, "mu": mu
            })

    # Sequential impulse iterations for all detected contacts.
    for _ in range(max(1, solver_iterations)):
        for c in contacts:
            a, b = disks[c["i"]], disks[c["j"]]
            n, t = c["normal"], c["tangent"]
            inv_mass_sum = 1.0/a.mass + 1.0/b.mass

            # Normal impulse: apply -Jn*n to A and +Jn*n to B.
            vn = float(np.dot(b.velocity - a.velocity, n))
            delta_jn = (c["target_vn"] - vn) / inv_mass_sum
            new_jn = max(c["jn"] + delta_jn, 0.0)
            applied_jn = new_jn - c["jn"]
            if applied_jn != 0.0:
                a.velocity -= (applied_jn / a.mass) * n
                b.velocity += (applied_jn / b.mass) * n
                c["jn"] = new_jn

            # Tangential impulse includes translational and spin contributions.
            vt = (float(np.dot(b.velocity - a.velocity, t))
                  - a.radius*a.omega - b.radius*b.omega)
            k_t = (1.0/a.mass + 1.0/b.mass
                   + a.radius**2/a.inertia + b.radius**2/b.inertia)
            delta_jt = vt / k_t
            max_jt = c["mu"] * c["jn"]
            new_jt = float(np.clip(c["jt"] + delta_jt, -max_jt, max_jt))
            applied_jt = new_jt - c["jt"]
            if applied_jt != 0.0:
                a.velocity += (applied_jt / a.mass) * t
                b.velocity -= (applied_jt / b.mass) * t
                a.omega += a.radius * applied_jt / a.inertia
                b.omega += b.radius * applied_jt / b.inertia
                c["jt"] = new_jt

    # Record only contacts that had an approaching normal velocity.
    for c in contacts:
        if c["jn"] > 1e-12 and c["vn_before"] < -1e-8:
            a, b = disks[c["i"]], disks[c["j"]]
            events.append({
                "time": time_now, "type": "disk-disk",
                "body1": a.disk_id, "body2": b.disk_id, "wall": None,
                "normal_impulse": c["jn"], "tangential_impulse": c["jt"],
                "relative_normal_speed_before": c["vn_before"],
                "relative_tangent_speed_before": c["vt_before"]
            })


def run_simulation(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run a simulation and return histories, metrics, events and final disks."""
    number = int(params["number"])
    mass = float(params["mass"])
    radius = float(params["radius"])
    speed = float(params["speed"])
    restitution = float(params["restitution"])
    friction = float(params["friction"])
    dt = float(params["dt"])
    duration = float(params["duration"])

    if dt <= 0 or duration <= 0:
        raise ValueError("Time step and duration must be positive.")
    if dt > 0.05:
        raise ValueError("For this prototype, choose a time step of 0.05 s or smaller.")

    disks = create_disks(number, mass, radius, speed, restitution, friction)
    num_steps = max(1, int(round(duration / dt)))
    frame_stride = max(1, int(round(0.04 / dt)))
    max_displacement = 0.25 * min(d.radius for d in disks)
    events = []

    position_history = [np.array([d.position.copy() for d in disks])]
    angle_history = [np.array([d.angle for d in disks])]
    history_times = [0.0]

    def metric_row(t):
        energy, momentum, angular_momentum = calculate_system_metrics(disks)
        return {"time": t, "kinetic_energy": energy,
                "momentum_x": momentum[0], "momentum_y": momentum[1],
                "angular_momentum": angular_momentum}

    metrics = [metric_row(0.0)]
    max_substeps_used = 0

    for step in range(1, num_steps + 1):
        remaining = dt
        substeps = 0
        while remaining > dt * 1e-12:
            max_speed = max(float(np.linalg.norm(d.velocity)) for d in disks)
            sub_dt = remaining if max_speed < 1e-12 else min(remaining, max_displacement / max_speed)
            if sub_dt <= 1e-12:
                raise RuntimeError("Adaptive substep became too small; reduce speed or time step.")
            substeps += 1
            if substeps > 1000:
                raise RuntimeError("Too many adaptive substeps in one time step.")
            current_time = (step - 1) * dt + (dt - remaining) + sub_dt
            for d in disks:
                d.position += d.velocity * sub_dt
                d.angle += d.omega * sub_dt
            resolve_wall_collisions(disks, WIDTH, HEIGHT, current_time, events)
            resolve_disk_collisions(disks, current_time, events)
            remaining -= sub_dt
        max_substeps_used = max(max_substeps_used, substeps)

        if step % frame_stride == 0 or step == num_steps:
            position_history.append(np.array([d.position.copy() for d in disks]))
            angle_history.append(np.array([d.angle for d in disks]))
            history_times.append(step * dt)
            metrics.append(metric_row(step * dt))

    return {
        "positions": np.asarray(position_history),
        "angles": np.asarray(angle_history),
        "times": np.asarray(history_times),
        "metrics": pd.DataFrame(metrics),
        "events": pd.DataFrame(events),
        "disks": disks,
        "max_substeps_used": max_substeps_used,
        "dt": dt,
        "duration_actual": num_steps * dt
    }


def create_animation(result: Dict[str, Any]):
    """Create an HTML5/JavaScript animation from saved simulation history."""
    positions = result["positions"]
    angles = result["angles"]
    times = result["times"]
    disks = result["disks"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_aspect("equal")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.set_title("2D Multi-Body Collision Simulator")
    ax.grid(True, alpha=0.25)

    ax.plot([0, WIDTH, WIDTH, 0, 0], [0, 0, HEIGHT, HEIGHT, 0], color="black")
    circles, markers = [], []
    for d in disks:
        circle = Circle((0, 0), d.radius, facecolor=d.color, edgecolor="black", linewidth=1.2)
        ax.add_patch(circle)
        circles.append(circle)
        marker, = ax.plot([], [], color="black", linewidth=2)
        markers.append(marker)
    time_text = ax.text(0.02, 0.96, "", transform=ax.transAxes)

    def update(frame):
        for i, d in enumerate(disks):
            x, y = positions[frame, i]
            angle = angles[frame, i]
            circles[i].center = (x, y)
            length = 0.72 * d.radius
            markers[i].set_data([x, x + length*np.cos(angle)],
                                [y, y + length*np.sin(angle)])
        time_text.set_text(f"Time: {times[frame]:.2f} s")
        return circles + markers + [time_text]

    anim = FuncAnimation(fig, update, frames=len(times), interval=40, blit=True)
    html = HTML(anim.to_jshtml())
    plt.close(fig)
    return html


def plot_metrics(metrics: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    axes[0].plot(metrics["time"], metrics["kinetic_energy"])
    axes[0].set_ylabel("Energy (J)")
    axes[0].set_title("Total translational + rotational kinetic energy")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(metrics["time"], metrics["momentum_x"], label="Px")
    axes[1].plot(metrics["time"], metrics["momentum_y"], label="Py")
    axes[1].set_ylabel("Momentum (kg m/s)")
    axes[1].set_title("Total linear momentum of disks")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(metrics["time"], metrics["angular_momentum"])
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Angular momentum (kg m²/s)")
    axes[2].set_title("Total angular momentum about the origin")
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

print("Core simulator is ready.")