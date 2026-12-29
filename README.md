# 2D Multi-Body Collision Simulator

An educational Python prototype for simulating circular disks moving and colliding inside a two-dimensional rectangular container. It models disk-disk impacts, coefficient of restitution, Coulomb-limited tangential friction, rotational motion, and frictionless wall impacts.

## Features

- Multiple circular disks with configurable mass, radius, and initial speed
- Disk-disk collision response using coefficient of restitution
- Tangential friction impulses and spin transfer
- Frictionless wall collisions
- Adaptive substepping to reduce missed collisions
- Animation of disk motion
- Kinetic energy, linear momentum, and angular momentum plots
- Collision event and simulation metric CSV exports
- Basic analytical validation tests

## Repository structure

```text
2d-multi-body-collision-simulator/
├── notebooks/
│   └── collision_simulator_demo.ipynb
├── src/
│   └── collision_simulator.py
├── tests/
│   └── test_validation.py
├── outputs/
│   └── .gitkeep
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.9+
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook or Google Colab
- ipywidgets (for the interactive dashboard)

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the notebook

### Google Colab
1. Upload `notebooks/collision_simulator_demo.ipynb` to Google Colab, or open it from your GitHub repository.
2. Run the notebook cells from top to bottom.
3. Run the validation cell and inspect the output.
4. Use the dashboard sliders and click **Run simulation**.
5. The notebook exports `simulation_metrics.csv` and `collision_events.csv` to the current working directory.

### Local Jupyter

```bash
jupyter notebook
```

Open `notebooks/collision_simulator_demo.ipynb` and run all cells.

## Run the validation tests

From the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests check basic momentum and kinetic-energy conditions for elastic and perfectly inelastic head-on collisions.

## Main parameters

| Parameter | Meaning | Typical range in dashboard |
|---|---|---:|
| Number of disks | Number of circular bodies | 2–8 |
| Mass | Mass of each disk (kg) | 0.5–3.0 |
| Radius | Disk radius (m) | 0.20–0.45 |
| Restitution | Bounciness of collision | 0–1 |
| Friction | Coefficient of tangential friction | 0–1 |
| Speed | Initial speed (m/s) | 0–5 |
| Time step | Main integration time step (s) | 0.001–0.02 |
| Duration | Simulation duration (s) | 2–10 |

## Physics model and assumptions

- Disks are rigid, uniform solid disks with moment of inertia `I = 0.5 * m * R**2`.
- Gravity and air resistance are omitted.
- Container walls are frictionless.
- Disk-disk contacts use a sequential impulse solver.
- Simultaneous multi-contact results can depend on contact ordering.
- Collision detection is discrete at adaptive substeps. This reduces, but does not eliminate, tunnelling or missed collisions.
- Wall impacts apply external impulses to the disks-only system, so disk momentum and angular momentum need not remain constant during wall impacts.

## Output files

- `simulation_metrics.csv`: time, kinetic energy, x/y linear momentum, and angular momentum.
- `collision_events.csv`: disk-disk and wall collision event records, including impulse information.

Generated CSV files are ignored by Git by default. Keep only small, intentional sample outputs in the repository.

## Limitations and future work

1. Add continuous collision detection and time-of-impact calculations.
2. Improve simultaneous multi-contact solving and contact persistence.
3. Add convergence studies and compare numerical results with analytical solutions.
4. Support per-disk properties and optional gravity.
5. Document numerical error and experiment methodology.

## Disclaimer

This project is an educational prototype for learning and experimentation. It is not a certified physics engine. Validate numerical results and clearly document limitations before using it as a competition submission.
## Simulation Results

### 2D Collision Animation
![Collision Animation](outputs/collision_animation.png)

### Physics Metrics
![Physics Metrics](outputs/physics_metrics.png)