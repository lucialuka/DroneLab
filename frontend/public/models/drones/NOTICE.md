# DroneLab airframe meshes

The asset manifest links each GLB to its upstream model, license declaration, and measured mesh bounds. DroneLab converts the upstream geometry to a meter-scale, Y-up GLB, simplifies geometry, and assigns viewport materials. The simulator generates the animated propulsion geometry from the active RobotSpec.

| Upstream project | Attribution |
| --- | --- |
| PX4 Gazebo models | PX4 Autopilot for Drones. See `licenses/px4-gazebo-models-BSD.txt`. |
| PX4 Gazebo Classic | Iris by Lorenz Meier and Thomas Gubler. Typhoon H480 model credited to Lorenz Meier. The ROS package declares BSD. The Believer model credits Pavel Vechersky and declares Apache 2.0. |
| CTU MRS Gazebo simulator | Multi-robot Systems group at Czech Technical University in Prague. See `licenses/ctu-mrs-BSD.txt`. |
| RotorS | ETH Zurich Autonomous Systems Lab and the RotorS contributors. The `rotors_description` ROS package declares Apache 2.0. |
| MuJoCo Menagerie | Crazyflie model by whoenig and Menagerie contributors, and Skydio X2 model by the Menagerie contributors. See the corresponding notices in `licenses/`. |
| Aerostack2 | Aerostack2 contributors. See `licenses/aerostack2-BSD.txt`. |
| Webots | Cyberbotics and Webots contributors. See `licenses/Apache-2.0.txt`. |
| BebopS | Giuseppe Silano and BebopS contributors. See `licenses/bebops-Apache-2.0.txt`. |
| Hector Quadrotor | Institute of Flight Systems and Automatic Control, Technische Universität Darmstadt. See `licenses/hector-BSD.txt`. |
| amvlab aircraft models | amvlab. See `licenses/amvlab-CC-BY-4.0.txt`. |
| ArduPilot Gazebo | Zephyr Delta Wing credited to Cole Biesemeyer and Nate Koenig. See `licenses/ardupilot-gazebo-LGPL.txt`. |
| ArduPilot SITL Models | The source links record the Mini Talon, Swan-K1, Skycat, and Bicopter model directories. `NOASSERTION` indicates an unverified mesh license. |

The source URLs and conversion code live in `backend/catalog/mesh_sources.py` and `backend/catalog/build_drone_meshes.py` in the DroneLab repository.
