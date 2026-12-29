# DroneLab Onboard

DroneLab Onboard v1.4.1 is a waypoint mission supervisor for Python 3.10 and newer. An adapter supplies local ENU telemetry and recent observed free and occupied volumes. A local model can choose among the supervisor's verified routes. The supervisor produces waypoint and speed references for a flight controller.

From this directory, build or install the package with `python -m pip install .`. To run the standard-input JSON interface, use `dronelab-onboard`. [Protocol, simulator experiments, and integration requirements](https://github.com/lucialuka/DroneLab/blob/main/docs/ONBOARD.md)
