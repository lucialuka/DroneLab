"""Representative vehicle envelopes, with editable, approximate engineering coefficients.

Dimensions are length, beam and hull depth. Glider wing spans are separate.
The platform references and assumptions are listed in docs/MARINE.md.
"""
import math

from backend.physics.control_mixer import compute_derived_metrics
from backend.schemas.models import ActuatorSpec, RobotSpec


# ID, label, builder, mass (kg), hull dimensions (m), rated depth (m),
# installed thrust per screw (N), usable battery (Wh).
FLEET = {
    "catamaran": ("Survey catamarans", [
        ("blueboat", "BlueBoat", "Blue Robotics", 15, (1.20, .93, .32), 0, 40, 512),
        ("clearpath_heron", "Heron", "Clearpath", 28, (1.35, .98, .32), 0, 50, 600),
        ("maritime_otter", "Otter", "Maritime Robotics", 55, (2.0, 1.08, .42), 0, 90, 1400),
        ("wam_v_16", "WAM-V 16", "Ocean Power Technologies", 290, (4.88, 2.44, .72), 0, 320, 6000),
    ]),
    "monohull": ("Survey monohulls", [
        ("oceanalpha_sl40", "SL40", "OceanAlpha", 35, (1.35, .70, .35), 0, 85, 830),
        ("oceanscience_zboat", "Z-Boat 1800", "Teledyne", 45, (1.8, .95, .45), 0, 105, 950),
    ]),
    "torpedo": ("Survey AUVs", [
        ("remus_100", "REMUS 100", "Hydroid", 37, (1.60, .19, .19), 100, 48, 1000),
        ("iver3", "Iver3", "OceanServer", 27, (1.8, .147, .147), 100, 38, 800),
    ]),
    "glider": ("Buoyancy gliders", [
        ("slocum_g3", "Slocum G3", "Teledyne Webb", 60, (1.5, .22, .22), 1000, 0, 4200),
        ("seaglider", "Seaglider", "University of Washington", 52, (1.8, .30, .30), 1000, 0, 5100),
    ]),
    "inspection": ("Inspection ROVs", [
        ("blueye_x3", "Blueye X3", "Blueye Robotics", 9, (.485, .257, .354), 300, 29, 212),
        ("fifish_v6", "FIFISH V6", "QYSEA", 3.9, (.383, .331, .143), 100, 13, 156),
    ]),
    "hadal": ("Full-ocean-depth survey", [
        ("dronelab_hadal_survey", "Hadal Survey ROV", "DroneLab", 520, (2.4, 1.45, 1.25), 11000, 420, 16500),
    ]),
}


def _servo(kind: str, name: str, x: float, axis: list[int], lag: float) -> ActuatorSpec:
    return ActuatorSpec(
        id=kind, name=name, type="control_surface", position=[x, 0, 0], axis=axis,
        spin_direction=0, min_cmd=-1, max_cmd=1, motor_time_constant_s=lag, motor_tau_down_s=lag,
        max_rpm=60 / (2 * math.pi), prop_diameter_m=0, thrust_coeff_kt=0, torque_coeff_kq=0,
        esc_protocol="Servo",
    )


def additional_vehicles(make_craft) -> list[RobotSpec]:
    vehicles = []
    for kind, (family, rows) in FLEET.items():
        surface = kind in ("catamaran", "monohull")
        slender = kind in ("torpedo", "glider")
        for rank, (rid, name, maker, mass, dims, depth, thrust, wh) in enumerate(rows, 1):
            length, beam, height = dims
            axes = [length, beam, height]
            inertia = [mass * (sum(a*a for a in axes) - axis*axis) / 12 for axis in axes]
            if surface:
                spacing = beam * (.39 if kind == "catamaran" else .25)
                motors = [(f"t{i}", label, [-.41*length, i*spacing, -.32*height], [1, 0, 0], i)
                          for i, label in ((1, "Port"), (-1, "Starboard"))]
                drive = "Differential twin-screw USV"
            elif kind == "torpedo":
                motors = [("stern", "Stern screw", [-.5*length, 0, 0], [1, 0, 0], 1)]
                drive = "Single-screw AUV with stern planes and rudder"
            elif kind == "glider":
                motors = []
                drive = "Variable-displacement glider with movable trim mass"
            elif rid == "blueye_x3":
                motors = [
                    ("port", "Port", [-.32*length, .4*beam, 0], [1, 0, 0], 1),
                    ("starboard", "Starboard", [-.32*length, -.4*beam, 0], [1, 0, 0], -1),
                    ("lateral", "Tunnel", [0, 0, 0], [0, 1, 0], 1),
                    ("vertical", "Heave", [0, 0, .3*height], [0, 0, 1], -1),
                ]
                drive = "Four-thruster ROV"
            else:
                motors = [
                    (f"t{i}", f"Vector {i}", [x*.32*length, y*.38*beam, 0],
                     [math.sqrt(.5), -x*y*math.sqrt(.5), 0], x*y)
                    for i, (x, y) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)), 1)
                ] + [(f"v{i}", f"Heave {i}", [0, i*.33*beam, .1*height], [0, 0, 1], i) for i in (-1, 1)]
                drive = "Six-thruster ROV"
            # Surface craft float at 40% design immersion. Dive vehicles
            # are trimmed at the reference density before loading payload.
            volume = mass / (1025 * (.40 if surface else 1))
            profile = {
                "hull_type": kind, "frame_material": "composite" if surface else "pressure_hull",
                "added_mass_ratio": [.08, .85, .85] if slender else [.17, .65, .95],
                "water_linear_drag_n_per_mps": [mass*k for k in (.12, .32, .55)],
                "water_angular_drag_nm_per_radps": [2.5*i for i in inertia],
                "water_angular_quadratic_drag": [1.5*i for i in inertia],
            }
            if surface:
                profile.update(metacentric_height_m=beam*.28, landing_gear="none")
            if kind == "glider":
                profile.update(wing_span_m=1.2 if rid == "slocum_g3" else 1.0, ballast_range_l=.55)
            if kind == "hadal":
                # Trim for the modeled density at full ocean depth.
                volume = mass / 1080.0
                profile.update(hull_type="rov", camera_lights_m=14.0)
            cells = 12 if kind == "hadal" else 6
            craft = make_craft(
                rid, name, maker, f"{drive}. Editable simulation estimate.", None,
                mass, 0, axes, volume, cells, round(wh * 1000 / (3.7 * cells)), motors, f"marine_{kind}",
                family_id=f"marine_{kind}", family_name=family, size_label=name, size_rank=rank,
                inertia=inertia, depth_rating_m=depth, cb_offset_m=[0, 0, .015 if slender else height*.09],
                structure_profile=profile, flight_stack="Marine autopilot",
            )
            if surface:
                craft.category = "usv_surface"
                craft.drag_coeffs = [.24, .97, 1.25]
                craft.frontal_areas_m2 = [beam*height*.45, length*height, .48*length*beam]
            if slender:
                craft.drag_coeffs = [.16, .78, .95]
                if kind == "glider":
                    craft.actuators.append(_servo("pump", "Buoyancy pump", 0, [0, 0, 1], 2.8))
                craft.actuators.extend([
                    _servo("trim", "Trim mass" if kind == "glider" else "Stern planes", -.4*length, [0, 1, 0], .6),
                    _servo("rudder", "Steering", -.43*length, [0, 0, 1], .22),
                ])
            for motor in craft.actuators:
                if motor.type == "thruster":
                    motor.prop_diameter_m = round(.08*(thrust / 40)**.4, 4)
                    motor.thrust_coeff_kt = thrust / (motor.max_rpm * math.pi / 30)**2
                    motor.torque_coeff_kq = motor.thrust_coeff_kt * motor.prop_diameter_m * .085
            craft.derived_metrics = compute_derived_metrics(craft)
            vehicles.append(craft)
    return vehicles
