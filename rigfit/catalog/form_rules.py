"""Coaching form rules shared across MovementTemplates: hard (min_deg, max_deg) joint ranges."""

from __future__ import annotations

# Torso square to the load: no side bend or twist
SQUARE: dict[str, tuple[float, float]] = {"lumbar_lat": (-4, 4), "lumbar_rot": (-4, 4)}
# One-sided lifts shift a little more, but never lean or twist into the load
SQUARE_UNILATERAL: dict[str, tuple[float, float]] = {"lumbar_lat": (-6, 6), "lumbar_rot": (-6, 6)}
# Neutral spine under load: no rounding past a few degrees, no overarching
NEUTRAL_SPINE: dict[str, tuple[float, float]] = {"lumbar": (-4, 10), **SQUARE}
NEUTRAL_SPINE_UNILATERAL: dict[str, tuple[float, float]] = {"lumbar": (-4, 10), **SQUARE_UNILATERAL}
# Head in line with the spine, never hanging or tucked: MyoFullBody's locked rest tips it ~15 deg down onto the chest
NEUTRAL_NECK: dict[str, tuple[float, float]] = {"neck": (-20, -10)}
NEUTRAL_NECK_DEG = -15.0
# Seated pulls and presses: the back may arch a little more than standing, but never rounds or twists
SEATED_SPINE: dict[str, tuple[float, float]] = {"lumbar": (-4, 12), **SQUARE}
# Lat pulldowns: thighs pinned under the pads, no leaning back to swing the bar down
PULLDOWN_SEAT: dict[str, tuple[float, float]] = {**SEATED_SPINE, "hip": (70, 95)}
# Hanging pulls: the body hangs straight under the bar, no kipping or swinging the legs
DEAD_HANG: dict[str, tuple[float, float]] = {"lumbar": (-4, 14), **SQUARE, "hip": (-5, 20)}
# On a bench the lower back may arch or flatten onto the pad, but never rounds off it
BENCH_SPINE: dict[str, tuple[float, float]] = {"lumbar": (-10, 14), **SQUARE}
# Raises, flys and reverse flys: elbows locked in a slight bend for the whole rep
SOFT_ELBOWS: dict[str, tuple[float, float]] = {"elbow": (10, 25)}
# Pulls from the floor: the loaded arms hang the shoulder blades forward over the bar, off the rhythm of an arm raised by its own muscles
SHOULDERS_OVER_BAR: dict[str, tuple[float, float]] = {"girdle_pro": (0, 20)}
# Pulls from the floor and hip hinges: the arms are hooks, never bent to lift
STRAIGHT_ARMS: dict[str, tuple[float, float]] = {"elbow": (0, 8)}
# Wrist stacked on the forearm: never cocked back, curled in, or bent sideways to cheat a load
NEUTRAL_WRIST: dict[str, tuple[float, float]] = {"wrist_flex": (-15, 15), "wrist_dev": (-15, 15)}
# Loaded barbell presses: the bar rides in the heel of the palm over the forearm, so the wrist sets back slightly, never cocks or curls
BAR_IN_PALM_HEEL: dict[str, tuple[float, float]] = {"wrist_flex": (-20, -10)}
# Overhead barbell presses: wider grip deviation offsets neutral wrist flex, so the wrist extends further to rest the bar on the palms over the forearms
OVERHEAD_BAR_PALM: dict[str, tuple[float, float]] = {"wrist_flex": (-60, -15)}
# Front rack: elbows high, upper arms near parallel to the floor, shoulders forward under the bar, head neutral to slightly back over it
FRONT_RACK: dict[str, tuple[float, float]] = {"shoulder": (75, 95), "girdle_pro": (0, 20), "neck": (-20, 0)}
# Knees track over the toes: no caving in or bowing out, each foot on its own track
KNEES_OVER_TOES: dict[str, tuple[float, float]] = {"hip_rot": (-20, 10)}
# Standing isolation work: no hip swing or knee dip to cheat the weight up
NO_BODY_ENGLISH: dict[str, tuple[float, float]] = {"hip": (-5, 10), "knee": (0, 12)}

# Reach (an end position, not a range held throughout): presses, push-ups, dips, rows, hangs, and triceps extensions extend the elbows
LOCKED_ELBOWS: dict[str, tuple[float, float]] = {"elbow": (0, 20)}
# Reach: squats and deadlifts stand tall at the top, hips and knees extended
STANDING_LOCKOUT: dict[str, tuple[float, float]] = {"hip": (-5, 15), "knee": (0, 12)}
# Reach: Romanian deadlifts and good mornings stand tall at the top on soft knees
HIPS_LOCKED: dict[str, tuple[float, float]] = {"hip": (-5, 15)}
# Reach: leg extensions straighten the knees
LOCKED_KNEES: dict[str, tuple[float, float]] = {"knee": (0, 20)}
# Reach: leg presses extend the knees almost straight but never lock them under the sled
LEG_PRESS_LOCKOUT: dict[str, tuple[float, float]] = {"knee": (5, 25)}
# Reach: squats sit to thighs at least parallel, hips and knees folded past a right angle
PARALLEL_DEPTH: dict[str, tuple[float, float]] = {"hip": (90, 140), "knee": (95, 140)}

# Shared barbell rack and yoke arm presets
FRONT_RACK_ARMS = {"elv": 103, "shoulder": 88, "shoulder_rot": -60, "elbow": 105, "pro_sup": 88, "wrist_flex": -88, "wrist_dev": 18}
FRONT_RACK_PALM = (0.0, 0.7, -0.71)
BACK_RACK_ARMS = {"elv": 0, "shoulder": 25, "shoulder_rot": -85, "elbow": 135, "pro_sup": 5, "wrist_flex": -20, "wrist_dev": 15}
BACK_RACK_GRIP_M = 0.32
BACK_RACK_PALM = (0.0, 0.0, 1.0)
CALF_YOKE_ARMS = {"elv": 30, "shoulder": 30, "shoulder_rot": -60, "elbow": 140, "pro_sup": 0}
