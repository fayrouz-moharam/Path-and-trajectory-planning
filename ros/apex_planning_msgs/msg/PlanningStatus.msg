# APEX PlanningStatus v0.1 (planning -> supervisor), every planning cycle (0.1 s), 2026-12-09.
# How planning judges its own plan this cycle. The supervisor turns it into a state:
#   t6 FAIL -> RECOVERY (SAFE_STOP if t6_hard_fail), t6 WARN -> LIMITED,
#   t7 NO_WAY -> SAFE_STOP, t7 INCOMPLETE / STALE -> LIMITED,
#   ey_err_m / epsi_err_rad small again -> may leave RECOVERY.
# A skipped cycle (no car state yet, or too old) is still sent: t6 = "FAIL", t6_reasons says why.

std_msgs/Header header      # stamp = when this cycle ran

string t6                   # "OK" / "WARN" / "FAIL" (T6 runtime check on the plan)
bool t6_hard_fail           # FAIL from a dangerous reason: wrong track, NaN, body reaching the wall
string[] t6_reasons         # T6's reasons (empty when OK)

string t7                   # "NO_WAY" (no way past a cone), else the obstacle trust: "OK" / "FROZEN" /
                            # "INCOMPLETE" / "STALE"
string t7_reason            # Half B's reason ("" normally)

string track_hash           # track our reference was made for (the supervisor compares it to Fatma's)

float64 ey_err_m            # car e_y - T5 racing line e_y_ref at the car's s [m] (NaN on a skipped cycle)
float64 epsi_err_rad        # car e_psi - T5 racing line e_psi_ref at the car's s [rad] (NaN: skipped / unknown)

float64 wall_margin_m       # car centre to wall used this cycle (0.25 normally, 0.35 in LIMITED)
float64 v_cap_mps           # speed cap used this cycle
