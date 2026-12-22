# APEX supervised follow-the-gap backup

The node publishes native proposals on `/apex/backup/drive` and companion
JSON health on `/apex/backup/status`. The Supervisor selects a driver and
publishes `/pre_drive`. Backup does not decide when to take over and has
no reverse behavior. It subscribes to `/scan_a1` by default and accepts an
explicit scan topic such as `/scan` for an isolated synthetic setup.

Supply the exact shared Control source and vehicle profile. For ROS 2
Humble the needed Python modules are available from the Control checkout's
`src` directory without installing the numerical Control package.

```sh
export PYTHONPATH="$APEX_CONTROL/src:${PYTHONPATH:-}"
ros2 run apex_backup follow_gap_node --ros-args \
  -p vehicle_profile:="$APEX_VEHICLE_PROFILE" \
  -p vehicle_profile_sha256:="$APEX_VEHICLE_PROFILE_SHA256" \
  -p scan_frame:="$APEX_SCAN_FRAME" -p speed_frame:="$APEX_SPEED_FRAME" \
  -p native_latch_producer:="$APEX_EMBEDDED_PRODUCER"
```

The frames and producer must name the real configured sensor and Embedded
streams. A proposal requires original, nonexpired scan and signed wheel
speed data plus a confirmed native latch. Store the proposed delta in
`drive.steering_angle` and native longitudinal force/mass in
`drive.acceleration` under the APEX convention. The speed field is unused.
A STOPPED status reports unavailability and its reason. It does not carry a
command or certify physical standstill. A command lease is bounded by the
original input deadlines. The bridge must enforce the same rate and
validity at physical application and map the agreed native units.

For explicitly authorized standstill launch, the Supervisor issues a
short-lived grant on `/supervisor/startup`. Backup attaches that grant ID to
eligible proposals and caps the gap-derived speed reference at the shared
startup setting. The same obstacle, steering and longitudinal checks apply.
The grant expires locally and the Supervisor independently controls selection.
Ordinary recovery uses the existing follow-the-gap reference and feedback.
