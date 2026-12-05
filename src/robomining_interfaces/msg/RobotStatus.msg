# Heartbeat every robot agent publishes on /fleet/status (latched by the allocator).
std_msgs/Header header
string robot_id
string robot_type
string kind                      # ground | air
string[] capabilities
string state                     # IDLE | BUSY | ERROR | OFFLINE
string current_task_id
geometry_msgs/Pose pose          # world frame
float32 battery_pct              # simulated
