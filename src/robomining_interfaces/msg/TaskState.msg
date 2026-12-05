# Published by the task allocator on /fleet/tasks whenever a task changes state.
std_msgs/Header header
string task_id
string task_type                 # survey | patrol | inspect | sample | haul | goto
string state                     # PENDING | BLOCKED | ASSIGNED | ACTIVE | SUCCEEDED | FAILED
string robot_id
string[] depends_on
string detail
