"""Optional imports for the original Isaac Gym simulator."""

try:
    from isaacgym import gymapi, gymtorch
except ModuleNotFoundError as exc:
    if exc.name != "isaacgym":
        raise
    gymapi = gymtorch = None
