class Path:
    def __init__(self, vehicle_count: int, pedestrian_counts: dict[str, int]) -> None:
        # Vehicles and pedestrians are ot able to use the path at the same time
        # Vehicles go through and pedestrians go across
        self.vehicle_count = vehicle_count
        self.pedestrian_counts = pedestrian_counts


class Intersection:
    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths


class BaseTrafficControler:
    def __init__(self) -> None:
        pass
