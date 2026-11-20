from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from os import wait
import random
from sys import _current_exceptions
import yaml
import math

REGULAR_PEDESTRIAN_SPEED = 1.2
ELDERLY_PEDESTRIAN_SPEED = 0.8
MOBILITY_AID_PEDESTRIAN_SPEED = 0.43


class MovementType(Enum):
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"


@dataclass
class Movement:
    """One controlled connection — static, one per state-string position."""

    index: int
    movement_type: MovementType
    from_lane: str
    to_lane: str
    via_lane: str


@dataclass
class IntersectionTopology:
    """Built once at startup from SUMO data. No traci import here or below."""

    movements: list[Movement]
    conflicts: list[set[int]]  # movement.index -> incompatible indices
    fixed_phases: list[int] = field(default_factory=list)  # optional, from the XML

    def compatible(self, a: int, b: int) -> bool:
        return b not in self.conflicts[a]


@dataclass
class MovementDemand:
    vehicle_count: int = 0
    # Pedestrian counts stored in a dict to account for differetn pedestrian types
    pedestrian_counts: dict[str, int] = field(default_factory=dict)
    waiting_time: float = 0.0


@dataclass(frozen=True)
class Phase:
    index: int  # native id within the program's phase list
    movements: list[int]  # green movement indices in this phase (gGy)
    priority_movements: list[int]  # Priority green movements(G)
    yellow_movements: list[int]  # Yellow movemente (y)
    default_duration: float
    min_duration: float | None = None
    max_duration: float | None = None


@dataclass
class ControllerDecision:
    advance: bool = False  # end current phase early, move to the next one
    current_phase_duration: float | None = (
        None  # override remaining time of the active phase
    )
    scheduled_durations: dict[int, float] = field(default_factory=dict)
    # phase.index -> duration to use the *next* time that phase activates


@dataclass
class IntersectionState:
    demand: dict[int, MovementDemand]
    active_phase: int
    time_in_phase: float
    current_phase_duration: float
    phases: list[Phase]  # so the controller can see min/max bounds
    pending_overrides: dict[int, float]  # what's already scheduled, so the controller
    # doesn't need to re-issue the same one every tick


class BaseTrafficController(ABC):
    def __init__(self, topology: IntersectionTopology) -> None:
        self.topology = topology

    @abstractmethod
    def decide(self, state: IntersectionState) -> ControllerDecision: ...

    @classmethod
    @abstractmethod
    def from_config(
        cls, topology: IntersectionTopology, seed: int, config: dict
    ) -> "BaseTrafficController":
        """Parse config dict and instantiate this controller type."""
        ...

    def get_error_rates(self) -> dict:
        return {
            "dropProbGivenPerson": 0,
            "detectMobilityAidProbGivenPerson": 0,
            "dropProbGivenMobilityAid": 0,
            "detectMobilityAidProbGivenMobilityAid": 0,
            "clsFAR": 0,
            "clsFRR": 0,
        }


# Never changes the duration of the phases
class DummyTrafficController(BaseTrafficController):
    def decide(self, state: IntersectionState) -> ControllerDecision:
        # print(f"\033[36mGot state: {state}\033[0m]")
        return ControllerDecision(False, None, {})

    @classmethod
    def from_config(
        cls, topology: IntersectionTopology, seed: int, config: dict
    ) -> "DummyTrafficController":
        return cls(topology)


# Never changes the duration of the phases
class AlwaysTrafficController(BaseTrafficController):
    def decide(self, state: IntersectionState) -> ControllerDecision:
        num_phases = len(state.phases)
        current_phase = state.phases[state.active_phase]
        next_phase = state.phases[(state.active_phase + 1) % num_phases]

        override = next_phase.default_duration * (
            REGULAR_PEDESTRIAN_SPEED / MOBILITY_AID_PEDESTRIAN_SPEED
        )
        next_override = {next_phase.index: override}

        return ControllerDecision(False, None, next_override)

        # for i in next_phase.movements:
        #     if self.topology.movements[i].movement_type != MovementType.PEDESTRIAN:
        #         continue
        #
        #     override = next_phase.default_duration * (
        #         REGULAR_PEDESTRIAN_SPEED / MOBILITY_AID_PEDESTRIAN_SPEED
        #     )
        #     next_override = {next_phase.index: override}
        #
        #     return ControllerDecision(False, None, next_override)
        #
        # return ControllerDecision(False, None, {})

    @classmethod
    def from_config(
        cls, topology: IntersectionTopology, seed: int, config: dict
    ) -> "AlwaysTrafficController":
        return cls(topology)


@dataclass
class DetectionModelFailRate:
    # If 0 <= roll < dropProbGivenLabel -> drop
    # If dropProbGivenLabel <= roll < dropMobilityAidProbGivenLabel + dropProbGivenLabel -> mobilityAid
    # If dropMobilityAidProbGivenLabel + dropProbGivenLabel <= roll -> person
    dropProbGivenPerson: float
    detectMobilityAidProbGivenPerson: float
    dropProbGivenMobilityAid: float
    detectMobilityAidProbGivenMobilityAid: float


@dataclass
class ClassificationModelFailRate:
    far: float
    frr: float


# Increases the duration of the next phase if an elderly or mobility aided
# pedestrian is found.
# Applies missclassification and missdetection rates to better approach a real system
class IncreaseNextController(BaseTrafficController):
    def __init__(
        self,
        topology: IntersectionTopology,
        detectionProb: DetectionModelFailRate,
        classificationProb: ClassificationModelFailRate,
        seed: int,
    ) -> None:
        self.detectionProb = detectionProb
        self.classificationProb = classificationProb
        self.detectionRng = random.Random(seed)
        self.classificationRng = random.Random(seed + 1)
        super().__init__(topology)

    @classmethod
    def from_config(
        cls, topology: IntersectionTopology, seed: int, config: dict
    ) -> "IncreaseNextController":
        detection_prob = DetectionModelFailRate(
            dropProbGivenPerson=config.get("detection_drop_prob_given_person", 0.5),
            detectMobilityAidProbGivenPerson=config.get(
                "detection_mobility_aid_prob_given_person", 0.5
            ),
            dropProbGivenMobilityAid=config.get(
                "detection_drop_prob_given_mobility_aid", 0.5
            ),
            detectMobilityAidProbGivenMobilityAid=config.get(
                "detection_mobility_aid_prob_given_mobility_aid", 0.5
            ),
        )
        classification_prob = ClassificationModelFailRate(
            far=config.get("classification_far", 0.5),
            frr=config.get("classification_frr", 0.5),
        )
        return cls(topology, detection_prob, classification_prob, seed)

    def _warp_demand(self, demand: dict[str, int]):
        adjusted_demand = {"regular": 0, "elderly": 0, "mobility_aid": 0}

        # [0_________detection___________]

        for i in range(demand["regular"]):
            detection_roll = self.detectionRng.random()

            if detection_roll < self.detectionProb.dropProbGivenPerson:
                # drop
                continue

            if (
                detection_roll
                < self.detectionProb.dropProbGivenPerson
                + self.detectionProb.detectMobilityAidProbGivenPerson
            ):
                adjusted_demand["mobility_aid"] += 1
                continue

            classification_roll = self.classificationRng.random()
            if classification_roll < self.classificationProb.far:
                adjusted_demand["elderly"] += 1
                continue

            adjusted_demand["regular"] += 1

        for i in range(demand["elderly"]):
            detection_roll = self.detectionRng.random()

            if detection_roll < self.detectionProb.dropProbGivenPerson:
                # drop
                continue

            if (
                detection_roll
                < self.detectionProb.dropProbGivenPerson
                + self.detectionProb.detectMobilityAidProbGivenPerson
            ):
                adjusted_demand["mobility_aid"] += 1
                continue

            classification_roll = self.classificationRng.random()
            if classification_roll < self.classificationProb.frr:
                adjusted_demand["regular"] += 1
                continue

            adjusted_demand["elderly"] += 1

        for i in range(demand["mobility_aid"]):
            detection_roll = self.detectionRng.random()

            if detection_roll < self.detectionProb.dropProbGivenMobilityAid:
                # drop
                continue

            if (
                detection_roll
                < self.detectionProb.dropProbGivenMobilityAid
                + self.detectionProb.detectMobilityAidProbGivenMobilityAid
            ):
                adjusted_demand["mobility_aid"] += 1
                continue

            classification_roll = self.classificationRng.random()
            if classification_roll < 0.5:
                adjusted_demand["elderly"] += 1
                continue

            adjusted_demand["regular"] += 1

        return adjusted_demand

    def decide(self, state: IntersectionState) -> ControllerDecision:
        num_phases = len(state.phases)
        current_phase = state.phases[state.active_phase]
        next_phase = state.phases[(state.active_phase + 1) % num_phases]

        current_override = state.pending_overrides.get(next_phase.index, 0)
        next_override = {}

        for i in state.demand:
            if not (i in next_phase.movements):
                continue

            if self.topology.movements[i].movement_type != MovementType.PEDESTRIAN:
                continue

            pedestrian_demand = state.demand[i].pedestrian_counts
            pedestrian_demand = self._warp_demand(pedestrian_demand)
            for ptype in pedestrian_demand:
                if pedestrian_demand[ptype] > 0:
                    if ptype == "regular":
                        continue

                    if ptype == "elderly":
                        current_override = max(
                            next_phase.default_duration
                            * (REGULAR_PEDESTRIAN_SPEED / ELDERLY_PEDESTRIAN_SPEED),
                            current_override,
                        )
                        next_override = {next_phase.index: current_override}
                        continue

                    current_override = next_phase.default_duration * (
                        REGULAR_PEDESTRIAN_SPEED / MOBILITY_AID_PEDESTRIAN_SPEED
                    )

                    next_override = {next_phase.index: current_override}

                    return ControllerDecision(False, None, next_override)

        return ControllerDecision(False, None, next_override)

    def get_error_rates(self) -> dict:
        return {
            "dropProbGivenPerson": self.detectionProb.dropProbGivenPerson,
            "detectMobilityAidProbGivenPerson": self.detectionProb.detectMobilityAidProbGivenPerson,
            "dropProbGivenMobilityAid": self.detectionProb.dropProbGivenMobilityAid,
            "detectMobilityAidProbGivenMobilityAid": self.detectionProb.detectMobilityAidProbGivenMobilityAid,
            "clsFAR": self.classificationProb.far,
            "clsFRR": self.classificationProb.frr,
        }


class NextAndCurrentController(IncreaseNextController):
    def decide(self, state: IntersectionState) -> ControllerDecision:
        num_phases = len(state.phases)
        current_phase = state.phases[state.active_phase]
        next_phase = state.phases[(state.active_phase + 1) % num_phases]

        current_override = state.pending_overrides.get(next_phase.index, 0)
        next_override = {}

        current_phase_override = None

        time_left_in_phase = time_left_in_phase = max(
            0.0, state.current_phase_duration - state.time_in_phase
        )

        for i in state.demand:
            active_in_current = i in current_phase.movements
            if not ((i in next_phase.movements) or active_in_current):
                continue

            if self.topology.movements[i].movement_type != MovementType.PEDESTRIAN:
                continue

            pedestrian_demand = state.demand[i].pedestrian_counts
            pedestrian_demand = self._warp_demand(pedestrian_demand)
            for ptype in pedestrian_demand:
                if pedestrian_demand[ptype] > 0:
                    if ptype == "regular":
                        continue

                    if ptype == "elderly":
                        if active_in_current:
                            elderly_override_total_length = (
                                current_phase.default_duration
                                * (REGULAR_PEDESTRIAN_SPEED / ELDERLY_PEDESTRIAN_SPEED)
                            )
                            needed_left = (
                                elderly_override_total_length - state.time_in_phase
                            )
                            if needed_left > time_left_in_phase:
                                if (
                                    current_phase_override is None
                                    or needed_left > current_phase_override
                                ):
                                    current_phase_override = needed_left

                        current_override = max(
                            next_phase.default_duration
                            * (REGULAR_PEDESTRIAN_SPEED / ELDERLY_PEDESTRIAN_SPEED),
                            current_override,
                        )
                        next_override = {next_phase.index: current_override}
                        continue

                    if active_in_current:
                        mba_override_total_length = current_phase.default_duration * (
                            REGULAR_PEDESTRIAN_SPEED / MOBILITY_AID_PEDESTRIAN_SPEED
                        )
                        needed_left = mba_override_total_length - state.time_in_phase
                        if needed_left > time_left_in_phase:
                            if (
                                current_phase_override is None
                                or needed_left > current_phase_override
                            ):
                                current_phase_override = needed_left

                        continue

                    current_override = next_phase.default_duration * (
                        REGULAR_PEDESTRIAN_SPEED / MOBILITY_AID_PEDESTRIAN_SPEED
                    )

                    next_override = {next_phase.index: current_override}

                    # Cannot early return due to possible activity in current phase
                    continue

        return ControllerDecision(False, current_phase_override, next_override)


class ExtendRedController(IncreaseNextController):
    def __init__(
        self,
        topology: IntersectionTopology,
        detectionProb: DetectionModelFailRate,
        classificationProb: ClassificationModelFailRate,
        seed: int,
    ) -> None:
        self._consecutive_requirement = 3
        self._consecutive_elderly = 0
        self._consecutive_mobility_aid = 0
        self._last_phase = None
        super().__init__(topology, detectionProb, classificationProb, seed)

    def _compute_base_length(
        self, state: IntersectionState, base_phase: int
    ) -> tuple[float, float]:
        base_movements = state.phases[base_phase].movements
        num_phases = len(state.phases)
        follow = (base_phase + 1) % num_phases
        length = state.phases[base_phase].default_duration
        deduction = 0.0

        possible_yellows = state.phases[follow].yellow_movements
        found_match = False
        for m in possible_yellows:
            if m in base_movements:
                found_match = True

        if found_match:
            yellow_length = state.phases[follow].default_duration
            length = length + yellow_length
            deduction = yellow_length

        return (length, deduction)

    def decide(self, state: IntersectionState) -> ControllerDecision:
        num_phases = len(state.phases)
        current_phase = state.phases[state.active_phase]
        next_phase = state.phases[(state.active_phase + 1) % num_phases]
        next_next_phase = state.phases[(next_phase.index + 1) % num_phases]

        next_phase_override = state.pending_overrides.get(next_phase.index, 0)
        next_next_phase_override = state.pending_overrides.get(next_next_phase.index, 0)
        override_dict = {}

        elderly_detected_this = False
        mba_detected_this = False

        if self._last_phase != current_phase.index:
            self._consecutive_elderly = 0
            self._consecutive_mobility_aid = 0
            self._last_phase = current_phase.index

        for i in state.demand:
            if self.topology.movements[i].movement_type != MovementType.PEDESTRIAN:
                continue

            active_in_current = i in current_phase.movements
            active_in_next = i in next_phase.movements
            if not (active_in_next or active_in_current):
                continue

            # print("Relevant pedestrian movement: ", i)
            # At this point we now that the pedestrian phase is either active now or active in the next phase
            # Every pedestrian phase is followed by an all-red phase, this is what we extend (next_phase or next_next_phase)
            all_red_phase = None
            pedestrian_green_phase = None
            if active_in_next:
                all_red_phase = next_next_phase
                pedestrian_green_phase = next_phase
            else:
                all_red_phase = next_phase
                pedestrian_green_phase = current_phase

            # default_cross_time = (
            #     all_red_phase.default_duration + pedestrian_green_phase.default_duration
            # )

            default_cross_time, deduction_cross_time = self._compute_base_length(
                state, all_red_phase.index
            )

            pedestrian_demand = state.demand[i].pedestrian_counts
            pedestrian_demand = self._warp_demand(pedestrian_demand)
            for ptype, count in pedestrian_demand.items():
                if count <= 0 or ptype == "regular":
                    continue

                if ptype == "elderly":
                    if not elderly_detected_this:
                        self._consecutive_elderly += 1
                        elderly_detected_this = True

                    if self._consecutive_elderly < self._consecutive_requirement:
                        continue
                elif ptype == "mobility_aid":
                    if not mba_detected_this:
                        self._consecutive_mobility_aid += 1
                        mba_detected_this = True

                    if self._consecutive_mobility_aid < self._consecutive_requirement:
                        continue

                speed = (
                    ELDERLY_PEDESTRIAN_SPEED
                    if ptype == "elderly"
                    else MOBILITY_AID_PEDESTRIAN_SPEED
                )
                target_length = default_cross_time * (REGULAR_PEDESTRIAN_SPEED / speed)
                target_all_red = target_length - deduction_cross_time

                if active_in_current:
                    next_phase_override = max(next_phase_override, target_all_red)
                    override_dict[next_phase.index] = next_phase_override
                    continue
                else:
                    next_next_phase_override = max(
                        next_next_phase_override, target_all_red
                    )
                    override_dict[next_next_phase.index] = next_next_phase_override

        if not elderly_detected_this:
            self._consecutive_elderly = 0

        if not mba_detected_this:
            self._consecutive_mobility_aid = 0

        return ControllerDecision(False, None, override_dict)


# Registry: maps config type names to controller classes
CONTROLLER_REGISTRY: dict[str, type[BaseTrafficController]] = {
    "dummy": DummyTrafficController,
    "increase_next": IncreaseNextController,
    "always": AlwaysTrafficController,
    "next_and_current": NextAndCurrentController,
    "extend_red": ExtendRedController,
}


def load_controller_config(config_path: str) -> dict:
    """Load config from YAML or JSON file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_controller_from_config(
    topology: IntersectionTopology, seed: int, config_path: str
) -> tuple[BaseTrafficController, str]:
    """Factory: read config file, validate type, instantiate controller."""
    config = load_controller_config(config_path)

    controller_type = config.get("type")
    if not controller_type:
        raise ValueError(f"Config must specify 'type' field")

    if controller_type not in CONTROLLER_REGISTRY:
        available = ", ".join(CONTROLLER_REGISTRY.keys())
        raise ValueError(
            f"Unknown controller type '{controller_type}'. " f"Available: {available}"
        )

    controller_class = CONTROLLER_REGISTRY[controller_type]
    return controller_class.from_config(topology, seed, config), controller_type
