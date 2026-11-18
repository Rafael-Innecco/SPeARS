import os
import sys
from types import new_class

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")
from sumolib.net import lane
import traci  # noqa
from sumolib import checkBinary  # noqa
import randomTrips  # noqa
import random

from trafficControl import *


class SumoControllerBridge:
    # Class that handles the connection between the sumo simulation and the traffic controller

    def __init__(
        self,
        tls_id: str,
        controller: BaseTrafficController,
        ped_types: list[str],
        override_ttl_steps: int = 5,
    ) -> None:
        self.tls_id = tls_id
        self.controller = controller
        self._overrides: dict[int, float] = {}  # phase.index -> pending duration
        self._override_stamp: dict[int, int] = (
            {}
        )  # phase.index -> step it was last requested
        self._step_count = 0
        self._ttl = override_ttl_steps
        self._last_phase: int | None = None
        self._phases: list[Phase] = []
        self._ped_types = ped_types

        self._expire_count = 0

        self._init_phases()

        # counts number of times a phase duration was altered
        self.counter = 0

        self._current_assigned_duration: float = 0.0
        self._current_phase_activated = False

    def _init_phases(self):
        traci_phases = traci.trafficlight.getAllProgramLogics(self.tls_id)[
            0
        ].getPhases()

        for i in range(len(traci_phases)):
            tphase = traci_phases[i]

            green_list = []
            priority_list = []
            yellow_list = []
            for j in range(len(tphase.state)):
                if tphase.state[j] in "G":
                    priority_list.append(j)
                if tphase.state[j] in "y":
                    yellow_list.append(j)
                if tphase.state[j] in "Ggy":
                    green_list.append(j)

            self._phases.append(
                Phase(
                    index=i,
                    movements=green_list,
                    priority_movements=priority_list,
                    yellow_movements=yellow_list,
                    default_duration=tphase.duration,
                    min_duration=tphase.minDur,
                    max_duration=tphase.maxDur,
                )
            )

    def _build_state(self, current_phase: int) -> IntersectionState:
        demand = {}
        for i in range(len(self.controller.topology.movements)):
            movement = self.controller.topology.movements[i]
            edge = traci.lane.getEdgeID(movement.from_lane)
            to_edge = traci.lane.getEdgeID(movement.to_lane)
            via_edge = traci.lane.getEdgeID(movement.via_lane)

            vehicle_count = traci.lane.getLastStepVehicleNumber(movement.from_lane)

            # This works for what we need because the edge is the walking area close to the
            # intersection (i.e. The junctions walking area). This captures people waiting to cross, passing thorugh, or just starting to cross
            if movement.movement_type == MovementType.PEDESTRIAN:
                pedestrian_ids = set(traci.edge.getLastStepPersonIDs(edge)) | set(
                    traci.edge.getLastStepPersonIDs(to_edge)
                )
            else:
                pedestrian_ids = set()

            wait = traci.lane.getWaitingTime(movement.from_lane)
            ped_counts = {}
            for key in self._ped_types:
                ped_counts[key] = 0

            for pid in pedestrian_ids:
                ptype = traci.person.getTypeID(pid)
                ped_counts[ptype] = ped_counts[ptype] + 1

            movement_demand = MovementDemand(
                vehicle_count=vehicle_count,
                pedestrian_counts=ped_counts,
                waiting_time=wait,
            )

            demand[i] = movement_demand

        active_phase = current_phase
        time_in_phase = traci.trafficlight.getSpentDuration(tlsID=self.tls_id)
        current_phase_duration = traci.trafficlight.getPhaseDuration(tlsID=self.tls_id)

        phases = self._phases

        pending_overrides = self._overrides

        return IntersectionState(
            demand=demand,
            active_phase=current_phase,
            time_in_phase=time_in_phase,
            current_phase_duration=current_phase_duration,
            phases=phases,
            pending_overrides=pending_overrides,
        )

    def step(self) -> None:
        current = traci.trafficlight.getPhase(self.tls_id)
        self._step_count += 1

        if current != self._last_phase:
            self._current_phase_activated = False
            if current in self._overrides:
                override_dur = self._overrides.pop(current)
                traci.trafficlight.setPhaseDuration(self.tls_id, override_dur)
                self._current_assigned_duration = override_dur
                self.counter += 1
            else:
                self._current_assigned_duration = self._phases[current].default_duration

            self._override_stamp.pop(current, None)

        self._last_phase = current

        # # expire overrides that haven't been re-requested within the last n steps
        # for idx in [
        #     i
        #     for i, t in self._override_stamp.items()
        #     if self._step_count - t > self._ttl
        # ]:
        #     self._overrides.pop(idx, None)
        #     self._override_stamp.pop(idx)
        #     self._expire_count += 1

        state = self._build_state(current)
        decision = self.controller.decide(state)

        if decision.current_phase_duration is not None:
            new_total = state.time_in_phase + decision.current_phase_duration
            if new_total > self._current_assigned_duration:
                traci.trafficlight.setPhaseDuration(
                    self.tls_id, decision.current_phase_duration
                )
                self._current_assigned_duration = new_total
                if not self._current_phase_activated:
                    self.counter += 1
                    self._current_phase_activated = True

        # (re)stamp every override the controller requested this tick
        for idx, dur in decision.scheduled_durations.items():
            self._overrides[idx] = dur
            self._override_stamp[idx] = self._step_count

        if decision.advance:
            next_index = (current + 1) % len(state.phases)
            traci.trafficlight.setPhase(self.tls_id, next_index)
