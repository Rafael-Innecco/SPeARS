#!/usr/bin/python3
# Eclipse SUMO, Simulation of Urban MObility; see https://eclipse.dev/sumo
# Copyright (C) 2009-2026 German Aerospace Center (DLR) and others.
# This program and the accompanying materials are made available under the
# terms of the Eclipse Public License 2.0 which is available at
# https://www.eclipse.org/legal/epl-2.0/
# This Source Code may also be made available under the following Secondary
# Licenses when the conditions for such availability set forth in the Eclipse
# Public License 2.0 are satisfied: GNU General Public License, version 2
# or later which is available at
# https://www.gnu.org/licenses/old-licenses/gpl-2.0-standalone.html
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

# @file    runner.py
# @author  Lena Kalleske
# @author  Daniel Krajzewicz
# @author  Michael Behrisch
# @author  Jakob Erdmann
# @date    2009-03-26

"""
Tutorial for traffic light control via the TraCI interface.
This scenario models a pedestrian crossing which switches on demand.
"""

from __future__ import absolute_import
from __future__ import print_function

import os
import sys
import argparse
import subprocess

# the directory in which this script resides
THISDIR = os.path.dirname(__file__)


# we need to import python modules from the $SUMO_HOME/tools directory
# If the environment variable SUMO_HOME is not set, try to locate the python
# modules relative to this script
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

# minimum green time for the vehicles
MIN_GREEN_TIME = 15
# the first phase in tls plan. see 'pedcrossing.tll.xml'
VEHICLE_GREEN_PHASE = 0
PEDESTRIAN_GREEN_PHASE = 2
ALT_YELLOW_PHASE = 4

# the id of the traffic light (there is only one). This is identical to the
# id of the controlled intersection (by default)
TLSID = "cluster_1550389888_1550389890_28800609_28800741"

# pedestrian edges at the controlled intersection
# WALKINGAREAS = [":C_w0", ":C_w1"]
# CROSSINGS = [":C_c0"]

XML_FOLDER = ""
PEDESTRIAN_TYPES_FILE = "custom_types.xml"
PEDESTRIAN_TYPES_INFO = {
    "regular": {"routes-file": "regular.pedestrians.trip.xml", "prefix": "ped"},
    "elderly": {"routes-file": "elderly.pedestrians.trip.xml", "prefix": "ePed"},
    "mobility_aid": {
        "routes-file": "mobility_aid.pedestrians.trip.xml",
        "prefix": "mPed",
    },
}


class SumoControllerBridge:
    # Class that handles the connection between the sumo simulation and the traffic controller

    def __init__(self, tls_id: str, controller: BaseTrafficController) -> None:
        self.tls_id = tls_id
        self.controller = controller
        self._overrides: dict[int, float] = {}  # phase.index -> pending duration
        self._last_phase: int | None = None
        self._phases: list[Phase] = []

        self._init_phases()

    def _init_phases(self):
        traci_phases = traci.trafficlight.getAllProgramLogics(self.tls_id)[
            0
        ].getPhases()

        for i in range(len(traci_phases)):
            tphase = traci_phases[i]

            green_list = []
            for j in range(len(tphase.state)):
                if tphase.state[j].upper() == "G":
                    green_list.append(j)

            self._phases.append(
                Phase(
                    index=i,
                    movements=green_list,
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

            vehicle_count = traci.lane.getLastStepVehicleNumber(movement.from_lane)

            # This works for what we need because the edge is the walking area close to the
            # intersection (i.e. The junctions walking area). This captures people waiting to cross, passing true, or just starting to cross
            pedestrian_ids = traci.edge.getLastStepPersonIDs(edge)

            lane_len = traci.lane.getLength(movement.from_lane)

            wait = traci.lane.getWaitingTime(movement.from_lane)

            ped_counts = {}
            for key in PEDESTRIAN_TYPES_INFO:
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

        phases = self._phases

        pending_overrides = self._overrides

        return IntersectionState(
            demand=demand,
            active_phase=current_phase,
            time_in_phase=time_in_phase,
            phases=phases,
            pending_overrides=pending_overrides,
        )

    def step(self) -> None:
        current = traci.trafficlight.getPhase(self.tls_id)

        # apply a pending override the instant we land on that phase
        if current != self._last_phase and current in self._overrides:
            traci.trafficlight.setPhaseDuration(
                self.tls_id, self._overrides.pop(current)
            )

        self._last_phase = current

        state = self._build_state(current)
        decision = self.controller.decide(state)

        if decision.current_phase_duration is not None:
            traci.trafficlight.setPhaseDuration(
                self.tls_id, decision.current_phase_duration
            )

        self._overrides.update(decision.scheduled_durations)

        if decision.advance:
            next_index = (current + 1) % len(state.phases)
            traci.trafficlight.setPhase(self.tls_id, next_index)


def getPedestrianLanes(tls_id: str):
    # Maybe change this to controlled lanes
    controlled_links = traci.trafficlight.getControlledLinks(tls_id)

    incoming_pedestrian_lanes = []

    for link in controlled_links:
        link = link[0]
        # print(link)
        incoming = link[0]
        outgoing = link[1]
        via = link[2]

        incoming_allowed = traci.lane.getAllowed(incoming)
        # print(incoming_allowed)

        if len(incoming_allowed) == 0 or "pedestrian" in incoming_allowed:
            incoming_pedestrian_lanes.append(incoming)

    return incoming_pedestrian_lanes


def checkWaitingPersons(lanes) -> bool:
    """check whether a person has requested to cross the street"""
    # check both sides of the crossing
    for lane in lanes:
        edge = traci.lane.getEdgeID(lane)
        peds = traci.edge.getLastStepPersonIDs(edge)
        # check who is waiting at the crossing
        # we assume that pedestrians push the button upon
        # standing still for 1s
        for ped in peds:
            if traci.person.getWaitingTime(ped) == 1:
                numWaiting = traci.trafficlight.getServedPersonCount(
                    TLSID, PEDESTRIAN_GREEN_PHASE
                )
                print(
                    "%s: pedestrian %s pushes the button (waiting: %s)"
                    % (traci.simulation.getTime(), ped, numWaiting)
                )
                return True
    return False


def build_traffic_controller(tls_id: str, config_path: str) -> BaseTrafficController:
    movements = []
    fixed_phases = []

    # Get movements from the getControledLinks method
    controlled_links = traci.trafficlight.getControlledLinks(tls_id)

    for i in range(0, len(controlled_links)):
        link = controlled_links[i][0]
        incoming = link[0]
        outgoing = link[1]
        via = link[2]

        incoming_allowed = traci.lane.getAllowed(incoming)

        movement_type = MovementType.VEHICLE
        if "pedestrian" in incoming_allowed:
            movement_type = MovementType.PEDESTRIAN

        if via == "":
            via = outgoing

        link_movement = Movement(
            index=i,
            movement_type=movement_type,
            from_lane=incoming,
            to_lane=outgoing,
            via_lane=via,
        )

        movements.append(link_movement)

    conflicts = [set() for m in movements]

    for i in range(0, len(movements)):
        conflict_lane_ids = traci.lane.getFoes(movements[i].via_lane, "")
        for j in range(0, len(movements)):
            if j == i:
                continue

            if movements[j].via_lane in conflict_lane_ids:
                conflicts[i].add(j)
                conflicts[j].add(i)

    topology = IntersectionTopology(
        movements=movements, conflicts=conflicts, fixed_phases=fixed_phases
    )
    return build_controller_from_config(topology, config_path)
    # return IncreaseNextController(
    #     topology, ModelFailRate(far=0.5, frr=0.5), ModelFailRate(far=0.5, frr=0.5)
    # )
    # return DummyTrafficController(topology)


def run():
    random.seed()
    """execute the TraCI control loop"""
    # track the duration for which the green phase of the vehicles has been
    # active
    greenTimeSoFar = 0

    # whether the pedestrian button has been pressed
    activeRequest = False

    # controlled_lanes = getPedestrianLanes(TLSID)
    # print(f"\033[32m{controlled_lanes}\033[0m")

    # print(f"{traci.trafficlight.getCompleteRedYellowGreenDefinition(TLSID)}")

    controller = build_traffic_controller(TLSID, args.controller_config)
    controller_bridge = SumoControllerBridge(TLSID, controller)

    # main loop. do something every simulation step until no more vehicles are
    # loaded or running
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()

        # decide wether there is a waiting pedestrian and switch if the green
        # phase for the vehicles exceeds its minimum duration

        # if not activeRequest:
        #     activeRequest = checkWaitingPersons(controlled_lanes)
        #
        # if traci.trafficlight.getPhase(TLSID) == VEHICLE_GREEN_PHASE:
        #     greenTimeSoFar += 1
        #     if greenTimeSoFar > MIN_GREEN_TIME:
        #         # check whether someone has pushed the button
        #         if activeRequest:
        #             draw = random.random()
        #             phase_set = (
        #                 VEHICLE_GREEN_PHASE + 1 if draw >= 0.5 else ALT_YELLOW_PHASE
        #             )
        #             # switch to the next phase
        #             traci.trafficlight.setPhase(TLSID, phase_set)
        #             # reset state
        #             activeRequest = False
        #             greenTimeSoFar = 0

        controller_bridge.step()

    sys.stdout.flush()
    traci.close()


def get_options():
    """define options for this script and interpret the command line"""
    optParser = argparse.ArgumentParser()
    optParser.add_argument(
        "--nogui",
        action="store_true",
        help="run the commandline version of sumo",
    )
    optParser.add_argument(
        "--controller-config",
        type=str,
        default="controller_config.yaml",
        help="path to controller config file",
    )
    args = optParser.parse_args()
    return args


def generate_trips(type, file, prefix, seed=42):
    # generate the pedestrians for this simulation
    randomTrips.main(
        randomTrips.get_options(
            [
                "--net-file",
                net,
                "--output-trip-file",
                file,
                "--seed",
                f"{seed}",  # make runs reproducible
                "--pedestrians",
                "--prefix",
                prefix,
                # prevent trips that start and end on the same edge
                "--min-distance",
                "1",
                "--trip-attributes",
                f'departPos="random" arrivalPos="random" type="{type}"',
                "--additional-file",
                PEDESTRIAN_TYPES_FILE,
                "--binomial",
                "4",
                "--period",
                "35",
            ]
        )
    )


# this is the main entry point of this script
if __name__ == "__main__":
    # load whether to run with or without GUI
    args = get_options()

    # this script has been called from the command line. It will start sumo as a
    # server, then connect and run
    if args.nogui:
        sumoBinary = checkBinary("sumo")
    else:
        sumoBinary = checkBinary("sumo-gui")

    net = "osm.net.xml"

    # # build the multi-modal network from plain xml inputs
    # subprocess.call(
    #     [
    #         checkBinary("netconvert"),
    #         "-c",
    #         os.path.join(XML_FOLDER, "osm.netccfg"),
    #         "--output-file",
    #         net,
    #     ],
    #     stdout=sys.stdout,
    #     stderr=sys.stderr,
    # )

    for ped_type, info in PEDESTRIAN_TYPES_INFO.items():
        out_file = info["routes-file"]
        prefix = info["prefix"]
        generate_trips(ped_type, out_file, prefix)

    # this is the normal way of using traci. sumo is started as a
    # subprocess and then the python script connects and runs
    traci.start([sumoBinary, "-c", os.path.join(XML_FOLDER, "osm.sumocfg")])
    run()
