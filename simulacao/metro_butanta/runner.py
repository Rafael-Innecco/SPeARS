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
import optparse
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
import traci  # noqa
from sumolib import checkBinary  # noqa
import randomTrips  # noqa
import random

# minimum green time for the vehicles
MIN_GREEN_TIME = 15
# the first phase in tls plan. see 'pedcrossing.tll.xml'
VEHICLE_GREEN_PHASE = 0
PEDESTRIAN_GREEN_PHASE = 2
ALT_YELLOW_PHASE = 4

# the id of the traffic light (there is only one). This is identical to the
# id of the controlled intersection (by default)
TLSID = "cluster_2520196939_2520196944_30472361_30472365_#2more"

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


def run():
    random.seed()
    """execute the TraCI control loop"""
    # track the duration for which the green phase of the vehicles has been
    # active
    greenTimeSoFar = 0

    # whether the pedestrian button has been pressed
    activeRequest = False

    colors = ["\033[31m", "\033[32m", "\033[33m"]
    color_index = 0

    controlled_lanes = getPedestrianLanes()
    print(f"\033[32m{controlled_lanes}\033[0m")

    # main loop. do something every simulation step until no more vehicles are
    # loaded or running
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()

        vehicle_list = traci.vehicle.getIDList()
        person_list = traci.person.getIDList()
        person_prop = [
            {"id": person, "pos": traci.person.getPosition(person)}
            for person in person_list
        ]
        edge_list = traci.edge.getIDList()
        tl_list = traci.trafficlight.getIDList()
        # print(f"{colors[color_index]}{vehicle_list}\n{person_prop}\n{tl_list}\n\033[0m")
        color_index = (color_index + 1) % 3
        # decide wether there is a waiting pedestrian and switch if the green
        # phase for the vehicles exceeds its minimum duration

        if not activeRequest:
            activeRequest = checkWaitingPersons(controlled_lanes)

        if traci.trafficlight.getPhase(TLSID) == VEHICLE_GREEN_PHASE:
            greenTimeSoFar += 1
            if greenTimeSoFar > MIN_GREEN_TIME:
                # check whether someone has pushed the button
                if activeRequest:
                    draw = random.random()
                    phase_set = (
                        VEHICLE_GREEN_PHASE + 1 if draw >= 0.5 else ALT_YELLOW_PHASE
                    )
                    # switch to the next phase
                    traci.trafficlight.setPhase(TLSID, phase_set)
                    # reset state
                    activeRequest = False
                    greenTimeSoFar = 0

    sys.stdout.flush()
    traci.close()


def getPedestrianLanes():
    # Maybe change this to controlled lanes
    controlled_links = traci.trafficlight.getControlledLinks(TLSID)

    incoming_pedestrian_lanes = []

    for link in controlled_links:
        link = link[0]
        print(link)
        incoming = link[0]
        outgoing = link[1]
        via = link[2]

        incoming_allowed = traci.lane.getAllowed(incoming)
        print(incoming_allowed)

        if len(incoming_allowed) == 0 or "pedestrian" in incoming_allowed:
            incoming_pedestrian_lanes.append(incoming)

    return incoming_pedestrian_lanes


def checkWaitingPersons(lanes):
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


def get_options():
    """define options for this script and interpret the command line"""
    optParser = optparse.OptionParser()
    optParser.add_option(
        "--nogui",
        action="store_true",
        default=False,
        help="run the commandline version of sumo",
    )
    options, args = optParser.parse_args()
    return options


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
    options = get_options()

    # this script has been called from the command line. It will start sumo as a
    # server, then connect and run
    if options.nogui:
        sumoBinary = checkBinary("sumo")
    else:
        sumoBinary = checkBinary("sumo-gui")

    net = "osm.net.xml"
    # build the multi-modal network from plain xml inputs
    subprocess.call(
        [
            checkBinary("netconvert"),
            "-c",
            os.path.join(XML_FOLDER, "osm.netccfg"),
            "--output-file",
            net,
        ],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )

    for ped_type, info in PEDESTRIAN_TYPES_INFO.items():
        out_file = info["routes-file"]
        prefix = info["prefix"]
        generate_trips(ped_type, out_file, prefix)

    # this is the normal way of using traci. sumo is started as a
    # subprocess and then the python script connects and runs
    traci.start([sumoBinary, "-c", os.path.join(XML_FOLDER, "osm.sumocfg")])
    run()
