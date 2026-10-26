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
from os.path import isfile
import sys
import argparse
import subprocess
import xml.etree.ElementTree as ET

# the directory in which this script resides
THISDIR = os.path.dirname(os.path.abspath(__file__))
if THISDIR not in sys.path:
    sys.path.append(THISDIR)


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
from sumoBridge import SumoControllerBridge
from metricsMontior import MetricsMonitor

DEFAULT_FOLDER = "brasil-nove-julho"
DEFAULT_TLS_ID = "cluster_1550389888_1550389890_28800609_28800741"
TLSID = DEFAULT_TLS_ID

DURATION = 18000

# 31340 viagens / dia => periodo = (24*60*60) / 31340 ≃ 2.757
BASE_PERIOD = 2.757

TOTAL_BY_AGE = 9249
TOTAL_OVER_60 = 2601

TOTAL_INDIVIDUAL_MOTORIZED = 27369
TOTAL_PEDESTRIAN = 3062


# Indicates the proportion of trips that should by taken by cars
CAR_MULTIPLIER = TOTAL_INDIVIDUAL_MOTORIZED / (
    TOTAL_PEDESTRIAN + TOTAL_INDIVIDUAL_MOTORIZED
)

PEDESTRIAN_MULTIPLIER = TOTAL_PEDESTRIAN / (
    TOTAL_PEDESTRIAN + TOTAL_INDIVIDUAL_MOTORIZED
)

# Data for São Paulo, taken from https://www.ibge.gov.br/estatisticas/sociais/populacao/34889-pessoas-com-deficiencia-e-as-desigualdades-sociais-no-brasil.html
MOBILITY_AID_MULTIPLIER = 0.063

ELDERLY_MULTIPLIER = (1 - MOBILITY_AID_MULTIPLIER) * (TOTAL_OVER_60 / TOTAL_BY_AGE)
REGULAR_MULTIPLIER = (1 - MOBILITY_AID_MULTIPLIER) * (1 - TOTAL_OVER_60 / TOTAL_BY_AGE)

# Since smaller period = more trips, divide the base period by the multipliers
REG_PED_PERIOD = BASE_PERIOD / (REGULAR_MULTIPLIER * PEDESTRIAN_MULTIPLIER)
ELD_PED_PERIOD = BASE_PERIOD / (ELDERLY_MULTIPLIER * PEDESTRIAN_MULTIPLIER)
MBA_PED_PERIOD = BASE_PERIOD / (MOBILITY_AID_MULTIPLIER * PEDESTRIAN_MULTIPLIER)
CAR_PERIOD = BASE_PERIOD / CAR_MULTIPLIER
# CAR_PERIOD = BASE_PERIOD

XML_FOLDER = ""
PEDESTRIAN_TYPES_FILE = "custom_types.xml"
PEDESTRIAN_TYPES_INFO = {
    "regular": {
        "routes-file": "regular.pedestrians.trip.xml",
        "prefix": "ped",
        "period": REG_PED_PERIOD,
        # "period": BASE_PERIOD,
    },
    "elderly": {
        "routes-file": "elderly.pedestrians.trip.xml",
        "prefix": "ePed",
        "period": ELD_PED_PERIOD,
    },
    "mobility_aid": {
        "routes-file": "mobility_aid.pedestrians.trip.xml",
        "prefix": "mPed",
        "period": MBA_PED_PERIOD,
    },
}

PASSENGER_TRIPS_FILE = "passenger.trips.xml"

SUMO_OUTPUT_FILE = "stats.xml"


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


def build_traffic_controller(
    tls_id: str, config_path: str
) -> tuple[BaseTrafficController, str]:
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
    return build_controller_from_config(topology, args.seed, config_path)


def read_sumo_stats(filepath):
    """
    Reads a SUMO statistics XML file and returns timeLoss values for both vehicles and pedestrians.
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    # Find the vehicleTripStatistics element
    vehicle_trip_stats = root.find("vehicleTripStatistics")
    if vehicle_trip_stats is None:
        raise ValueError("Could not find 'vehicleTripStatistics' element in XML")

    # Find the pedestrianStatistics element
    pedestrian_stats = root.find("pedestrianStatistics")
    if pedestrian_stats is None:
        raise ValueError("Could not find 'pedestrianStatistics' element in XML")

    # Extract the timeLoss values
    vehicle_time_loss = float(vehicle_trip_stats.get("timeLoss"))
    pedestrian_time_loss = float(pedestrian_stats.get("timeLoss"))

    return {
        "vehicleTimeLoss": vehicle_time_loss,
        "pedestrianTimeLoss": pedestrian_time_loss,
    }


def run(tls_id: str = DEFAULT_TLS_ID):
    random.seed(args.seed)
    """execute the TraCI control loop"""
    # track the duration for which the green phase of the vehicles has been
    # active
    greenTimeSoFar = 0

    # whether the pedestrian button has been pressed
    activeRequest = False

    controller, controller_type = build_traffic_controller(
        tls_id, args.controller_config
    )
    controller_bridge = SumoControllerBridge(
        tls_id, controller, [key for key in PEDESTRIAN_TYPES_INFO], args.ttl
    )
    monitor = MetricsMonitor(tls_id, controller.topology.movements)

    # main loop. do something every simulation step until no more vehicles are
    # loaded or running
    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()

        controller_bridge.step()
        monitor.step()

    monitor.report()

    vehicle_tpt, ped_tpt = monitor.get_throughputs()

    traci.close()

    print(controller_bridge._expire_count)

    error_rates = controller.get_error_rates()

    pedestrian_faults = monitor.get_ped_faults()
    regPedFaults = pedestrian_faults["regular"]
    eldPedFaults = pedestrian_faults["elderly"]
    mbaPedFaults = pedestrian_faults["mobility_aid"]

    vehicle_wait, ped_wait = monitor.get_waiting_times()

    # Reports: controllerType,seed,ttl,dropProbGivenPerson,detectMobilityAidProbGivenPerson,dropProbGivenMobilityAid,detectMobilityAidProbGivenMobilityAid,clsFAR,clsFRR,vehicleWait,pedestrianWait,vehicleThroughput,pedestrianThroughput,regPedFaults,eldPedFaults,mbaPedFaults,regPedTotal,eldPedTotal,mbaPedTotal,contActiv
    print(
        f"{controller_type},{args.seed},{args.ttl},{error_rates["dropProbGivenPerson"]},{error_rates["detectMobilityAidProbGivenPerson"]},{error_rates["dropProbGivenMobilityAid"]},{error_rates["detectMobilityAidProbGivenMobilityAid"]},{error_rates["clsFAR"]},{error_rates["clsFRR"]},{vehicle_wait},{ped_wait},{vehicle_tpt},{ped_tpt},{regPedFaults[1]},{eldPedFaults[1]},{mbaPedFaults[1]},{regPedFaults[0]},{eldPedFaults[0]},{mbaPedFaults[0]},{controller_bridge.counter}"
    )

    sys.stdout.flush()


def get_options():
    """define options for this script and interpret the command line"""
    optParser = argparse.ArgumentParser()
    optParser.add_argument(
        "--nogui",
        action="store_true",
        help="run the commandline version of sumo",
    )
    optParser.add_argument(
        "--folder",
        type=str,
        default=None,
        help=f"simulation folder (default: current directory if osm.sumocfg exists, else {DEFAULT_FOLDER})",
    )
    optParser.add_argument(
        "--tls-id",
        type=str,
        default=None,
        help=f"traffic light system ID (default: {DEFAULT_TLS_ID})",
    )
    optParser.add_argument(
        "--controller-config",
        type=str,
        default="controller_dummy.yaml",
        help="path to controller config file",
    )
    optParser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="simulation seed",
    )
    optParser.add_argument(
        "--ttl",
        type=int,
        default=0,
        help="steps before a override is discarded",
    )
    args = optParser.parse_args()
    return args


def generate_trips(type, file, prefix, period, seed=42):
    # generate the pedestrians for this simulation
    print(f"Generating trips for {type} with period {period}")
    randomTrips.main(
        randomTrips.get_options(
            [
                "-e",
                DURATION,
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
                period,
                "--fringe-factor",
                "max",
            ]
        )
    )


def generate_car_trips(file, seed=42):
    # generate the pedestrians for this simulation
    print(f"Generating car trips with period {CAR_PERIOD}")
    randomTrips.main(
        randomTrips.get_options(
            [
                "-e",
                DURATION,
                "--net-file",
                net,
                "--output-trip-file",
                file,
                "--seed",
                f"{seed}",  # make runs reproducible
                # prevent trips that start and end on the same edge
                "--min-distance",
                "1",
                "--trip-attributes",
                f'departPos="random" arrivalPos="random" ',
                "--binomial",
                "4",
                "--period",
                CAR_PERIOD,
                "--fringe-factor",
                "max",
            ]
        )
    )


# this is the main entry point of this script
if __name__ == "__main__":
    # load whether to run with or without GUI
    args = get_options()

    tls_id = args.tls_id if args.tls_id else DEFAULT_TLS_ID

    if args.folder:
        sim_folder = args.folder
        if not os.path.isabs(sim_folder):
            if os.path.isdir(sim_folder):
                sim_folder = os.path.abspath(sim_folder)
            else:
                sim_folder = os.path.abspath(os.path.join(THISDIR, sim_folder))
    elif os.path.exists("osm.sumocfg"):
        sim_folder = os.getcwd()
    else:
        sim_folder = os.path.abspath(os.path.join(THISDIR, DEFAULT_FOLDER))

    if not os.path.isabs(args.controller_config):
        for candidate in [
            args.controller_config,
            os.path.join(sim_folder, args.controller_config),
            os.path.join(THISDIR, args.controller_config),
            os.path.join(THISDIR, DEFAULT_FOLDER, args.controller_config),
        ]:
            if os.path.exists(candidate):
                args.controller_config = os.path.abspath(candidate)
                break

    os.chdir(sim_folder)

    if not os.path.exists(PEDESTRIAN_TYPES_FILE):
        for candidate in [
            os.path.join(THISDIR, "custom_types.xml"),
            os.path.join(THISDIR, DEFAULT_FOLDER, "custom_types.xml"),
        ]:
            if os.path.exists(candidate):
                PEDESTRIAN_TYPES_FILE = os.path.abspath(candidate)
                break

    # this script has been called from the command line. It will start sumo as a
    # server, then connect and run
    if args.nogui:
        sumoBinary = checkBinary("sumo")
    else:
        sumoBinary = checkBinary("sumo-gui")

    net = "osm.net.xml"

    for ped_type, info in PEDESTRIAN_TYPES_INFO.items():
        out_file = info["routes-file"]
        prefix = info["prefix"]
        period = info["period"]
        generate_trips(ped_type, out_file, prefix, period, args.seed)

    generate_car_trips(PASSENGER_TRIPS_FILE, args.seed)

    # this is the normal way of using traci. sumo is started as a
    # subprocess and then the python script connects and runs
    traci.start(
        [sumoBinary, "-c", "osm.sumocfg"],
        stdout=subprocess.PIPE,
    )
    run(tls_id)
