import os
import sys
import csv
from collections import defaultdict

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


class MetricsMonitor:
    def __init__(self, tls_id, topology: IntersectionTopology):
        movements = topology.movements
        self.tls_id = tls_id
        # crossing edge -> signal index
        self.crossings = {}

        for m in movements:
            if m.movement_type != MovementType.PEDESTRIAN:
                continue
            edge = traci.lane.getEdgeID(m.via_lane)
            if edge.startswith(":") and "_c" in edge:
                self.crossings[edge] = m.index

        self.veh_lanes = {
            m.from_lane for m in movements if m.movement_type == MovementType.VEHICLE
        }
        self.ped_edges = {
            traci.lane.getEdgeID(m.from_lane)
            for m in movements
            if m.movement_type == MovementType.PEDESTRIAN
        }

        self.dt = traci.simulation.getDeltaT()
        self.veh_wait = defaultdict(float)  # vid -> seconds stopped
        self.ped_wait = defaultdict(float)  # pid -> seconds stopped
        self.waitped_type = {}  # pid -> type

        self.prev = defaultdict(set)  # edge -> pids on it last step
        self.active = {}  # (pid, edge) -> entry record
        self.records = []  # finished crossings

        # vehicles exit through the to_lane edges of the vehicle movements
        self.veh_exit_edges = {
            traci.lane.getEdgeID(m.to_lane)
            for m in movements
            if m.movement_type == MovementType.VEHICLE
        }
        self.veh_passed = set()  # vids that have cleared the intersection
        self.ped_crossed = 0  # completed crossings (all pedestrian types)
        self.t_start = traci.simulation.getTime()

        self.topology: IntersectionTopology = topology

    def _track_waiting(self, now):
        for lane in self.veh_lanes:
            for vid in traci.lane.getLastStepVehicleIDs(lane):
                if traci.vehicle.getSpeed(vid) < 0.1:
                    self.veh_wait[vid] += self.dt
                else:
                    self.veh_wait.setdefault(vid, 0.0)  # seen, but not waiting

        for edge in self.ped_edges:
            for pid in traci.edge.getLastStepPersonIDs(edge):
                waitid = f"{pid}_{edge}"
                self.waitped_type.setdefault(waitid, traci.person.getTypeID(pid))
                if traci.person.getSpeed(pid) < 0.1:
                    self.ped_wait[waitid] += self.dt
                else:
                    self.ped_wait.setdefault(waitid, 0.0)

    def _track_throughput(self, now):
        for edge in self.veh_exit_edges:
            for vid in traci.edge.getLastStepVehicleIDs(edge):
                # only count vehicles that actually came through our incoming lanes
                if vid in self.veh_wait and vid not in self.veh_passed:
                    self.veh_passed.add(vid)

    def step(self):
        now = traci.simulation.getTime()
        self._track_waiting(now)
        self._track_throughput(now)
        state_str = traci.trafficlight.getRedYellowGreenState(self.tls_id)
        next_switch = traci.trafficlight.getNextSwitch(self.tls_id)

        for edge, idx in self.crossings.items():
            if idx != self.topology.movements[idx].index:
                print(
                    f"\033[31mFound discrepancy : {idx} // {self.topology.movements[idx].index}"
                )

            sig = state_str[idx]
            on = set(traci.edge.getLastStepPersonIDs(edge))

            for pid in on - self.prev[edge]:  # just stepped on
                self.active[(pid, edge)] = {
                    "pid": pid,
                    "type": traci.person.getTypeID(pid),
                    "crossing": edge,
                    "t_enter": now,
                    "signal_at_entry": sig,
                    "green_left_at_entry": next_switch - now if sig in "Gg" else 0.0,
                    "stranded": False,
                }

            for pid in on:  # still on the crossing
                if sig in "rR":
                    conflicts = self.topology.conflicts[idx]
                    for conf in conflicts:
                        csig = state_str[conf]
                        if csig in "ygG":
                            self.active[(pid, edge)]["stranded"] = True
                            break

            for pid in self.prev[edge] - on:  # just left
                rec = self.active.pop((pid, edge), None)
                if rec:
                    rec["t_exit"] = now
                    self.records.append(rec)
                    self.ped_crossed += 1

            self.prev[edge] = on

    def get_ped_faults(self):
        by_type = defaultdict(lambda: [0, 0])  # type -> [total, stranded]
        for r in self.records:
            if r["signal_at_entry"] in "Gg":  # exclude entries made on red
                by_type[r["type"]][0] += 1
                by_type[r["type"]][1] += r["stranded"]

        return by_type

    def get_waiting_times(self):
        tv = sum(self.veh_wait.values())

        tp = sum(self.ped_wait.values())

        mean_v = tv / max(len(self.veh_wait), 1)
        mean_p = tp / max(len(self.ped_wait), 1)

        return mean_v, mean_p

    def get_throughputs(self):
        duration_h = max(traci.simulation.getTime() - self.t_start, 1e-9) / 3600
        nv, npd = len(self.veh_passed), self.ped_crossed
        vtp = nv / duration_h
        ptp = npd / duration_h
        return vtp, ptp

    def report(self):
        by_type = defaultdict(lambda: [0, 0])  # type -> [total, stranded]
        for r in self.records:
            if r["signal_at_entry"] in "Gg":  # exclude entries made on red
                by_type[r["type"]][0] += 1
                by_type[r["type"]][1] += r["stranded"]

        for t, (n, s) in by_type.items():
            print(
                f"{t:14s} crossed on green: {n:4d}  caught by red: {s:4d}  ({s/max(n,1):.1%})"
            )

        tv = sum(self.veh_wait.values())
        print(
            f"Vehicles:    total wait {tv:8.1f}s over {len(self.veh_wait)} vehicles "
            f"(mean {tv/max(len(self.veh_wait),1):.1f}s)"
        )

        by_type = defaultdict(list)
        for waitid, w in self.ped_wait.items():
            by_type[self.waitped_type[waitid]].append(w)
        for t, ws in by_type.items():
            print(
                f"Pedestrians {t:14s} total {sum(ws):8.1f}s  mean {sum(ws)/len(ws):.1f}s  n={len(ws)}"
            )

        duration_h = max(traci.simulation.getTime() - self.t_start, 1e-9) / 3600
        nv, npd = len(self.veh_passed), self.ped_crossed
        print(
            f"Throughput  vehicles: {nv} ({nv/duration_h:.0f}/h)   "
            f"pedestrians: {npd} crossings ({npd/duration_h:.0f}/h)"
        )
