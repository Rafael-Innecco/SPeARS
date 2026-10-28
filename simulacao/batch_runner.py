#!/usr/bin/python3
"""
Batch runner for SUMO traffic simulation.
Executes runner.py multiple times with varying seeds and controller error rates,
recording results to a CSV file.
"""

import os
import sys
import csv
import subprocess
import argparse
import yaml
from pathlib import Path
from itertools import product

# Get the directory where this script resides
THISDIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_FOLDER = "brasil-nove-julho"
DEFAULT_TLS_ID = "cluster_1550389888_1550389890_28800609_28800741"


def create_controller_config(
    controller_type: str,
    drop_prob_person: float,
    detect_mobility_aid_person: float,
    drop_prob_mobility_aid: float,
    detect_mobility_aid_mobility_aid: float,
    classification_far: float,
    classification_frr: float,
    config_path: str = "controller_batch.yaml",
) -> str:
    """
    Create a controller configuration YAML file with the given error rates and probabilities.
    Returns the path to the created config file.
    """
    config = {
        "type": controller_type,
        "detection_drop_prob_given_person": drop_prob_person,
        "detection_mobility_aid_prob_given_person": detect_mobility_aid_person,
        "detection_drop_prob_given_mobility_aid": drop_prob_mobility_aid,
        "detection_mobility_aid_prob_given_mobility_aid": detect_mobility_aid_mobility_aid,
        "classification_far": classification_far,
        "classification_frr": classification_frr,
    }

    config_file = os.path.abspath(os.path.join(THISDIR, config_path))
    with open(config_file, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return config_file


def run_simulation(
    seed: int,
    ttl: int,
    config_path: str,
    folder: str = DEFAULT_FOLDER,
    tls_id: str = DEFAULT_TLS_ID,
) -> str:
    """
    Run a single simulation with the given seed and controller config.
    Returns the output line from runner.py (CSV formatted).
    """
    try:
        cmd = [
            sys.executable,
            os.path.join(THISDIR, "runner.py"),
            "--nogui",
            "--folder",
            folder,
            "--tls-id",
            tls_id,
            "--controller-config",
            config_path,
            "--seed",
            str(seed),
            "--ttl",
            str(ttl),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout per simulation
            cwd=THISDIR,
        )

        if result.returncode != 0:
            print(
                f"Warning: Simulation with seed {seed} failed with return code {result.returncode}",
                file=sys.stderr,
            )
            print(f"stderr: {result.stderr}", file=sys.stderr)
            return None

        # Extract the last line of output (the CSV data)
        output_lines = result.stdout.strip().split("\n")
        if output_lines:
            return output_lines[-1]
        else:
            print(
                f"Warning: No output from simulation with seed {seed}", file=sys.stderr
            )
            return None

    except subprocess.TimeoutExpired:
        print(f"Warning: Simulation with seed {seed} timed out", file=sys.stderr)
        return None
    except Exception as e:
        print(f"Error running simulation with seed {seed}: {e}", file=sys.stderr)
        return None


def run_batch(
    seeds: list[int],
    ttls: list[int],
    controller_types: list[str],
    drop_prob_person_values: list[float],
    detect_mobility_aid_person_values: list[float],
    drop_prob_mobility_aid_values: list[float],
    detect_mobility_aid_mobility_aid_values: list[float],
    classification_far_values: list[float],
    classification_frr_values: list[float],
    output_csv: str = "simulation_results.csv",
    folder: str = DEFAULT_FOLDER,
    tls_id: str = DEFAULT_TLS_ID,
) -> None:
    """
    Run a batch of simulations with all combinations of parameters.
    Results are written to a CSV file.
    """
    if not os.path.isabs(folder):
        if os.path.isdir(folder):
            folder = os.path.abspath(folder)
        else:
            folder = os.path.abspath(os.path.join(THISDIR, folder))

    output_path = os.path.join(THISDIR, output_csv)

    # CSV header (matches the output from runner.py)
    csv_header = [
        "controllerType",
        "seed",
        "ttl",
        "dropProbGivenPerson",
        "detectMobilityAidProbGivenPerson",
        "dropProbGivenMobilityAid",
        "detectMobilityAidProbGivenMobilityAid",
        "clsFAR",
        "clsFRR",
        "vehicleWait",
        "pedestrianWait",
        "vehicleThroughput",
        "pedestrianThroughput",
        "regPedFaults",
        "eldPedFaults",
        "mbaPedFaults",
        "regPedTotal",
        "eldPedTotal",
        "mbaPedTotal",
        "contActiv",
    ]

    total_runs = (
        len(seeds)
        * len(ttls)
        * len(controller_types)
        * len(drop_prob_person_values)
        * len(detect_mobility_aid_person_values)
        * len(drop_prob_mobility_aid_values)
        * len(detect_mobility_aid_mobility_aid_values)
        * len(classification_far_values)
        * len(classification_frr_values)
    )

    print(f"Starting batch run: {total_runs} total simulations")
    print(f"Simulation folder: {folder}")
    print(f"TLS ID: {tls_id}")
    print(f"Results will be written to: {output_path}")

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)

        run_count = 0
        success_count = 0

        # Generate all parameter combinations
        param_combinations = product(
            controller_types,
            drop_prob_person_values,
            detect_mobility_aid_person_values,
            drop_prob_mobility_aid_values,
            detect_mobility_aid_mobility_aid_values,
            classification_far_values,
            classification_frr_values,
            seeds,
            ttls,
        )

        for (
            controller_type,
            drop_person,
            mobility_person,
            drop_mobility,
            mobility_mobility,
            cls_far,
            cls_frr,
            seed,
            ttl,
        ) in param_combinations:
            run_count += 1
            print(
                f"[{run_count}/{total_runs}] Running: {controller_type} "
                f"det_person(drop={drop_person}, mob={mobility_person}) "
                f"det_mob(drop={drop_mobility}, mob={mobility_mobility}) "
                f"cls({cls_far:.2f},{cls_frr:.2f}) "
                f"seed={seed} ttl={ttl}...",
                end=" ",
                flush=True,
            )

            # Create config for this run
            config_path = create_controller_config(
                controller_type,
                drop_person,
                mobility_person,
                drop_mobility,
                mobility_mobility,
                cls_far,
                cls_frr,
            )

            # Run simulation
            output_line = run_simulation(
                seed, ttl, config_path, folder=folder, tls_id=tls_id
            )

            if output_line:
                # Parse the output and write to CSV
                values = output_line.split(",")
                writer.writerow(values)
                csvfile.flush()  # Ensure data is written immediately
                success_count += 1
                print("✓")
            else:
                print("✗ (failed)")

    print(f"\nBatch run complete: {success_count}/{total_runs} successful simulations")
    print(f"Results saved to: {output_path}")


def get_options():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Batch runner for SUMO traffic simulation with parameter sweep"
    )

    # Seed options
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="List of seeds to run (default: 42 123 456)",
    )

    parser.add_argument(
        "--ttls",
        type=int,
        nargs="+",
        default=[5],
        help="List of TTL values to test (default: 5)",
    )

    # Controller options
    parser.add_argument(
        "--controller-types",
        type=str,
        nargs="+",
        default=["dummy"],
        choices=["dummy", "increase_next", "always"],
        help="Controller types to test (default: dummy)",
    )

    # Detection probabilities
    parser.add_argument(
        "--detection-drop-person",
        type=float,
        nargs="+",
        default=[0.0],
        help="Detection drop probability given person (default: 0.0)",
    )
    parser.add_argument(
        "--detection-mobility-aid-person",
        type=float,
        nargs="+",
        default=[0.0],
        help="Detection mobility aid probability given person (default: 0.0)",
    )
    parser.add_argument(
        "--detection-drop-mobility-aid",
        type=float,
        nargs="+",
        default=[0.0],
        help="Detection drop probability given mobility aid (default: 0.0)",
    )
    parser.add_argument(
        "--detection-mobility-aid-mobility-aid",
        type=float,
        nargs="+",
        default=[0.0],
        help="Detection mobility aid probability given mobility aid (default: 0.0)",
    )

    # Classification error rates
    parser.add_argument(
        "--classification-far",
        type=float,
        nargs="+",
        default=[0.0],
        help="Classification False Alarm Rate values (default: 0.0)",
    )
    parser.add_argument(
        "--classification-frr",
        type=float,
        nargs="+",
        default=[0.0],
        help="Classification False Rejection Rate values (default: 0.0)",
    )

    # Output options
    parser.add_argument(
        "--output",
        type=str,
        default="simulation_results.csv",
        help="Output CSV filename (default: simulation_results.csv)",
    )

    # Scenario options
    parser.add_argument(
        "--folder",
        type=str,
        default=DEFAULT_FOLDER,
        help=f"Folder containing simulation files (default: {DEFAULT_FOLDER})",
    )
    parser.add_argument(
        "--tls-id",
        type=str,
        default=DEFAULT_TLS_ID,
        help=f"Traffic light system ID (default: {DEFAULT_TLS_ID})",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = get_options()

    run_batch(
        seeds=args.seeds,
        ttls=args.ttls,
        controller_types=args.controller_types,
        drop_prob_person_values=args.detection_drop_person,
        detect_mobility_aid_person_values=args.detection_mobility_aid_person,
        drop_prob_mobility_aid_values=args.detection_drop_mobility_aid,
        detect_mobility_aid_mobility_aid_values=args.detection_mobility_aid_mobility_aid,
        classification_far_values=args.classification_far,
        classification_frr_values=args.classification_frr,
        output_csv=args.output,
        folder=args.folder,
        tls_id=args.tls_id,
    )
