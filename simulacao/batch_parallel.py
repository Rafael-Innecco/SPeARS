#!/usr/bin/python3
"""
Batch runner for SUMO traffic simulation with intelligent parallelization.
Each worker gets its own subdirectory with a copy of all necessary files.
This allows the same seed to be run with different parameters.
"""

import os
import sys
import csv
import subprocess
import argparse
import yaml
import shutil
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from threading import Lock

# Get the directory where this script resides
THISDIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_FOLDER = "brasil-nove-julho"
DEFAULT_TLS_ID = "cluster_1550389888_1550389890_28800609_28800741"

# Lock for CSV writes to prevent corruption
csv_lock = Lock()


def setup_worker_directory(worker_id: int, source_folder: str = DEFAULT_FOLDER) -> str:
    """
    Set up a worker's own subdirectory with copies of all necessary simulation files.
    Returns the path to the worker directory.
    """
    worker_dir = os.path.join(THISDIR, f".worker_{worker_id}")

    # Create worker directory
    os.makedirs(worker_dir, exist_ok=True)

    # Copy all necessary simulation files from source_folder to worker_dir
    for filename in os.listdir(source_folder):
        src = os.path.join(source_folder, filename)
        dst = os.path.join(worker_dir, filename)

        # Skip directories and already-copied files
        if os.path.isdir(src):
            continue
        if os.path.exists(dst):
            continue

        # Copy simulation files
        if filename.endswith((".xml", ".sumocfg", ".net", ".yaml", ".gz")):
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"Warning: Could not copy {filename}: {e}", file=sys.stderr)

    # If custom_types.xml is not in worker_dir, check THISDIR or DEFAULT_FOLDER
    if not os.path.exists(os.path.join(worker_dir, "custom_types.xml")):
        for candidate in [
            os.path.join(THISDIR, "custom_types.xml"),
            os.path.join(THISDIR, DEFAULT_FOLDER, "custom_types.xml"),
        ]:
            if os.path.exists(candidate):
                try:
                    shutil.copy2(
                        candidate, os.path.join(worker_dir, "custom_types.xml")
                    )
                    break
                except Exception as e:
                    pass

    return worker_dir


def cleanup_worker_directory(worker_id: int) -> None:
    """
    Clean up a worker's subdirectory after all simulations are done.
    """
    worker_dir = os.path.join(THISDIR, f".worker_{worker_id}")
    try:
        shutil.rmtree(worker_dir)
    except Exception as e:
        print(f"Warning: Could not clean up {worker_dir}: {e}", file=sys.stderr)


def create_controller_config(
    controller_type: str,
    drop_prob_person: float,
    detect_mobility_aid_person: float,
    drop_prob_mobility_aid: float,
    detect_mobility_aid_mobility_aid: float,
    classification_far: float,
    classification_frr: float,
    work_dir: str,
    seed: int,
    config_filename: str = "controller_batch.yaml",
) -> str:
    """
    Create a controller configuration YAML file with the given error rates and probabilities.
    Returns the path to the created config file (in the work_dir).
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

    config_file = os.path.join(work_dir, config_filename)
    with open(config_file, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return config_file


def run_simulation_in_worker(
    work_dir: str,
    seed: int,
    ttl: int,
    config_path: str,
    tls_id: str = DEFAULT_TLS_ID,
    tod: str = "manha",
    scenario: str = DEFAULT_FOLDER,
) -> tuple[int, str | None, str]:
    """
    Run a single simulation in the worker's directory.
    Returns: (seed,  output_line, status_message)
    """
    try:
        cmd = [
            sys.executable,
            os.path.join(THISDIR, "runner.py"),
            "--nogui",
            "--folder",
            work_dir,
            "--tls-id",
            tls_id,
            "--tod",
            tod,
            "--scenario",
            scenario,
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
            timeout=600,  # 10 minute timeout
            cwd=work_dir,
        )

        if result.returncode != 0:
            error_output = result.stderr[:150] if result.stderr else "Unknown error"
            return (seed, None, f"Return code {result.returncode}")

        # Extract the last line of output (the CSV data)
        output_lines = result.stdout.strip().split("\n")
        if output_lines and output_lines[-1]:
            return (seed, output_lines[-1], "success")
        else:
            return (seed, None, "No output")

    except subprocess.TimeoutExpired:
        return (seed, None, "Timeout")
    except Exception as e:
        return (seed, None, f"Error: {str(e)[:50]}")


def worker_process(
    worker_id: int,
    task_queue: list[tuple],
    output_csv: str,
    total_runs: int,
    folder: str = DEFAULT_FOLDER,
    tls_id: str = DEFAULT_TLS_ID,
    tod: str = "manha",
    scenario: str = DEFAULT_FOLDER,
) -> int:
    """
    Main worker process. Each worker:
    1. Sets up its own directory with copied files
    2. Processes all assigned parameter combinations
    3. Cleans up before exiting

    Returns number of successful simulations.
    """
    # Set up worker directory once
    work_dir = setup_worker_directory(worker_id, folder)

    success_count = 0
    run_count = 0
    global_run_count = 0

    try:
        for params in task_queue:
            (
                global_run_num,
                controller_type,
                drop_person,
                mobility_person,
                drop_mobility,
                mobility_mobility,
                cls_far,
                cls_frr,
                seed,
                ttl,
            ) = params

            run_count += 1
            global_run_count = global_run_num

            # Create config for this run (in worker directory)
            config_path = create_controller_config(
                controller_type,
                drop_person,
                mobility_person,
                drop_mobility,
                mobility_mobility,
                cls_far,
                cls_frr,
                work_dir,
                seed,
            )

            # Run simulation
            seed_result, output_line, status_msg = run_simulation_in_worker(
                work_dir, seed, ttl, config_path, tls_id, tod, scenario
            )

            # Write result to CSV (thread-safe)
            if output_line:
                with csv_lock:
                    with open(output_csv, "a", newline="") as csvfile:
                        writer = csv.writer(csvfile)
                        values = output_line.split(",")
                        writer.writerow(values)
                success_count += 1
                status = "✓"
            else:
                status = "✗"

            print(
                f"[{global_run_num:4d}/{total_runs}] {controller_type:15s} "
                f"det_person({drop_person:.2f},{mobility_person:.2f}) "
                f"det_mob({drop_mobility:.2f},{mobility_mobility:.2f}) "
                f"cls({cls_far:.2f},{cls_frr:.2f}) "
                f"seed={seed:4d} ttl={ttl:2d} {status} (worker {worker_id})"
            )

            # Clean up this config file
            try:
                os.remove(config_path)
            except:
                pass

    finally:
        # Clean up worker directory
        cleanup_worker_directory(worker_id)

    return success_count


def distribute_tasks_to_workers(
    param_combinations: list[tuple],
    num_workers: int,
) -> list[list[tuple]]:
    """
    Distribute parameter combinations across workers.
    Each worker gets a subset of tasks.
    Returns a list of task lists, one per worker.
    """
    task_lists = [[] for _ in range(num_workers)]

    for i, params in enumerate(param_combinations):
        worker_id = i % num_workers
        # Include global run number in the task
        task_with_num = (i + 1,) + params
        task_lists[worker_id].append(task_with_num)

    return task_lists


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
    num_workers: int = 4,
    folder: str = DEFAULT_FOLDER,
    tls_id: str = DEFAULT_TLS_ID,
    tod: str = "manha",
    scenario: str = DEFAULT_FOLDER,
) -> None:
    """
    Run a batch of simulations with all combinations of parameters.
    Distributes work to workers, each with their own directory.
    """
    if not os.path.isabs(folder):
        if os.path.isdir(folder):
            folder = os.path.abspath(folder)
        else:
            folder = os.path.abspath(os.path.join(THISDIR, folder))

    output_path = os.path.join(THISDIR, output_csv)

    # CSV header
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

    # Calculate total runs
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
    print(f"TOD: {tod}")
    print(f"Scenario: {scenario}")
    print(f"Using {num_workers} parallel workers")
    print(f"Results will be written to: {output_path}")
    print()

    # Initialize CSV file with header
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_header)

    # Generate all parameter combinations
    param_combinations = list(
        product(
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
    )

    # Distribute tasks to workers
    task_lists = distribute_tasks_to_workers(param_combinations, num_workers)

    print(f"Task distribution:")
    for i, tasks in enumerate(task_lists):
        print(f"  Worker {i}: {len(tasks)} tasks")
    print()

    success_count = 0

    # Run workers
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                worker_process,
                worker_id,
                task_lists[worker_id],
                output_path,
                total_runs,
                folder,
                tls_id,
                tod,
                scenario,
            )
            for worker_id in range(num_workers)
        ]

        # Collect results
        for future in futures:
            success_count += future.result()

    print()
    print(f"Batch run complete: {success_count}/{total_runs} successful")
    print(f"Results saved to: {output_path}")


def get_options():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Batch runner for SUMO traffic simulation with smart parallelization. "
        "Each worker gets its own directory, allowing the same seed to run with different parameters."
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
        choices=["dummy", "increase_next", "always", "next_and_current", "extend_red"],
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

    # Output and parallelization options
    parser.add_argument(
        "--output",
        type=str,
        default="simulation_results.csv",
        help="Output CSV filename (default: simulation_results.csv)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)",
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
    parser.add_argument(
        "--tod", type=str, default="manha", help="Time of day for demand generation"
    )
    parser.add_argument(
        "--scenario", type=str, default="manha", help="scenario for demand generation"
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
        num_workers=args.workers,
        folder=args.folder,
        tls_id=args.tls_id,
        tod=args.tod,
        scenario=args.scenario,
    )
