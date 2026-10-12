import os
from dataclasses import dataclass, fields, asdict

import pandas as pd
import argparse
import matplotlib.pyplot as plt


def get_options():
    """define options for this script and interpret the command line"""
    optParser = argparse.ArgumentParser()
    optParser.add_argument(
        "--file",
        type=str,
        required=True,
        help="csv results file",
    )
    optParser.add_argument(
        "--output-dir",
        type=str,
        default="plots",
        help="directory to save generated graphs",
    )
    optParser.add_argument(
        "--no-plots",
        action="store_true",
        help="disable graph generation",
    )
    args = optParser.parse_args()
    return args


@dataclass()
class Metrics:
    vehicle_wait: float
    pedestrian_wait: float
    vehicle_througput: float
    pedestrian_througput: float
    regular_pedestrian_faults: float
    elderly_pedestrian_faults: float
    mobility_aid_pedestrian_faults: float
    regular_pedestrian_total: float
    elderly_pedestrian_total: float
    mobility_aid_pedestrian_total: float
    regular_pedestrian_fault_pct: float
    elderly_pedestrian_fault_pct: float
    mobility_aid_pedestrian_pct: float
    controller_activations: float


def get_average_metrics(df: pd.DataFrame, column: str) -> dict[str, Metrics]:
    unique_values = df[column].unique()
    metrics = {}

    for value in unique_values:
        select = df.loc[df[column] == value]

        regular_pedestrian_faults = select["regPedFaults"].mean()
        elderly_pedestrian_faults = select["eldPedFaults"].mean()
        mobility_aid_pedestrian_faults = select["mbaPedFaults"].mean()
        regular_pedestrian_total = select["regPedTotal"].mean()
        elderly_pedestrian_total = select["eldPedTotal"].mean()
        mobility_aid_pedestrian_total = select["mbaPedTotal"].mean()

        metric = Metrics(
            vehicle_wait=select["vehicleWait"].mean(),
            pedestrian_wait=select["pedestrianWait"].mean(),
            vehicle_througput=select["vehicleThroughput"].mean(),
            pedestrian_througput=select["pedestrianThroughput"].mean(),
            regular_pedestrian_faults=regular_pedestrian_faults,
            elderly_pedestrian_faults=elderly_pedestrian_faults,
            mobility_aid_pedestrian_faults=mobility_aid_pedestrian_faults,
            regular_pedestrian_total=regular_pedestrian_faults,
            elderly_pedestrian_total=elderly_pedestrian_faults,
            mobility_aid_pedestrian_total=mobility_aid_pedestrian_faults,
            regular_pedestrian_fault_pct=(
                regular_pedestrian_faults / regular_pedestrian_total
            ),
            elderly_pedestrian_fault_pct=(
                elderly_pedestrian_faults / elderly_pedestrian_total
            ),
            mobility_aid_pedestrian_pct=(
                mobility_aid_pedestrian_faults / mobility_aid_pedestrian_total
            ),
            controller_activations=select["contActiv"].mean(),
        )

        metrics[value] = metric

    return metrics


def print_grouped_metrics(grouped_metrics: dict[str, dict]) -> None:
    """print grouped metrics as an aligned, human-readable report"""
    for var, results in grouped_metrics.items():
        print(f"=== Grouped by {var} ===")
        for value, metrics in results.items():
            print(f"\n{var} = {value}")
            for field, amount in asdict(metrics).items():
                label = field.replace("_", " ").capitalize()
                print(f"    {label:<32}{amount:>12.3f}")
        print()


def plot_metrics(
    grouped_metrics: dict[str, dict[str, Metrics]], output_dir: str
) -> None:
    """generate and save graphs for each column and metric analyzed"""
    os.makedirs(output_dir, exist_ok=True)
    metric_fields = [f.name for f in fields(Metrics)]

    for var, results in grouped_metrics.items():
        # Sort keys/x-values if possible for cleaner plots
        try:
            x_vals = sorted(results.keys(), key=lambda k: float(k))
        except (ValueError, TypeError):
            x_vals = list(results.keys())

        x_labels = [str(x) for x in x_vals]

        for metric in metric_fields:
            y_vals = [getattr(results[x], metric) for x in x_vals]

            plt.figure(figsize=(8, 5))
            plt.plot(x_labels, y_vals, marker="o", linestyle="-")

            metric_title = metric.replace("_", " ").title()
            plt.title(f"{metric_title} vs {var}")
            plt.xlabel(var)
            plt.ylabel(metric_title)
            plt.grid(True)
            plt.tight_layout()

            filename = f"{var}_{metric}.png"
            filepath = os.path.join(output_dir, filename)
            plt.savefig(filepath)
            plt.close()

    print(f"Graphs successfully saved to directory: {output_dir}")


if __name__ == "__main__":
    args = get_options()

    data = pd.read_csv(args.file)

    # variables = ["clsFAR", "clsFRR", "ttl"]
    # variables = ["ttl"]
    variables = ["controllerType"]

    grouped_metrics = {}
    for var in variables:
        if var in data.columns:
            result = get_average_metrics(data, var)
            grouped_metrics[var] = result

    print_grouped_metrics(grouped_metrics)

    if not args.no_plots:
        plot_metrics(grouped_metrics, args.output_dir)
