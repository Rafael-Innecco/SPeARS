from dataclasses import dataclass, asdict

from numpy import number
import pandas as pd
import argparse


def get_options():
    """define options for this script and interpret the command line"""
    optParser = argparse.ArgumentParser()
    optParser.add_argument(
        "--file",
        type=str,
        help="csv results file",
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
    controller_activations: float


def get_average_metrics(df: pd.DataFrame, column: str) -> dict[str, Metrics]:
    print(f"================= {column} =====================")

    unique_values = df[column].unique()
    metrics = {}

    for value in unique_values:
        select = df.loc[df[column] == value]

        metric = Metrics(
            vehicle_wait=select["vehicleWait"].mean(),
            pedestrian_wait=select["pedestrianWait"].mean(),
            vehicle_througput=select["vehicleThroughput"].mean(),
            pedestrian_througput=select["pedestrianThroughput"].mean(),
            regular_pedestrian_faults=select["regPedFaults"].mean(),
            elderly_pedestrian_faults=select["eldPedFaults"].mean(),
            mobility_aid_pedestrian_faults=select["mbaPedFaults"].mean(),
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


if __name__ == "__main__":
    args = get_options()

    data = pd.read_csv(args.file)

    variables = ["decFAR", "decFRR", "clsFAR", "clsFRR"]

    grouped_metrics = {}
    for var in variables:
        result = get_average_metrics(data, var)
        grouped_metrics[var] = result

    print_grouped_metrics(grouped_metrics)
