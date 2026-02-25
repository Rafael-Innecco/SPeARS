import pandas as pd
import os
from tqdm import tqdm

PATH = "data/PETA dataset"


def extract_labels():
    subsets = os.listdir(PATH)

    attributes = [
        "id",
        "personalLess15",
        "personalLess30",
        "personalLess45",
        "personalLess60",
        "personalLarger60",
        "carryingBabyBuggy",
        "carryingBackpack",
        "carryingOther",
        "carryingShoppingTro",
        "carryingUmbrella",
        "carryingFolder",
        "carryingLuggageCase",
        "carryingMessengerBag",
        "carryingNothing",
        "carryingSuitcase",
    ]

    result = {}

    for subset in subsets:
        print(subset)
        labels_file = f"{PATH}/{subset}/archive/Label.txt"
        print(labels_file)
        frame = []
        with open(labels_file) as f:
            for line in tqdm(f):
                split = line.split()
                id = split[0]
                row = {"id": id}
                for i in range(1, len(attributes)):
                    row[attributes[i]] = split.count(attributes[i])
                frame.append(row)
            result[subset] = pd.DataFrame(frame, columns=attributes)

    return result
