import os
import requests
import tarfile
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import json
import glob
import pandas as pd
from datetime import datetime


def download_data(
    fname="fly_bubble_20201204.tar.gz",
    url="https://osf.io/q7vhy/download",
    datadir="view0",
):
    # # @title Download the data

    if not os.path.exists(fname):
        r = requests.get(url, allow_redirects=True)
        with open(fname, "wb") as ftar:
            ftar.write(r.content)
        print("Fly pose data have been downloaded.")

    # Untar fly pose data
    if not os.path.exists(datadir):
        with tarfile.open(fname, "r") as f:
            f.extractall(".")  # specify which folder to extract to
            # remove tar file
            os.remove(fname)
            print("Fly pose data have been unzipped.")
    else:
        print("Fly pose data already unzipped.")

    assert (
        os.path.exists(Path(datadir) / "train")
        and os.path.exists(Path(datadir) / "test")
        and os.path.exists(Path(datadir) / "train_annotations.json")
        and os.path.exists(Path(datadir) / "test_annotations.json")
    ), "Could not find all necessary data after unzipping."
    print("Found all fly pose data.")

    return


# def load_annotations(fname):
#     # Read annotation information
#     with open(fname) as f:
#         data = json.load(f)

#     # list_of_dicts = data['annotations'] # list of dicts
#     # dict_of_lists = {row: data[row] for row in data }
#     dict_of_lists = list_to_dict(data['annotations'])
#     data = pd.json_normalize(data)
#     ntrainims = len(data["images"])

#     # Make sure we have all the images
#     t = glob(os.path.join(traindir, "*.png"))
#     print(f"N. train images = {ntrainims}, number of images unzipped = {len(t)}")
#     assert ntrainims == len(t), "number of annotations and number of images do not match"

# def list_to_dict(lst):
#     return { item: lst[item] for item in lst }

# if __name__=='__main__':
#     load_annotations('view0/train_annotations.json')
