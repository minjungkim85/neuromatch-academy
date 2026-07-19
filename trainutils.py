import os
import numpy as np

import re
import glob
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from unet import UNet

from time import time

def set_seed(seed=None, in_colab=False):
    if seed is None:
        seed = int(time())

    np.random.seed(seed)
    torch.manual_seed(seed)
    if in_colab:
        torch.cuda.manual_seed_all(seed)

    return seed

def config_optimizer(net_params, learning_rate=0.001, weight_decay=1e-8, momentum=0.9):
    # Gradient descent
    optimizer = optim.RMSprop(
        net_params,
        lr=learning_rate,  # Initial learning rate. Adapts with lr_scheduler.
        weight_decay=weight_decay,  # Change of learning rate with time.
        momentum=momentum,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "max", patience=2)
    return optimizer, scheduler


def load_latest_checkpoint(
        savedir: Path | str, 
        model: UNet, 
        optimizer: torch.optim.Optimizer, 
        scheduler: torch.optim.lr_scheduler.LRScheduler, 
        device: torch.device | str = "cpu"):

    files = list(Path(savedir).glob("*.pt")) + list(Path(savedir).glob("*.pth"))

    if not files:
        raise FileNotFoundError

    def get_ids(f):
        m = re.search(r"epoch_?(?P<epoch>\d+)_batch_?(?P<batch>\d+)\.pt$", f)
        e = int(m.group("epoch"))
        b = int(m.group("batch"))
        return (e,b)
    
    epoch, batch = sorted( [get_ids(str(f)) for f in files] )[-1]

    checkpoint = torch.load(Path(savedir) / f'epoch_{epoch}_batch_{batch}.pt', map_location=device)

    if epoch is not checkpoint['epoch'] or batch is not checkpoint['batch']:
        raise KeyError("File name does not match saved epoch and batch IDs!")

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    return epoch, batch


def train(
    net: UNet,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str | torch.device = "cpu",
    savedir: str | Path = ".",
    start_epoch: int = 1,
    stop_epoch: int = 10,
):
    """https://github.com/milesial/Pytorch-UNet/blob/master/train.py"""

    # Dataset size
    n_total = len(dataloader.dataset)  # type: ignore[arg-type]

    # # Gradient descent
    # optimizer = optim.RMSprop(
    #     net.parameters(),
    #     lr=0.001,  # Initial learning rate. Adapts with lr_scheduler.
    #     weight_decay=1e-8,  # Change of learning rate with time.
    #     momentum=0.9,
    # )

    # # TODO 
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "max", patience=2)

    # Binary cross entropy loss with sigmoid activation.
    # https://github.com/milesial/Pytorch-UNet
    criterion = nn.BCEWithLogitsLoss()

    # Store loss per epoch
    epoch_losses = np.nan * np.ones(stop_epoch)

    # Loop through entire training data set nepochs times
    for epoch in range(start_epoch, stop_epoch + 1):
        net.train()  # Engage training mode
        epoch_loss = 0

        with tqdm(total=n_total, desc=f"Epoch {epoch}/{stop_epoch}", unit="img") as pbar:

            # loop through each batch in the training data
            for batch in dataloader:
                # compute the loss
                imgs = batch["image"].to(
                    device=device, dtype=torch.float32
                )  # transfer to GPU
                hm_labels = batch["heatmaps"].to(
                    device=device, dtype=torch.float32
                )  # transfer to GPU

                # gradient descent
                optimizer.zero_grad()
                hm_preds = net(imgs)
                loss = criterion(hm_preds, hm_labels)  # compute loss
                epoch_loss += loss.item()
                loss.backward()
                nn.utils.clip_grad_value_(net.parameters(), 0.1)
                optimizer.step()

                pbar.set_postfix(**{"loss (batch)": loss.item()})
                pbar.update(imgs.shape[0])

        print(f"loss (epoch) = {epoch_loss}")
        epoch_losses[epoch] = epoch_loss

        torch.save(
            net.state_dict(),
            os.path.join(savedir, f"epoch_{epoch}.pth"),
        )

    torch.save(net.state_dict(), os.path.join(savedir, f"epoch_{epoch}.pth"))
    return epoch_losses


def eval(net: UNet, loader: DataLoader, device: torch.device | str = "cpu"):

    # Engage evaluation mode
    net.eval()

    ninput = len(loader.dataset)  # type: ignore[arg-type]
    nlandmarks = loader.dataset.dataset.nlandmarks  # type: ignore[arg-type]
    err_dist = torch.nan * torch.ones(ninput, nlandmarks)
    img_ids = torch.nan * torch.ones(ninput)
    start_i = 0

    for batch in loader:

        # For each image, for each feature, get heatmap of predictions
        with torch.no_grad():
            hm_preds = torch.sigmoid(net(batch["image"].to(device)))

        # For each image, for each feature, get location of maximum response
        idx = torch.argmax(
            hm_preds.reshape(
                (
                    hm_preds.shape[0],  # ninput
                    hm_preds.shape[1],  # nlandmarks
                    hm_preds.shape[2] * hm_preds.shape[3],
                )
            ),
            dim=2,
        )

        # For each maximum response, convert to pixel location
        loc_preds = torch.zeros((hm_preds.shape[0], hm_preds.shape[1], 2))
        loc_preds[:, :, 1], loc_preds[:, :, 0] = torch.unravel_index(
            idx, hm_preds.shape[2:]
        )

        # Get ground truth landmark locations
        loc_labels = batch["landmarks"]

        # Get prediction error as pixel distance
        l2err = torch.sqrt(torch.sum((loc_preds - loc_labels) ** 2.0, dim=2))

        err_dist[start_i : (start_i + l2err.shape[0])] = l2err
        img_ids[start_i : (start_i + l2err.shape[0])] = batch["id"]
        start_i += l2err.shape[0]

    # Restore training mode
    net.train()

    return err_dist, img_ids, loc_preds

