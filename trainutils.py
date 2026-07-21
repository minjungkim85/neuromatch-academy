import pdb
import os
import numpy as np

import re
import glob
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, random_split

from tqdm.auto import tqdm  # auto-selects notebook widget if available
from unet import UNet

from time import time


class Checkpoint:
    """
    Helper class for saving and loading checkpoints.
    """

    def __init__(
        self,
        model: UNet,
        optimizer: torch.optim.Optimizer | None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        last_epoch: int = 0,
        last_batch: int = 0,
        batch_size: int = 0,
    ):

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.last_epoch = last_epoch
        self.last_batch = last_batch
        self.batch_size = batch_size

        return

    def load(self, filepath: Path | str, device: torch.device | str = "cpu"):

        checkpoint = torch.load(filepath, map_location=device)

        self.model.load_state_dict(checkpoint["model_state_dict"])

        # TODO: Handle missing variables (e.g., checkpoint has no optimizer)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.last_epoch = checkpoint["last_epoch"]
        self.last_batch = checkpoint["last_batch"]
        self.batch_size = checkpoint["batch_size"]

        # TODO: Consider additional variables such as loss history
        # loss_history = checkpoint['loss_history']

        return self

    def save(self, filepath):

        checkpoint = {
            "last_epoch": self.last_epoch,
            "last_batch": self.last_batch,
            "batch_size": self.batch_size,
            "model_state_dict": self.model.state_dict(),
        }

        if self.optimizer is not None:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, filepath)

        return

    def load_latest(self, savedir: Path | str, device: torch.device | str = "cpu"):

        files = list(Path(savedir).glob("*.pt")) + list(Path(savedir).glob("*.pth"))

        if not files:
            warnings.warn(
                "Did not find any files matching 'epoch_(num)_batch_(num)' naming convention. Setting epoch and batch to 0."
            )
            last_epoch = 0
            last_batch = 0
            return last_epoch, last_batch

        def parse_file_name(f):
            m = re.search(r"epoch_?(?P<epoch>\d+)_batch_?(?P<batch>\d+)\.pt$", f)
            e = int(m.group("epoch"))
            b = int(m.group("batch"))
            return (e, b)

        last_epoch, last_batch = sorted([parse_file_name(str(f)) for f in files])[-1]

        fpath = Path(savedir) / f"epoch_{last_epoch}_batch_{last_batch}.pt"
        self.load(filepath=fpath)

        if last_epoch != self.last_epoch or last_batch != self.last_batch:
            raise KeyError(f"""File name does not match saved epoch and batch IDs! Saved epoch: {self.last_epoch}. Saved batch: {self.last_batch}""")

        print(f"Loaded checkpoint at epoch {last_epoch}, batch {last_batch}.")

        return


def set_seed(seed=None, in_colab=False):
    if seed is None:
        seed = int(time())

    np.random.seed(seed)
    torch.manual_seed(seed)
    if in_colab:
        torch.cuda.manual_seed_all(seed)

    return seed


# def train1(net, train_dataset, train_dataloader, valid_dataloader, device, loadepoch=0):
#     # train the network
#     # following https://github.com/milesial/Pytorch-UNet/blob/master/train.py

#     # parameters related to training the network
#     batchsize = 2  # number of images per batch -- amount of required memory
#     # for training will increase linearly in batchsize
#     nepochs = 1  # number of times to cycle through all the data during training
#     learning_rate = 0.001  # initial learning rate
#     weight_decay = 1e-8  # how learning rate decays over time
#     momentum = 0.9  # how much to use previous gradient direction
#     nepochs_per_save = 1  # how often to save the network
#     val_frac = 0.1  # what fraction of data to use for validation

#     n_train = len(train_dataset)
#     # split into train and validation datasets
#     # n_val = int(len(train_dataset) * val_frac)
#     # n_train = len(train_dataset) - n_val
#     # train, val = torch.utils.data.random_split(train_dataset, [n_train, n_val])
#     # train_dataloader = torch.utils.data.DataLoader(train,
#     #                                             batch_size=batchsize,
#     #                                             shuffle=True)
#     # valid_dataloader = torch.utils.data.DataLoader(val,
#     #                                             batch_size=batchsize,
#     #                                             shuffle=False)

#     # gradient descent flavor
#     optimizer = optim.RMSprop(
#         net.parameters(), lr=learning_rate, weight_decay=weight_decay, momentum=momentum
#     )
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "max", patience=2)

#     # Following https://github.com/milesial/Pytorch-UNet
#     # Use binary cross entropy loss combined with sigmoid output activation function.
#     # We combine here for numerical improvements
#     criterion = nn.BCEWithLogitsLoss()

#     # store loss per epoch
#     epoch_losses = np.zeros(nepochs)
#     epoch_losses[:] = np.nan

#     # when we last saved the network
#     saveepoch = None

#     # how many gradient descent updates we have made
#     iters = loadepoch * len(train_dataloader)

#     # loop through entire training data set nepochs times
#     for epoch in range(loadepoch, nepochs):
#         net.train()  # put in train mode (affects batchnorm)
#         epoch_loss = 0
#         with tqdm(
#             total=n_train, desc=f"Training epoch {epoch + 1}/{nepochs}", unit="img"
#         ) as pbar:

#             # loop through each batch in the training data
#             for batch in train_dataloader:
#                 # compute the loss
#                 imgs = batch["image"]
#                 imgs = imgs.to(device=device, dtype=torch.float32)  # transfer to GPU
#                 hm_labels = batch["heatmaps"]
#                 hm_labels = hm_labels.to(
#                     device=device, dtype=torch.float32
#                 )  # transfer to GPU
#                 hm_preds = net(imgs)  # evaluate network on batch
#                 loss = criterion(hm_preds, hm_labels)  # compute loss
#                 epoch_loss += loss.item()

#                 pbar.set_postfix(
#                     loss_batch=f"{loss.item():.4f}",
#                     loss_epoch=f"{epoch_loss:.4f}",
#                     lr=f"{optimizer.param_groups[0]['lr']:.4e}",
#                 )

#                 # gradient descent
#                 optimizer.zero_grad()
#                 loss.backward()
#                 nn.utils.clip_grad_value_(net.parameters(), 0.1)
#                 optimizer.step()
#                 iters += 1

#                 pbar.update(imgs.shape[0])
#         print(f"loss (epoch) = {epoch_loss}")
#         epoch_losses[epoch] = epoch_loss

#         # Validation
#         print("Running validation...", sep="")
#         val_err_mean, _, _, _ = eval_net(net=net, loader=valid_dataloader, device=device)
#         scheduler.step(val_err_mean)
#         print(f"Mean validation error: {val_err_mean}. Updated scheduler.")

#     torch.save(net.state_dict(), "train1.pt")


def train(
    checkpoint: Checkpoint,
    train_dataloader: DataLoader,
    valid_dataloader: DataLoader,
    stop_epoch: int | None = None,
    n_addl_epochs: int | None = None,
    device: str | torch.device = "cpu",
    savedir: str | Path = ".",
    use_scheduler=True
):
    """https://github.com/milesial/Pytorch-UNet/blob/master/train.py"""

    # Set up variables
    model = checkpoint.model
    optimizer = checkpoint.optimizer
    scheduler = checkpoint.scheduler

    start_batch = checkpoint.last_batch

    if not ((stop_epoch is None) ^ (n_addl_epochs is None)):
        raise ValueError("Please only specify one of stop_epoch or n_addl_epochs.")

    start_epoch = checkpoint.last_epoch
    if stop_epoch is not None:
        pass
    else:
        stop_epoch = start_epoch + n_addl_epochs  # type: ignore

    # Binary cross entropy loss with sigmoid activation.
    # https://github.com/milesial/Pytorch-UNet
    criterion = nn.BCEWithLogitsLoss()

    # Store loss per epoch
    # loss_history = torch.nan * torch.ones(stop_epoch) # TODO Save to checkpoint

    completed = False
    try:
        # Loop through entire training data set nepochs times
        for epoch_id in range(start_epoch, stop_epoch):

            model.train()  # Engage training mode
            epoch_loss = 0

            pbar = tqdm(
                total=len(train_dataloader), desc=f"Epoch {epoch_id+1}/{stop_epoch}", position=0
            )  # type: ignore

            # loop through each batch in the training data
            for batch_id, batch in enumerate(train_dataloader):
                if epoch_id == start_epoch and batch_id < start_batch:
                    pbar.update(1)
                    continue  # skip already-processed batches this epoch

                # gradient descent
                optimizer.zero_grad()
                hm_preds = model(batch["image"].to(device))
                loss = criterion(hm_preds, batch["heatmaps"].to(device))
                loss.backward()
                nn.utils.clip_grad_value_(model.parameters(), 0.1)
                optimizer.step()

                # Update progress
                epoch_loss += loss.item()
                pbar.set_postfix(
                    loss_batch=f"{loss.item():.4f}",
                    loss_epoch=f"{epoch_loss:.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.4e}",
                )

                pbar.update()  # Increment by one batch

                checkpoint.last_batch = batch_id + 1  # TODO: Fix start/stop logic

            pbar.close()

            # Validation and scheduler update
            mean_val_err, _, _, _ = eval_net(net=model, loader=valid_dataloader, device=device, tqdm_desc="Validation")
            if use_scheduler:
                scheduler.step(mean_val_err)

            # TODO
            # loss_history[epoch_id-1] = epoch_loss
            # lr_history

            # Save checkpoint
            checkpoint.last_epoch = epoch_id + 1
            fpath = Path(savedir) / f"epoch_{epoch_id+1}_batch_{batch_id+1}.pt"
            print(f"Saving checkpoint to {fpath}.")
            checkpoint.save(filepath=fpath)

        completed = True

    except KeyboardInterrupt:
        print(f"Training interrupted at {epoch_id+1}.")
        raise

    finally:
        if not completed:
            checkpoint.last_batch = batch_id + 1
            checkpoint.last_epoch = epoch_id + 1
            fpath = Path(savedir) / f"epoch_{epoch_id+1}_batch_{batch_id+1}.pt"
            print(f"Saving checkpoint to {fpath}.")
            checkpoint.save(filepath=fpath)

            pbar.close()

    return


# Evaluate the training and validation error
# def eval_net(net, loader, device):
#     net.eval()
#     n_val = len(loader) * loader.batch_size
#     errs = None
#     count = 0

#     pbar = tqdm(loader, desc="Validation", total=len(loader), position=1)
#     for batch in loader:

#         with torch.no_grad():
#             hm_preds = torch.sigmoid(net(batch["image"].to(device))).cpu().numpy()

#         idx = np.argmax(
#             hm_preds.reshape(
#                 (
#                     hm_preds.shape[0],
#                     hm_preds.shape[1],
#                     hm_preds.shape[2] * hm_preds.shape[3],
#                 )
#             ),
#             axis=2,
#         )
#         loc_preds = np.zeros((hm_preds.shape[0], hm_preds.shape[1], 2))
#         loc_preds[:, :, 1], loc_preds[:, :, 0] = np.unravel_index(
#             idx, hm_preds.shape[2:]
#         )
#         loc_labels = batch["landmarks"].numpy()
#         l2err = np.sqrt(np.sum((loc_preds - loc_labels) ** 2.0, axis=2))
#         idscurr = batch["id"].numpy()

#         if errs is None:
#             errs = np.zeros((n_val, l2err.shape[1]))
#             errs[:] = np.nan
#             ids = np.zeros(n_val, dtype=int)

#         errs[count : (count + l2err.shape[0]), :] = l2err
#         ids[count : (count + l2err.shape[0])] = idscurr
#         count += l2err.shape[0]

#         pbar.set_postfix(
#             l2err_mean=f"{np.nanmean(errs):.4f}"
#         )
#         pbar.update()
#     pbar.close()

#     errs = errs[:count, :]
#     ids = ids[:count]

#     net.train()

#     return errs, ids


def eval_net(
        net: UNet,
        loader: DataLoader,
        device: torch.device | str = "cpu",
        tqdm_desc: str = "Validation"):

    # Engage evaluation mode
    net.eval()

    ninput = len(loader.dataset)  # type: ignore[arg-type]
    if hasattr(loader.dataset,'nlandmarks'):
        nlandmarks = loader.dataset.nlandmarks # type: ignore[arg-type]
    else:
        nlandmarks = loader.dataset.dataset.nlandmarks  # type: ignore[arg-type]
    err_dist = torch.nan * torch.ones(ninput, nlandmarks, device=device)
    img_ids = torch.nan * torch.ones(ninput, device=device)
    start_i = 0

    pbar = tqdm(loader, desc=tqdm_desc, total=len(loader), position=1)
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
        # *** IMPORTANT *** 
        # In the original code, was written with numpy.
        # A direct translation to torch is not possible due to
        # a data type issue with torch.unravel_index().
        # Below code is the debugged version by Claude,
        # which I include here for future records.
        H, W = hm_preds.shape[2], hm_preds.shape[3]
        rows = torch.div(idx, W, rounding_mode='floor')
        cols = idx % W

        loc_preds = torch.zeros((hm_preds.shape[0], hm_preds.shape[1], 2), dtype=torch.float32, device=device)
        loc_preds[:, :, 1] = rows.float()
        loc_preds[:, :, 0] = cols.float()

        # Get ground truth landmark locations
        loc_labels = batch["landmarks"].to(device)

        # Get prediction error as pixel distance
        l2err = torch.sqrt(torch.sum((loc_preds - loc_labels) ** 2.0, dim=2))

        err_dist[start_i : (start_i + l2err.shape[0])] = l2err
        img_ids[start_i : (start_i + l2err.shape[0])] = batch["id"]
        start_i += l2err.shape[0]

        pbar.set_postfix(
            l2err_mean=f"{torch.nanmean(err_dist):.4f}"
        )
        pbar.update()

    pbar.close()
    err_dist_mean = torch.mean(err_dist)

    # Restore training mode
    net.train()

    return err_dist_mean, err_dist, img_ids, loc_preds
