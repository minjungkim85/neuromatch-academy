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

class Checkpoint():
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
     
    def load(self,
            filepath: Path | str,
            device: torch.device | str="cpu"):

        checkpoint = torch.load(filepath, map_location=device)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        # TODO: Handle missing variables (e.g., checkpoint has no optimizer)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.last_epoch = checkpoint['last_epoch']
        self.last_batch = checkpoint['last_batch']
        self.batch_size = checkpoint['batch_size']

        # TODO: Consider additional variables such as loss history
        # loss_history = checkpoint['loss_history']

        return self
    
    def save(self, filepath):
        
        checkpoint = { 
                    'last_epoch' : self.last_epoch,
                    'last_batch' : self.last_batch,
                    'batch_size' : self.batch_size,
                    'model_state_dict': self.model.state_dict(),
                }
        
        if self.optimizer is not None:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
    
        torch.save(checkpoint, filepath)

        return
    
    def load_latest(self,
        savedir: Path | str, 
        device: torch.device | str = "cpu"):

        files = list(Path(savedir).glob("*.pt")) + list(Path(savedir).glob("*.pth"))

        if not files:
            warnings.warn("Did not find any files matching 'epoch_(num)_batch_(num)' naming convention. Setting epoch and batch to 0.")
            last_epoch = 0
            last_batch = 0
            return last_epoch, last_batch

        def parse_file_name(f):
            m = re.search(r"epoch_?(?P<epoch>\d+)_batch_?(?P<batch>\d+)\.pt$", f)
            e = int(m.group("epoch"))
            b = int(m.group("batch"))
            return (e,b)
        
        last_epoch, last_batch = sorted( [parse_file_name(str(f)) for f in files] )[-1]

        fpath = Path(savedir) / f'epoch_{last_epoch}_batch_{last_batch}.pt'
        self.load(filepath=fpath)

        if last_epoch is not self.last_epoch or last_batch is not self.last_batch:
            raise KeyError("File name does not match saved epoch and batch IDs!")
        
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

# def config_optimizer_scheduler(net_params, learning_rate=0.001, weight_decay=1e-8, momentum=0.9):
#     # Gradient descent
#     optimizer = optim.RMSprop(
#         net_params,
#         lr=learning_rate,  # Initial learning rate. Adapts with lr_scheduler.
#         weight_decay=weight_decay,  # Change of learning rate with time.
#         momentum=momentum,
#     )
# 
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=2)
#     return optimizer, scheduler

# def load_checkpoint(filepath: Path | str,
#                     model: UNet, 
#                     optimizer: torch.optim.Optimizer, 
#                     scheduler: torch.optim.lr_scheduler.LRScheduler, 
#                     device: torch.device | str="cpu"):

#     # TODO: Refactor to TrainState class (or Checkpoint class?), 
#     # which can handle missing variables
#     checkpoint = torch.load(filepath, map_location=device)

#     model.load_state_dict(checkpoint['model_state_dict'])
#     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

#     epoch_id = checkpoint['epoch_id']
#     batch_id = checkpoint['batch_id']
#     loss_history = checkpoint['loss_history']

#     return 

# def save_checkpoint(filepath: Path | str,
#                     model: UNet, 
#                     optimizer: torch.optim.Optimizer, 
#                     scheduler: torch.optim.lr_scheduler.LRScheduler,
#                     epoch: int,
#                     batch: int,
#                     loss_history: torch.Tensor):

#     checkpoint = { 
#                     'model_state_dict': model.state_dict(),
#                     'optimizer_state_dict': optimizer.state_dict(),
#                     'scheduler_state_dict': scheduler.state_dict(),
#                     'epoch' : epoch,
#                     'batch' : batch,
#                     'loss_history' : loss_history
#                 }
    
#     torch.save(checkpoint, filepath)
#     return


# def load_latest_checkpoint(
#         savedir: Path | str, 
#         model: UNet, 
#         optimizer: torch.optim.Optimizer, 
#         scheduler: torch.optim.lr_scheduler.LRScheduler, 
#         device: torch.device | str = "cpu"):

#     # TODO: Refactor to TrainState class (or Checkpoint class?), which can handle
#     # absent variables

#     files = list(Path(savedir).glob("*.pt")) + list(Path(savedir).glob("*.pth"))

#     if not files:
#         warnings.warn("Did not find any files matching 'epoch_(num)_batch_(num)' naming convention. Setting epoch and batch to 0.")
#         last_epoch = 0
#         last_batch = 0
#         return last_epoch, last_batch

#     def parse_file_name(f):
#         m = re.search(r"epoch_?(?P<epoch>\d+)_batch_?(?P<batch>\d+)\.pt$", f)
#         e = int(m.group("epoch"))
#         b = int(m.group("batch"))
#         return (e,b)
    
#     last_epoch, last_batch = sorted( [parse_file_name(str(f)) for f in files] )[-1]

#     # TODO: Swap with load_checkpoint()
#     checkpoint = torch.load(Path(savedir) / f'epoch_{last_epoch}_batch_{last_batch}.pt', map_location=device)

#     if last_epoch is not checkpoint['epoch'] or last_batch is not checkpoint['batch']:
#         raise KeyError("File name does not match saved epoch and batch IDs!")

#     model.load_state_dict(checkpoint['model_state_dict'])
#     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
#     loss_history = checkpoint['loss_history']

#     print(f"Loaded checkpoint at epoch {last_epoch}, batch {last_batch}.")

#     return last_epoch, last_batch


def train(
    checkpoint: Checkpoint,
    train_dataloader: DataLoader,
    valid_dataloader: DataLoader,
    stop_epoch: int = 10,
    device: str | torch.device = "cpu",
    savedir: str | Path = ".",
):
    """https://github.com/milesial/Pytorch-UNet/blob/master/train.py"""

    # Set up variables
    model = checkpoint.model
    optimizer = checkpoint.optimizer
    scheduler = checkpoint.scheduler

    if checkpoint.batch_size == 0:
        checkpoint.batch_size = len(train_dataloader)

    start_batch = checkpoint.last_batch
    batch_size = checkpoint.batch_size

    start_epoch = checkpoint.last_epoch
    stop_epoch = stop_epoch



    # Dataset size
    n_total = len(train_dataloader.dataset)  # type: ignore[arg-type]

    # Binary cross entropy loss with sigmoid activation.
    # https://github.com/milesial/Pytorch-UNet
    criterion = nn.BCEWithLogitsLoss()

    # Store loss per epoch
    # loss_history = torch.nan * torch.ones(stop_epoch) # TODO

    # Loop through entire training data set nepochs times
    for epoch_id in range(start_epoch, stop_epoch + 1):

        model.train()  # Engage training mode
        epoch_loss = 0

        pbar = tqdm(total=n_total, 
                    desc=f"Epoch {epoch_id+1}/{stop_epoch}", 
                    unit="img")  # type: ignore

        # loop through each batch in the training data
        for batch_id, batch in enumerate(train_dataloader):
            if epoch_id == start_epoch and batch_id < start_batch:
                continue  # skip already-processed batches this epoch

            # compute the loss
            imgs = batch["image"].to(
                device=device, dtype=torch.float32
            )
            hm_labels = batch["heatmaps"].to(
                device=device, dtype=torch.float32
            )

            # gradient descent
            optimizer.zero_grad()
            hm_preds = model(imgs)
            loss = criterion(hm_preds, hm_labels)  # compute loss
            epoch_loss += loss.item()
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), 0.1)
            optimizer.step()

            # Update progress
            pbar.set_postfix( 
                loss=f"{loss.item():.4f}",
                avg_loss=f"{epoch_loss / (batch_id+1):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                batch=f"{batch_id}"
                )
            
            pbar.update(imgs.shape[0])
            checkpoint.last_batch = batch_id+1 # TODO: Fix start/stop logic

        # Validation
        val_err, _, _, _ = eval(net=model, loader=valid_dataloader, device=device)
        scheduler.step(val_err)
    
        # loss_history[epoch_id-1] = epoch_loss

        # Save checkpoint
        fpath = Path(savedir) / f"epoch_{epoch_id+1}_batch_{batch_id+1}.pt"
        print(f'Saving checkpoint to {fpath}')

        checkpoint.last_epoch = epoch_id+1
        checkpoint.save(filepath=fpath)

    return 


def eval(
        net: UNet,
        loader: DataLoader, 
        device: torch.device | str = "cpu"):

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

    err_dist_mean = torch.mean(err_dist)

    # Restore training mode
    net.train()

    return err_dist_mean, err_dist, img_ids, loc_preds



# def train1(
#     net: UNet,
#     train_dataloader: DataLoader,
#     valid_dataloader: DataLoader,
#     optimizer: torch.optim.Optimizer,
#     scheduler: torch.optim.lr_scheduler.LRScheduler,
#     device: str | torch.device = "cpu",
#     savedir: str | Path = ".",
#     start_epoch: int = 1,
#     stop_epoch: int = 10,
# ):
#     """https://github.com/milesial/Pytorch-UNet/blob/master/train.py"""

#     # Dataset size
#     n_total = len(train_dataloader.dataset)  # type: ignore[arg-type]

#     # Binary cross entropy loss with sigmoid activation.
#     # https://github.com/milesial/Pytorch-UNet
#     criterion = nn.BCEWithLogitsLoss()

#     # Store loss per epoch
#     loss_history = torch.nan * torch.ones(stop_epoch)

#     # Loop through entire training data set nepochs times
#     try:
#         for epoch_id in range(start_epoch, stop_epoch + 1):
#             # epoch_id in [1, stop_epoch]

#             net.train()  # Engage training mode
#             epoch_loss = 0

#             pbar = tqdm(total=n_total, 
#                         desc=f"Epoch {epoch_id}/{stop_epoch}", 
#                         unit="img", 
#                         unit_scale=train_dataloader.batch_size)  # type: ignore

#             # loop through each batch in the training data
#             for batch_id, batch in enumerate(train_dataloader):
#                 batch_id = batch_id+1 # batch_id in [1, last_batch]

#                 # compute the loss
#                 imgs = batch["image"].to(
#                     device=device, dtype=torch.float32
#                 )
#                 hm_labels = batch["heatmaps"].to(
#                     device=device, dtype=torch.float32
#                 )

#                 # gradient descent
#                 optimizer.zero_grad()
#                 hm_preds = net(imgs)
#                 loss = criterion(hm_preds, hm_labels)  # compute loss
#                 epoch_loss += loss.item()
#                 loss.backward()
#                 nn.utils.clip_grad_value_(net.parameters(), 0.1)
#                 optimizer.step()

#                 pbar.set_postfix( 
#                     loss=f"{loss.item():.4f}",
#                     avg_loss=f"{epoch_loss / (batch_id + 1):.4f}",
#                     lr=f"{optimizer.param_groups[0]['lr']:.2e}",
#                     )
                
#                 pbar.update(imgs.shape[0])

#             # Validation
#             val_err, _, _, _ = eval1(net=net, loader=valid_dataloader, device=device)
#             scheduler.step(val_err)
        
#             loss_history[epoch_id-1] = epoch_loss

#             # Save checkpoint
#             fpath = Path(savedir) / f"epoch_{epoch_id}_batch_{batch_id}.pt"
#             print(f'Saving checkpoint to {fpath}')
#             save_checkpoint(
#                 filepath=fpath,
#                 model=net,
#                 optimizer=optimizer,
#                 scheduler=scheduler,
#                 epoch=epoch_id,
#                 batch=batch_id,
#                 loss_history=loss_history
#             )
#     finally: 
#         save_checkpoint(
#             filepath=Path(savedir) / f"epoch_{epoch_id}_batch_{batch_id}.pt",
#             model=net,
#             optimizer=optimizer,
#             scheduler=scheduler,
#             epoch=epoch_id,
#             batch=batch_id,
#             loss_history=loss_history
#         )
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#         elif torch.backends.mps.is_available():
#             torch.mps.empty_cache()

#     return loss_history

# def eval1(net: UNet, loader: DataLoader, device: torch.device | str = "cpu"):

#     # Engage evaluation mode
#     net.eval()

#     ninput = len(loader.dataset)  # type: ignore[arg-type]
#     nlandmarks = loader.dataset.dataset.nlandmarks  # type: ignore[arg-type]
#     err_dist = torch.nan * torch.ones(ninput, nlandmarks)
#     img_ids = torch.nan * torch.ones(ninput)
#     start_i = 0

#     for batch in loader:

#         # For each image, for each feature, get heatmap of predictions
#         with torch.no_grad():
#             hm_preds = torch.sigmoid(net(batch["image"].to(device)))

#         # For each image, for each feature, get location of maximum response
#         idx = torch.argmax(
#             hm_preds.reshape(
#                 (
#                     hm_preds.shape[0],  # ninput
#                     hm_preds.shape[1],  # nlandmarks
#                     hm_preds.shape[2] * hm_preds.shape[3],
#                 )
#             ),
#             dim=2,
#         )

#         # For each maximum response, convert to pixel location
#         loc_preds = torch.zeros((hm_preds.shape[0], hm_preds.shape[1], 2))
#         loc_preds[:, :, 1], loc_preds[:, :, 0] = torch.unravel_index(
#             idx, hm_preds.shape[2:]
#         )

#         # Get ground truth landmark locations
#         loc_labels = batch["landmarks"]

#         # Get prediction error as pixel distance
#         l2err = torch.sqrt(torch.sum((loc_preds - loc_labels) ** 2.0, dim=2))

#         err_dist[start_i : (start_i + l2err.shape[0])] = l2err
#         img_ids[start_i : (start_i + l2err.shape[0])] = batch["id"]
#         start_i += l2err.shape[0]

#     err_dist_mean = torch.mean(err_dist)

#     # Restore training mode
#     net.train()

#     return err_dist_mean, err_dist, img_ids, loc_preds

