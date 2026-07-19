import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from coco_dataset import COCODataset


# @title PlotLabelAndPrediction(batch, hm_pred, idx=None, title_string='', nlandmarks=17)
def PlotLabelAndPrediction(batch, hm_pred, idx=None, title_string="", nlandmarks=17):
    """
    PlotLabelAndPrediction(batch,pred,idx=None):
    Plot the input, labels, and predictions for a batch.
    """
    isbatch = isinstance(batch["id"], torch.Tensor)

    if idx is None and isbatch:
        idx = range(len(batch["id"]))

    if isbatch:
        n = len(idx)
    else:
        n = 1
        idx = [
            None,
        ]

    locs_pred = heatmap2landmarks(hm_pred.cpu().numpy())
    colors = get_cmap_colors(nlandmarks)

    for i in range(n):

        plt.subplot(n, 4, 4 * i + 1)
        im = COCODataset.get_image(batch, idx[i])
        plt.imshow(im, cmap="gray")
        locs = COCODataset.get_landmarks(batch, idx[i])
        for k in range(nlandmarks):
            plt.plot(
                locs[k, 0],
                locs[k, 1],
                marker=".",
                color=colors[k],
                markerfacecolor=colors[k],
            )
        if isbatch:
            batchid = batch["id"][i]
        else:
            batchid = batch["id"]
        plt.title(f"{title_string}{batchid}")

        plt.subplot(n, 4, 4 * i + 2)
        plt.imshow(im, cmap="gray")
        locs = COCODataset.get_landmarks(batch, idx[i])
        if isbatch:
            locs_pred_curr = locs_pred[i, ...]
        else:
            locs_pred_curr = locs_pred
        for k in range(nlandmarks):
            plt.plot(
                locs_pred_curr[k, 0],
                locs_pred_curr[k, 1],
                marker=".",
                color=colors[k],
                markerfacecolor=colors[k],
            )
        if i == 0:
            plt.title("pred")

        plt.subplot(n, 4, 4 * i + 3)
        hmim = COCODataset.get_heatmap_image(batch, idx[i])
        plt.imshow(hmim)
        if i == 0:
            plt.title("label")

        plt.subplot(n, 4, 4 * i + 4)
        if isbatch:
            predcurr = hm_pred[idx[i], ...]
        else:
            predcurr = hm_pred
        plt.imshow(heatmap2image(predcurr.cpu().numpy(), colors=colors))
        if i == 0:
            plt.title("pred")


# @title heatmap2image (hm, cmap="jet", colors=None)
def heatmap2image(hm, cmap="jet", colors=None):
    """
    heatmap2image(hm,cmap='jet',colors=None)
    Creates and returns an image visualization from landmark heatmaps. Each
    landmark is colored according to the input cmap/colors.
    Inputs:
      hm: nlandmarks x height x width ndarray, dtype=float in the range 0 to 1.
      hm[p,i,j] is a score indicating how likely it is that the pth landmark
      is at pixel location (i,j).
      cmap: string.
      Name of colormap for defining colors of landmark points. Used only if colors
      is None.
      Default: 'jet'
      colors: list of length nlandmarks.
      colors[p] is an ndarray of size (4,) indicating the color to use for the
      pth landmark. colors is the output of matplotlib's colormap functions.
      Default: None
    Output:
      im: height x width x 3 ndarray
      Image representation of the input heatmap landmarks.
    """
    hm = np.maximum(0.0, np.minimum(1.0, hm))
    im = np.zeros((hm.shape[1], hm.shape[2], 3))
    if colors is None:
        if isinstance(cmap, str):
            cmap = matplotlib.colormaps["jet"]
        colornorm = matplotlib.colors.Normalize(vmin=0, vmax=hm.shape[0])
        colors = cmap(colornorm(np.arange(hm.shape[0])))
    for i in range(hm.shape[0]):
        color = colors[i]
        for c in range(3):
            im[..., c] = im[..., c] + (color[c] * 0.7 + 0.3) * hm[i, ...]
    im = np.minimum(1.0, im)

    return im


# @title Set cmap and colors
def get_cmap_colors(nlandmarks=17):
    cmap = matplotlib.colormaps["jet"]
    colornorm = matplotlib.colors.Normalize(vmin=0, vmax=nlandmarks)
    colors = cmap(colornorm(np.arange(nlandmarks)))

    return colors


def heatmap2landmarks(hms):
    idx = np.argmax(
        hms.reshape(hms.shape[:-2] + (hms.shape[-2] * hms.shape[-1],)), axis=-1
    )
    locs = np.zeros(hms.shape[:-2] + (2,))
    locs[..., 1], locs[..., 0] = np.unravel_index(idx, hms.shape[-2:])
    return locs


def show_error():
    raise NotImplementedError
    # @title Plot the error distribution
    nbins = 25
    bin_edges = np.linspace(0, np.percentile(val_err, 99.0), nbins + 1)
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2.0
    bin_edges[-1] = np.inf
    frac_val = np.zeros((nbins, val_err.shape[1]))
    frac_train = np.zeros((nbins, val_err.shape[1]))
    for i in range(val_err.shape[1]):
        frac_val[:, i], _ = np.histogram(val_err[:, i], bin_edges, density=True)
        frac_train[:, i], _ = np.histogram(train_err[:, i], bin_edges, density=True)

    fig = plt.figure(figsize=(8, 4 * train_dataset.nlandmarks), dpi=100)
    for i in range(train_dataset.nlandmarks):
        if train_dataset.landmarks is None:
            landmark_name = landmark_names[i]
        else:
            landmark_name = landmark_names[train_dataset.landmarks[i]]
        plt.subplot(train_dataset.nlandmarks, 1, i + 1)
        hval = plt.plot(
            bin_centers, frac_val[:, i], ".-", label="Val", color=colors[i, :]
        )
        plt.plot(bin_centers, frac_train[:, i], ":", label="Train", color=colors[i, :])
        plt.legend()
        plt.title(f"{landmark_name} error (px)")
    plt.tight_layout()
    plt.show()


def show_error_2():
    # No idea why this variation exists
    raise NotImplementedError
    nbins = 25
    bin_edges = np.linspace(0, np.percentile(val_err, 99.0), nbins + 1)
    bin_centers = (bin_edges[1:] + bin_edges[:-1]) / 2.0
    bin_edges[-1] = np.inf
    frac_val = np.zeros((nbins, val_err.shape[1]))
    frac_train = np.zeros((nbins, val_err.shape[1]))
    frac_test = np.zeros((nbins, val_err.shape[1]))
    for i in range(val_err.shape[1]):
        frac_val[:, i], _ = np.histogram(val_err[:, i], bin_edges, density=True)
        frac_train[:, i], _ = np.histogram(train_err[:, i], bin_edges, density=True)
        frac_test[:, i], _ = np.histogram(test_err[:, i], bin_edges, density=True)

    fig = plt.figure(figsize=(8, 4 * train_dataset.nlandmarks), dpi=100)
    for i in range(train_dataset.nlandmarks):
        if landmarks is None:
            landmark_name = landmark_names[i]
        else:
            landmark_name = landmark_names[landmarks[i]]
        plt.subplot(train_dataset.nlandmarks, 1, i + 1)
        plt.plot(bin_centers, frac_test[:, i], ".-", label="Test", color=colors[i, :])
        plt.plot(bin_centers, frac_val[:, i], "--", label="Val", color=colors[i, :])
        plt.plot(bin_centers, frac_train[:, i], ":", label="Train", color=colors[i, :])
        plt.legend()
        plt.title(f"{landmark_name} error (px)")
    plt.tight_layout()
    plt.show()


def show_worst_errors():
    raise NotImplementedError
    with torch.no_grad():
        w = net.layer_inc.double_conv[0].weight.cpu().numpy()
    nr = int(np.ceil(np.sqrt(w.shape[0])))
    nc = int(np.ceil(w.shape[0] / nr))
    fig, ax = plt.subplots(nr, nc)
    for i in range(w.shape[0]):
        r, c = np.unravel_index(i, (nr, nc))
        fil = np.transpose(w[i, :, :, :], [1, 2, 0])
        if fil.shape[-1] == 1:
            fil = fil[:, :, 0]
        ax[r][c].imshow(fil)
        plt.axis("off")
    plt.tight_layout()
    plt.show()
