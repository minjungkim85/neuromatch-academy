import os
import torch
import json
import numpy as np
import cv2
import visutils
from torchvision import tv_tensors


# @title COCODataset (torch.utils.data.Dataset)
# define a dataset class to load the data
class COCODataset(torch.utils.data.Dataset):
    """
    COCODataset
    Torch Dataset based on the COCO keypoint file format.
    """

    def __init__(
        self,
        annfile,
        datadir=None,
        label_sigma=3.0,
        transform=None,
        landmarks=None,
        mask_extent=None,
    ):
        """
        Constructor
        This must be defined in every Torch Dataset and can take any inputs you
        want it to.
        Inputs:
          annfile: string
          Path to json file containing annotations.
          datadir: string
          Path to directory containing images. If None, images are assumed to be in
          the working directory.
          Default: None
          label_sigma: scalar float
          Standard deviation in pixels of Gaussian to be used to make the landmark
          heatmap.
          Default: 3.
          transform: None
          Not used currently
          landmarks: ndarray (or list, something used for indexing into ndarray)
          Indices of landmarks available to use in this dataset. Reducing the
          landmarks used can make training faster and require less memory, and is
          useful for testing code. If None, all landmarks are used.
          Default: None
        """

        # read in the annotations from the json file
        with open(annfile) as f:
            self.ann = json.load(f)
        # where the images are
        self.datadir = datadir

        # landmarks to use
        self.nlandmarks_all = self.ann["annotations"][0]["num_keypoints"]
        if landmarks is None:
            self.nlandmarks = self.nlandmarks_all
        else:
            self.nlandmarks = len(landmarks)
        self.landmarks = landmarks

        # for data augmentation/rescaling
        self.transform = transform

        # occluding with a mask
        self.mask_extent = mask_extent

        # output will be heatmap images, one per landmark, with Gaussian values
        # around the landmark location -- precompute some stuff for that
        self.label_filter = None
        self.label_filter_r = 1
        self.label_filter_d = 3
        self.label_sigma = label_sigma
        self.init_label_filter()

    def __len__(self):
        """
        Overloaded len function.
        This must be defined in every Torch Dataset and must take only self
        as input.
        Returns the number of examples in the dataset.
        """
        return len(self.ann["images"])

    def __getitem__(self, item):
        """
        Overloaded getitem function.
        This must be defined in every Torch Dataset and must take only self
        and item as input. It returns example number item.
        item: scalar integer.
        The output example is a dict with the following fields:
        image: torch float32 tensor of size ncolors x height x width
        landmarks: nlandmarks x 2 float ndarray
        heatmaps: torch float32 tensor of size nlandmarks x height x width
        id: scalar integer, contains item
        """

        # read in the image for training example item
        # and convert to a torch tensor
        filename = self.ann["images"][item]["file_name"]
        if self.datadir is not None:
            filename = os.path.join(self.datadir, filename)
        assert os.path.exists(filename)
        im = torch.from_numpy(cv2.imread(filename, cv2.IMREAD_UNCHANGED))

        # convert to float32 in the range 0. to 1.
        if im.dtype == float:
            pass
        elif im.dtype == torch.uint8:
            im = im.float() / 255.0
        elif im.dtype == torch.uint16:
            im = im.float() / 65535.0
        else:
            print("Cannot handle im type " + str(im.dtype))
            raise TypeError

        if self.mask_extent is not None:
            im = self.add_mask(im, self.mask_extent)

        imsz = im.shape
        # convert to a tensor of size ncolors x h x w
        if im.dim() == 3:
            im = torch.transpose(im, [2, 0, 1])  # now 3 x h x w
        else:
            im = torch.unsqueeze(im, 0)  # now 1 x h x w

        # landmark locations
        locs = np.reshape(
            self.ann["annotations"][item]["keypoints"], [self.nlandmarks_all, 3]
        )
        locs = locs[:, :2]

        # Random transformations
        if self.transform is not None:
            # Written with Claude
            im = tv_tensors.Image(im)
            boxes = np.concatenate([locs, locs], axis=1)  # nlandmarks x 4, [x, y, x, y]
            kps_as_boxes = tv_tensors.BoundingBoxes(
                torch.from_numpy(boxes.astype(np.float32)),
                format="XYXY",
                canvas_size=im.shape[-2:],
            ) # type: ignore
            im, kps_as_boxes = self.transform(im, kps_as_boxes)
            im = torch.as_tensor(im)
            locs = kps_as_boxes.numpy()[:, :2]  # x, y back out


        # create heatmap target prediction
        heatmaps = self.make_heatmap_target(locs, imsz)

        # return a dict with the following fields:
        # image: torch float32 tensor of size ncolors x height x width
        # landmarks: nlandmarks x 2 float ndarray
        # heatmaps: torch float32 tensor of size nlandmarks x height x width
        # id: scalar integer, contains item
        features = {
            "image": im,
            "landmarks": locs.astype(np.float32),
            "heatmaps": heatmaps,
            "id": item,
        }

        return features

    def add_mask(self, im, extent=[0, 0, 100, 100]):
        im[..., extent[0] : extent[2], extent[1] : extent[3]] = 0
        return im

    def add_noise(self, im, std=0.05):
        """
        add_noise(self,im,std=0.05)
        Helper function
        Adds Gaussian noise to a normalized (0-1 range) image tensor, for data
        augmentation. Does not affect landmark locations.
        Inputs:
          im: torch tensor, image normalized to range 0. to 1.
          std: scalar float. Standard deviation of the Gaussian noise to add.
          Default: 0.05
        Returns:
          im: torch tensor, same size as input, with noise added and clamped to
          the range 0. to 1.
        """
        # *** TODO ***
        noise = torch.randn_like(im) * std
        return torch.clamp(im + noise, 0.0, 1.0)

    def init_label_filter(self):
        """
        init_label_filter(self)
        Helper function
        Create a Gaussian filter for the heatmap target output
        """
        # radius of the filter
        self.label_filter_r = max(int(round(3 * self.label_sigma)), 1)
        # diameter of the filter
        self.label_filter_d = 2 * self.label_filter_r + 1

        # allocate
        self.label_filter = np.zeros([self.label_filter_d, self.label_filter_d])
        # set the middle pixel to 1.
        self.label_filter[self.label_filter_r, self.label_filter_r] = 1.0
        # blur with a Gaussian
        self.label_filter = cv2.GaussianBlur(
            self.label_filter,
            (self.label_filter_d, self.label_filter_d),
            self.label_sigma,
        )
        # normalize
        self.label_filter = self.label_filter / np.max(self.label_filter)
        # convert to torch tensor
        self.label_filter = torch.from_numpy(self.label_filter)

    def make_heatmap_target(self, locs, imsz):
        """
        make_heatmap_target(self,locs,imsz):
        Helper function
        Creates the heatmap tensor of size imsz corresponding to landmark locations locs
        Inputs:
          locs: nlandmarks x 2 ndarray
          Locations of landmarks
          imsz: image shape
        Returns:
          target: torch tensor of size nlandmarks x imsz[0] x imsz[1]
          Heatmaps corresponding to locs
        """
        # allocate the tensor
        target = torch.zeros((locs.shape[0], imsz[0], imsz[1]), dtype=torch.float32)
        # loop through landmarks
        for i in range(locs.shape[0]):
            # location of this landmark to the nearest pixel
            x = int(np.round(locs[i, 0]))  # losing sub-pixel accuracy
            y = int(np.round(locs[i, 1]))
            # edges of the Gaussian filter to place, minding border of image
            x0 = np.maximum(0, x - self.label_filter_r)
            x1 = np.minimum(imsz[1] - 1, x + self.label_filter_r)
            y0 = np.maximum(0, y - self.label_filter_r)
            y1 = np.minimum(imsz[0] - 1, y + self.label_filter_r)
            # crop filter if it goes outside of the image
            fil_x0 = self.label_filter_r - (x - x0)
            fil_x1 = self.label_filter_d - (self.label_filter_r - (x1 - x))
            fil_y0 = self.label_filter_r - (y - y0)
            fil_y1 = self.label_filter_d - (self.label_filter_r - (y1 - y))
            # copy the filter to the relevant part of the heatmap image
            target[i, y0 : y1 + 1, x0 : x1 + 1] = self.label_filter[
                fil_y0 : fil_y1 + 1, fil_x0 : fil_x1 + 1
            ]

        return target

    @staticmethod
    def get_image(d, i=None):
        """
        static function, used for visualization
        COCODataset.get_image(d,i=None)
        Returns an image usable with plt.imshow()
        Inputs:
          d: if i is None, item from a COCODataset.
          if i is a scalar, batch of examples from a COCO Dataset returned
          by a DataLoader.
          i: Index of example into the batch d, or None if d is a single example
        Returns the ith image from the patch as an ndarray plottable with
        plt.imshow()
        """
        if i is None:
            im = np.squeeze(np.transpose(d["image"].numpy(), (1, 2, 0)), axis=2)
        else:
            im = np.squeeze(np.transpose(d["image"][i, ...].numpy(), (1, 2, 0)), axis=2)
        return im

    @staticmethod
    def get_landmarks(d, i=None):
        """
        static helper function
        COCODataset.get_landmarks(d,i=None)
        Returns a nlandmarks x 2 ndarray indicating landmark locations.
        Inputs:
          d: if i is None, item from a COCODataset.
          if i is a scalar, batch of examples from a COCO Dataset returned
          by a DataLoader.
          i: Index of example into the batch d, or None if d is a single example
        """
        if i is None:
            locs = d["landmarks"]
        else:
            locs = d["landmarks"][i]
        return locs

    @staticmethod
    def get_heatmap_image(d, i, cmap="jet", colors=None):
        """
        static function, used for visualization
        COCODataset.get_heatmap_image(d,i=None)
        Returns an image visualization of heatmaps usable with plt.imshow()
        Inputs:
          d: if i is None, item from a COCODataset.
          if i is a scalar, batch of examples from a COCO Dataset returned
          by a DataLoader.
          i: Index of example into the batch d, or None if d is a single example
          Returns the ith heatmap from the patch as an ndarray plottable with
          plt.imshow()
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
        if i is None:
            hm = d["heatmaps"]
        else:
            hm = d["heatmaps"][i, ...]
        hm = hm.numpy()
        im = visutils.heatmap2image(hm, cmap=cmap, colors=colors)

        return im
