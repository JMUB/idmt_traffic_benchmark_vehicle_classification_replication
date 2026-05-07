# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset
from skimage import transform

pd.set_option('future.no_silent_downcasting', True)


def mean_and_std_per_spectrogram_bin(dataloader, device='cpu', array_key='spectrogram'):
    """
    Compute the mean and the standard deviation of a set of spectrograms.

    Assumes that batch is of shape (B, C, H, W), where B is the batch size,
    C=1 is the number of channels, H is the height of the tensor (i.e., the time axis),
    and W is the width of the tensor (i.e., the frequency bins).


    Args:
        dataloader (torch.utils.data.dataloader.DataLoader): Dataset loader.
        device (str): Device to run the computations. Defaults to 'cpu'.
        array_key (str, optional): DESCRIPTION. Defaults to 'spectrogram'.

    Returns:
        mean (numpy.ndarray): dataset mean of each frequency bin.
        std (numpy.ndarray): dataset standard deviation of each frequency bin.

    """

    # Initialize mean and std
    mean = torch.zeros(1).to(device)
    std = torch.zeros(1).to(device)

    # Count total number of samples
    total_samples = 0

    # Compute mean and std
    for batch in dataloader:
        # Assuming batch is of shape (B, C, H, W)
        # For 2D arrays, C=1 (single channel)

        # to get the mean per frequency bin:
        batch_mean = batch[array_key].to(device).mean(
            dim=[0, 3])  # Mean over batch, width

        # Use unbiased=False for population std, unbiased=True for sample std
        batch_std = batch[array_key].to(device).std(dim=[0, 3], unbiased=True)

        batch_size = batch[array_key].to(device).size(0)

        # Update running mean and std
        total_samples += batch_size
        mean = (mean * (total_samples - batch_size) +
                batch_mean * batch_size) / total_samples

        # For std: use the formula for running variance
        # var = (n1 * var1 + n2 * var2 + n1 * (mean1 - mean)^2 + n2 * (mean2 - mean)^2) / (n1 + n2)
        # But simpler: compute running variance first, then take sqrt
        if total_samples == batch_size:
            var = batch_std.pow(2)
        else:
            var = (total_samples - batch_size) * (std.pow(2)) + \
                batch_size * (batch_std.pow(2)) + \
                  (total_samples - batch_size) * batch_size * \
                (batch_mean - mean).pow(2) / total_samples
            var = var / total_samples
            std = var.sqrt()

    if mean.is_cuda:
        mean = mean.cpu().numpy()
        std = std.cpu().numpy()
    else:
        mean = mean.numpy()
        std = std.numpy()

    return mean, std


class ToTensor(object):
    """
    Convert ndarrays in sample to Tensors. The Tensor shape is set to the 
    format required by the neural networks: channels x height x width
    """

    def __call__(self, sample):
        spectrogram, vehicle = sample['spectrogram'], sample['vehicle']

        # the neural network expectes the following shape:
        # channels x height x width
        spectrogram = spectrogram.reshape(1, spectrogram.shape[0],
                                          spectrogram.shape[1])

        return {'spectrogram': torch.from_numpy(spectrogram),
                'vehicle': torch.tensor(vehicle)}


class StandardizeOverFrequencyBins(object):
    """
    Standardize Mel-spectrograms to zero mean and unit variance.
    """

    def __init__(self, bins_mean, bins_std):
        if isinstance(bins_mean, (np.ndarray, list)):
            self.bins_mean = torch.tensor(bins_mean, dtype=torch.float32)
            self.bins_std = torch.tensor(bins_std, dtype=torch.float32)

    def __call__(self, sample):
        spectrogram, vehicle = sample['spectrogram'], sample['vehicle']

        channels, h, w = spectrogram.shape

        if spectrogram.is_cuda:
            device = 'cuda'
        else:
            device = 'cpu'

        standardized = (spectrogram-self.bins_mean.to(device).view(1,
                        h, 1))/self.bins_std.to(device).view(1, h, 1)

        return {'spectrogram': standardized, 'vehicle': vehicle}


class ResizeSpectrogram(object):
    """
    Resize the spectrogram in a sample to a given size.
    This is necessary to comply with the minimum dimensions expected by the 
    neural networks.
    """

    def __init__(self, output_size, min_heigth=224, min_width=224):
        assert isinstance(output_size, (int, tuple))
        self.output_size = output_size
        self.min_h = min_heigth
        self.min_w = min_width

    def __call__(self, sample):
        spectrogram, vehicle = sample['spectrogram'], sample['vehicle']

        # convert to array if needed
        if isinstance(spectrogram, torch.Tensor):
            if spectrogram.is_cuda:
                spectrogram = spectrogram.cpu().numpy()
                device = 'cuda'
            else:
                spectrogram = spectrogram.numpy()
                device = 'cpu'

        channels, h, w = spectrogram.shape

        if isinstance(self.output_size, int):
            if h < self.min_h:
                new_h = self.output_size
            else:
                new_h = h

            if w < self.min_w:
                new_w = self.output_size
            else:
                new_h = w

        else:
            new_h, new_w = self.output_size

            if new_h <= self.min_h:
                new_h = self.min_h

            if new_w <= self.min_w:
                new_w = self.min_w

        new_h, new_w = int(new_h), int(new_w)

        spectrogram = transform.resize(spectrogram, (channels, new_h, new_w))

        # convert back to tensor
        spectrogram = torch.tensor(
            spectrogram, dtype=torch.float32, device=device)

        return {'spectrogram': spectrogram, 'vehicle': vehicle}


class IDMTSpectrogramDataset(Dataset):
    """
    IDMT-Traffic PyTorch Dataset
    """

    def __init__(self, dataset_path, metadata_csv_file, spectrograms_hdf_file, n_mels, transform=None):
        """


        Args:
            dataset_path (str): path to the IDMT dataset.
            metadata_csv_file (str): name of the csv file containing the names 
            of the wave files and their coresponding metadata.
            spectrograms_hdf_file (str): name of the HDF5 file containing the 
            Mel-spectrogram representation of each audio file.
            n_mels (int): number of Mel bands of the Mel-spectrogram.
            transform (optional): Transforms applied to the dataset. Defaults to None.

        Returns:
            None.

        """

        self.metadata = pd.read_csv(os.path.join(dataset_path, 'annotation',
                                                 metadata_csv_file))

        self.spectrograms_file = h5py.File(os.path.join(dataset_path, 'features',
                                                        spectrograms_hdf_file), 'r')

        self.n_mels = n_mels

        # when reading the csv, the 'None' annotation is interpreted as nan
        self.metadata['vehicle'] = self.metadata['vehicle'].astype(str)

        # Define a dictionary for remapping values
        vehicle_to_int = {'None': 0, 'nan': 0, 'C': 1, 'T': 2, 'M': 3}

        # Remap the values using replace()
        self.metadata['vehicle_int'] = self.metadata['vehicle'].replace(
            vehicle_to_int)

        self.transform = transform

    def __del__(self):
        self.spectrograms_file.close()
        print('Destructor called, HDF file closed.')

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        file_name = self.metadata['file'].iloc[idx] + '.wav'
        # Create dataset name based on file name #)
        dataset_name = file_name.replace('.', '_').replace(
            '-', '_')  # Avoid invalid chars

        spectrogram = self.spectrograms_file[
            f"mel_spectrograms_{self.n_mels}_bands/{dataset_name}"][...]

        vehicle_type = self.metadata['vehicle_int'].iloc[idx]

        sample = {'spectrogram': spectrogram[...], 'vehicle': vehicle_type}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
