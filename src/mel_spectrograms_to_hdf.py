# -*- coding: utf-8 -*-

import os
import pandas as pd
import librosa
from tqdm import tqdm
import h5py


def compute_mel_spectrograms(file_path, n_mels=16, sr=22050, n_fft=2048, win_length=1024,
                             hop_length=512):
    """
    Obtain the Mel-spectrogram representations following the processing steps 
    described in the IDMT-benchmark paper (https://arxiv.org/pdf/2104.13620):

    1) Averaged left and right channels to a mono channel at the original sample rate of 48 kHz.
    2) Down-sample the audio signal to 22.05 kHz.
    3) Compute the Mel-spectrograms with the following parameters:
        - FFT size: 2048 samples
        - window size: 1024 samples 
        - hop size: 512 samples
        - number of mel bands: 16 (in the paper, the authors claim to test also with 32, 64, and 128 bands, but only results using 16 bands are reported)
    4) Apply log-magnitude scaling to compensate for the natural dynamic range of the traffic recordings.


    Args:
        file_path (str): path to the audio file.
        n_mels (int, optional): Number of Mel bands. Defaults to 16.
        sr (int, optional): sampling rate to compute spectrogram (Hz). Defaults to 22050.
        n_fft (int, optional): length of the FFT window (samples). Defaults to 2048.
        win_length (TYPE, optional): window size (samples). Defaults to 1024.
        hop_length (TYPE, optional): number of samples between successive frames (samples). Defaults to 512.

    Returns:
        logmelspectrogram (np.ndarray): log-magnitude Mel-Spectrogram representation of the audio file.

    """

    # Load the audio file
    # Note that librosa does a "resample-on-load"
    # See https://librosa.org/blog/2019/07/17/resample-on-load/ (access 04.05.26)
    y, sr = librosa.load(file_path, sr=sr, mono=True)

    # returns the power Mel-spectrogram
    melspectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                                    n_fft=n_fft,
                                                    win_length=win_length,
                                                    hop_length=hop_length)

    logmelspectrogram = librosa.power_to_db(melspectrogram)

    return logmelspectrogram


def mel_spectrogram_to_hdf(dataset_path, metadata_csv_file, n_mels,
                           hdf_file_name='mel_spectrograms.h5'):
    """
    Obtain the Mel-spectrogram representations and save to a HDF5 file.

    Args:
        dataset_path (str): path to the IDMT Traffic dataset.
        metadata_csv_file (str): name of the csv file containing the audio file annotations.
        n_mels (int): number of Mel bands to compute the Mel-spectrograms.
        hdf_file_name (str, optional): Name of the hdf file to save the Mel-spectrograms. 
            Defaults to 'mel_spectrograms.h5'.

    Returns:
        None.

    """
    metadata = pd.read_csv(os.path.join(dataset_path,
                                        'annotation',
                                        metadata_csv_file))
    # Output HDF5 file path
    hdf5_file_path = os.path.join(
        dataset_path, 'features', 'mel_spectrograms.h5')

    if not (os.path.exists(os.path.join(dataset_path, 'features'))):
        os.mkdir(os.path.join(dataset_path, 'features'))

    # Create or open HDF5 file for writing
    with h5py.File(hdf5_file_path, 'a') as h5f:
        print(f"Writing Mel-spectrograms to {hdf5_file_path}")

        # Extract features for each file in the DataFrame
        for index, row in tqdm(metadata.iterrows(), total=metadata.shape[0],
                               desc="Processing Audio Files"):

            # Construct file path
            file_name = row['file'] + '.wav'
            file_path = os.path.join(dataset_path, 'audio', file_name)

            # Skip if file doesn't exist
            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                continue

            # Compute Mel-spectrogram in log scale
            try:
                logmelspectrum = compute_mel_spectrograms(
                    file_path, n_mels=n_mels)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue

            # Create dataset name based on file name (safe for HDF5)
            dataset_name = file_name.replace('.', '_').replace(
                '-', '_')  # Avoid invalid chars

            # Store Mel-spectrogram in HDF5
            try:
                h5f.create_dataset(f"mel_spectrograms_{n_mels}_bands/{dataset_name}",
                                   data=logmelspectrum, dtype='float32')
            except Exception as e:
                print(f"Error creating {dataset_name}: {e}")
                continue
        print(
            f"Computation of Mel-spectra and saving completed. HDF5 file saved at: {hdf5_file_path}")
