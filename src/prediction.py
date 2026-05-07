# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

pd.set_option('future.no_silent_downcasting', True)

def predict_vehicle_type(model, data_iterator, device='cpu'):
    """
    Predict vehicle type and retrieve the ground truth.

    Args:
        model (torch.nn): Convolutional neural network model.
        data_iterator (torch.utils.data.dataloader.DataLoader): Dataset loader.
        device (str, optional): device to run the computations. Defaults to 'cpu'.

    Returns:
        result (pandas.Datframe): Dataframe with a column containing the predictions 
        and a column containing the ground truth.

    """

    # Define a dictionary for remapping values
    int_to_vehicle = {0: 'No vehicle', 1: 'Car', 2: 'Truck', 3: 'Motorcycle'}

    model.eval()

    prediction = np.array([])
    ground_truth = np.array([])

    with torch.no_grad():
        for test_batch in tqdm(data_iterator, desc='Classifying vehicle type'):

            batch_ground_truth = test_batch['vehicle'].to(device)
            ground_truth = np.concatenate(
                (ground_truth, batch_ground_truth.cpu().detach().numpy()), axis=0)

            # compute the class scores
            batch_prediction_logits = model(
                test_batch['spectrogram'].to(device))

            # compute the class probabilities and the predicted class
            batch_class_probabilities = torch.nn.functional.softmax(
                batch_prediction_logits, dim=1)
            batch_prediction = torch.argmax(batch_class_probabilities, dim=1)
            prediction = np.concatenate(
                (prediction, batch_prediction.cpu().detach().numpy()), axis=0)

    result = pd.DataFrame({'vehicle_int': ground_truth,
                          'prediction_int': prediction})

    # Remap the values using replace()
    result['ground_truth'] = result['vehicle_int'].replace(int_to_vehicle)
    result['prediction'] = result['prediction_int'].replace(int_to_vehicle)

    return result[['ground_truth', 'prediction']]
