# -*- coding: utf-8 -*-

import torch
from tqdm import trange


class EarlyStopping:
    """
    Implements early stopping based on validation loss.
    """

    def __init__(self, patience=50, verbose=False, delta=0):
        """
        Args:
            patience (int): How many epochs to wait after last time validation loss improved.
            verbose (bool): If True, prints a message for each validation loss improvement.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.delta = delta
        # self.patience_pbar =  tqdm(total=patience, desc='Validation loss patience  ')

    def __call__(self, val_loss):
        # Check if current validation loss is better than best loss seen so far
        if val_loss < self.best_loss - self.delta:
            # Found a better validation loss
            self.best_loss = val_loss
            # self.patience_pbar.reset()
            self.counter = 0  # Reset counter
            if self.verbose:
                print(f'Validation loss decreased ({self.best_loss:.6f})')
        else:
            # No improvement, increment counter
            self.counter += 1
            # self.patience_pbar.update(1)

            if self.verbose:
                print(
                    f'EarlyStopping counter: {self.counter} out of {self.patience}')

            # Check if patience is exceeded
            if self.counter >= self.patience:
                self.early_stop = True
                # self.patience_pbar.close()
                if self.verbose:
                    print(
                        f"Early stopping triggered after {self.counter} epochs with no improvement.")


def train(model, train_loader, validation_loader, optimizer, loss_fn, num_epochs, patience, device='cpu'):
    """
    Implements a training loop with early stopping based on the validation loss.

    Args:
        model (torch.nn): convolutional neural network model.
        train_loader (torch.utils.data.dataloader.DataLoader): Training dataset loader.
        validation_loader (torch.utils.data.dataloader.DataLoader): Validation dataset loader.
        optimizer (torch.optim): Optimizer.
        loss_fn (torch.nn): loss function.
        num_epochs (int): maximum number of epoch to train.
        patience (int): Number of epochs to wait for an improvement in the validation loss.
        device (str): Device to run the computations. Defaults to 'cpu'.

    Returns:
        model (torch.nn): trained convolutional neural network model.
        train_epoch_average_loss (list): average training loss per epoch.
        val_epoch_average_loss (list): average validation loss per epoch.

    """
   #

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=patience, verbose=False)

    train_epoch_average_loss = []
    val_epoch_average_loss = []

    pbar = trange(num_epochs, ascii=True, desc='Training  ')

    for i in pbar:

        # Training phase
        model.train()
        train_loss = 0.0
        # train
        for train_batch in train_loader:

            outputs = model(train_batch['spectrogram'].to(device))

            loss = loss_fn(outputs, train_batch['vehicle'].to(device))

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for validation_batch in validation_loader:
                outputs = model(validation_batch['spectrogram'].to(device))
                loss = loss_fn(outputs, validation_batch['vehicle'].to(device))
                val_loss += loss.item()

        # Calculate average losses
        train_loss /= len(train_loader)
        val_loss /= len(validation_loader)

        train_epoch_average_loss.append(train_loss)
        val_epoch_average_loss.append(val_loss)

        if i % 10 == 0:
            pbar.set_postfix(Loss=val_epoch_average_loss[-1])

        # Check for early stopping
        early_stopping(val_loss)

        if early_stopping.early_stop:
            print(f"Early stopping triggered after {i + 1} epochs!")
            break

    print(
        f'The final validation loss of model: {model.__class__.__name__}, is: { val_loss:,.4f}')

    return model, train_epoch_average_loss, val_epoch_average_loss
