import torch
import numpy as np
import pickle
import os
from typing import Dict
import yaml
from pathlib import Path

from models.ddpm import DDPM
from models.unet import UNetModel
from datasets.dataloader import GraspDataset
from utils.utils import load_model, save_model, HandParams, HandMetadata, get_device

import argparse

def train(model, dataloader, model_URL, learning_rate = 0.0001, epoch_rate = 1000, device=None):
    print('Started training')

    model.train(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    try:
        for epoch in range(epoch_rate):
            running_loss = 0.0
            for i, data in enumerate(dataloader):
                data['offset'] = (torch.arange(data['pos'].shape[0]).to(dtype=torch.int32, device=device) + 1) * data['pos'].shape[1]
                data['pos'] = torch.func.rearrange(data['pos'], 'b n c -> (b n) c')
                data['feat'] = torch.func.rearrange(data['feat'], 'b n c -> (b n) c')

                outputs = model(data)
                loss = outputs['loss']
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                
            print(f'[INFO] epoch: {epoch} loss: {running_loss/len(dataloader)}')
            save_model(model, f'{model_URL[:-4]}_epoch{model_URL[-4:]}')
    except KeyboardInterrupt:
        save_model(model, f'{model_URL[:-4]}_intr{model_URL[-4:]}')

    print('Done training')
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
    )

    parser.add_argument(
        "--path_params",
        default="params/default_train.yaml",
        type=Path
    )

    parser.add_argument(
        "--path_model_load",
        default="models/example/model_epoch_699-26_10_13.pth",
        type=Path
    )

    parser.add_argument(
        "--path_model_save",
        default="models/example/model.pth",
        type=Path
    )

    args = parser.parse_args()

    device = get_device()

    params = HandParams.from_yaml(args.path_params, device)

    metadata = HandMetadata(params)

    dataset = GraspDataset.load(params, metadata)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=params.train_params.batch_size, shuffle=True)

    model = load_model(params, metadata, args.path_model_load, True)

    model = train(
        model,
        dataloader, 
        device=device, 
        model_URL=args.path_model_save, 
        epoch_rate=params.train_params.epochs, 
        learning_rate=float(params.train_params.lr)
        )
    
    save_model(model, args.path_model_save)
    