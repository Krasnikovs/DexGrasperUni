import torch
import numpy as np
import pickle
import os
from typing import Dict
import yaml
from pathlib import Path

from models.ddpm import DDPM
from models.unet import UNetModel
from datasets.dataloader import GraspDataset, GraspTestDataset
from utils.utils import load_model, save_model, HandParamsT, HandMetadata

import argparse

def collate_fn_squeeze_pcd_batch(batch_data) -> Dict:
    """ General collate function used for dataloader.
    This collate function is used for point-transformer
    """
    offset, count = [], 0
    for item in batch_data['pos']:
        count += item.shape[0]
        offset.append(count)
    offset = torch.IntTensor(offset)
    batch_data['offset'] = offset

    batch_data['pos'] = torch.func.rearrange(batch_data['pos'], 'b n c -> (b n) c')
    batch_data['feat'] = torch.func.rearrange(batch_data['feat'], 'b n c -> (b n) c')
    
    return batch_data

def saveWeights(model, URL = './test0.pth', saveStateOnly = True):
    print("Saving weights...")
    if saveStateOnly:
        torch.save(model.state_dict(), URL)
    else:
        torch.save(model, URL)
    print(f"Saved model {URL}")

def loadWeights(model, URL = './test0.pth', loadOnlyWeights = True):
    print(f"Loading weights from {URL}...")
    
    if loadOnlyWeights:
        state_dict = torch.load(URL, weights_only=loadOnlyWeights)
        model.load_state_dict(state_dict)
    else:
        model = torch.load(URL, weights_only=loadOnlyWeights)
    
    print('Model loaded')
    return model

def train(model, dataloader, model_URL, learning_rate = 0.0001, epoch_rate = 5, device=None):
    print('Started training')

    model.train(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # hl = HandParams()
    # _joint_angle_lower, _joint_angle_upper = hl.get_joint_limits()
    # _global_trans_lower, _global_trans_upper = hl.get_global_limits()
    # model.set_joint_limits(_joint_angle_lower, _joint_angle_upper)
    # model.set_global_limits(_global_trans_lower, _global_trans_upper)
    # model.optimizer.set_joint_limits(_joint_angle_lower, _joint_angle_upper)
    # model.optimizer.set_global_limits(_global_trans_lower, _global_trans_upper)
    # criterion = nn.CrossEntropyLoss()
    # dataloader = tqdm.tqdm(dataloader)
    try:
        for epoch in range(epoch_rate):
            running_loss = 0.0
            # p = 1
            for i, data in enumerate(dataloader):
                data = collate_fn_squeeze_pcd_batch(data)
                for key in data:
                    if torch.is_tensor(data[key]):
                        data[key] = data[key].to(device)

                outputs = model(data)
                loss = outputs['loss']
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                
            print(f'epoch: {epoch} loss: {running_loss/len(dataloader)}')
            saveWeights(model, f'{model_URL[:-4]}_epoch{model_URL[-4:]}')
    except KeyboardInterrupt:
        saveWeights(model, f'{model_URL[:-4]}_intr{model_URL[-4:]}')

    print('Done training')
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
    )

    parser.add_argument(
        "--params_path",
        default="params/default_train.yaml",
        type=Path
    )

    parser.add_argument(
        "--model_load_path",
        default="./data/test-model-0.pth",
    )

    parser.add_argument(
        "--model_save_path",
        default="models/26_10_16/model-09_30.pth",
    )

    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f'Using device: {torch.cuda.get_device_name(device)}')
        print(f'Using device: {device}')
    else:
        device = torch.device("cpu")
        print('Using cpu')

    params = yaml.safe_load(open(args.params_path, 'r'))

    # train_params = params['grasp_gen_ur']

    params = HandParamsT.from_yaml(args.params_path, device)

    metadata = HandMetadata(params)

    dataset = GraspDataset.load(params, metadata)
    # dataset = GraspTestDataset.load(params)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=params.batch_size, shuffle=True)

    # model = UNetModel(params, device).to(device)
    # model = DDPM(model, False, device, params).to(device)

    # load_model = False
    # if load_model:
    #     model = loadWeights(model, URL=args.modelLoadPath, loadOnlyWeights=True)

    model = load_model(params, metadata, args.model_load_path)

    model = train(
        model,
        dataloader, 
        device=device, 
        model_URL=args.model_save_path, 
        epoch_rate=params.epochs, 
        learning_rate=params.lr
        )
    
    saveWeights(model, URL=args.model_save_path, saveStateOnly=True)
    print('done')