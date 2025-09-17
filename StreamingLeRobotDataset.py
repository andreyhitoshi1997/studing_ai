from lerobot.datasets.lerobot_dataset import LeRobotDataset
import torch

repo_id = "yaak-ai/L2D-v3"
dataset = LeRobotDataset(repo_id, delta_timestamps={"observation.images.front_left": [-0.2, -0.1, 0.0]})

sample = dataset[100]
print(sample['observation.images.front_left'].shape)  

data_loader = torch.utils.data.DataLoader(dataset, batch_size=16)
device = "cuda" if torch.cuda.is_available() else "cpu"

for batch in data_loader:
    observations = batch['observation.state.vehicle'].to(device)
    actions = batch['action.continuous'].to(device)
    images = batch['observation.images.front_left'].to(device)