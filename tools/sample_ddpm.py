import argparse
import os

import torch
import torchvision
import yaml
from PIL.Image import Image as PILImage
from torch import Tensor
from torchvision.utils import make_grid
from tqdm import tqdm

from models.unet_base import Unet
from scheduler.linear_noise_scheduler import LinearNoiseScheduler

device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sample(
    model: Unet,
    scheduler: LinearNoiseScheduler,
    train_config,
    model_config,
    diffusion_config,
) -> None:
    r"""
    Sample stepwise by going backward one timestep at a time.
    We save the x0 predictions
    """
    xt: Tensor = torch.randn((train_config['num_samples'],
                              model_config['im_channels'],
                              model_config['im_size'],
                              model_config['im_size'])).to(device)
    for i in tqdm(reversed(range(diffusion_config['num_timesteps']))):
        # Get prediction of noise
        noise_pred: Tensor = model(xt, torch.as_tensor(i).unsqueeze(0).to(device))

        # Use scheduler to get x0 and xt-1
        xt, x0_pred = scheduler.sample_prev_timestep_ddpm(xt, noise_pred, torch.as_tensor(i).to(device))

        # Save x0
        ims: Tensor = torch.clamp(xt, -1., 1.).detach().cpu()
        ims = (ims + 1) / 2
        grid: Tensor = make_grid(ims, nrow=train_config['num_grid_rows'])
        img: PILImage = torchvision.transforms.ToPILImage()(grid)
        if not os.path.exists(os.path.join(train_config['task_name'], 'samples_ddpm')):
            os.mkdir(os.path.join(train_config['task_name'], 'samples_ddpm'))
        img.save(os.path.join(train_config['task_name'], 'samples_ddpm', 'x0_{}.png'.format(i)))
        img.close()


def infer(args: argparse.Namespace) -> None:
    # Read the config file #
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)

    diffusion_config = config['diffusion_params']
    model_config = config['model_params']
    train_config = config['train_params']

    # Load model with checkpoint
    model: Unet = Unet(model_config).to(device)
    model.load_state_dict(torch.load(os.path.join(train_config['task_name'], train_config['ckpt_name']), map_location=device))
    model.eval()

    # Create the noise scheduler
    scheduler: LinearNoiseScheduler = LinearNoiseScheduler(
        num_timesteps=diffusion_config['num_timesteps'],
        beta_start=diffusion_config['beta_start'],
        beta_end=diffusion_config['beta_end'])
    with torch.no_grad():
        sample(model, scheduler, train_config, model_config, diffusion_config)


if __name__ == '__main__':
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description='Arguments for ddpm image generation')
    parser.add_argument('--config', dest='config_path',
                        default='config/default.yaml', type=str)
    args: argparse.Namespace = parser.parse_args()
    infer(args)