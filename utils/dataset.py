import json
import numpy as np
import torch

from PIL import Image
from torchvision import transforms
from torchvision import datasets as dset
import torchvision

from .aptos import APTOS2019

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

def get_transform(transform_type='default', image_size=224, args=None,
                  mean=None, std=None):
    if mean is None:
        mean = IMAGENET_DEFAULT_MEAN
    if std is None:
        std = IMAGENET_DEFAULT_STD

    if transform_type == 'default':
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            # transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            # transforms.RandomVerticalFlip(p=0.5),
            # transforms.ColorJitter(),
            transforms.RandomCrop(size=(image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        test_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    return train_transform, test_transform

def read_conf(json_path):
    """
    read json and return the configure as dictionary.
    """
    with open(json_path) as json_file:
        config = json.load(json_file)
    return config
    
def get_noise_dataset(path, noise_rate = 0.2, batch_size = 32, seed = 0,
                      mean=None, std=None):
    train_transform, test_transform = get_transform(mean=mean, std=std)
    train_data = torchvision.datasets.ImageFolder(path + '/train', train_transform)
    np.random.seed(seed)
    
    new_data = []
    for i in range(len(train_data.samples)):
        if np.random.rand() > noise_rate: # clean sample:
            new_data.append([train_data.samples[i][0], train_data.samples[i][1]])
        else:
            label_index = list(range(7))
            label_index.remove(train_data.samples[i][1])
            label_index = np.array(label_index)
            label_index = np.reshape(label_index, (-1))

            new_label = np.random.choice(label_index, 1)
            new_label = new_label[0]
            
            new_data.append([train_data.samples[i][0], new_label])
    train_data.samples = new_data

    # Testing
    with open('label.txt', 'w') as f:
        for i in range(len(train_data.samples)):
            f.write('{}\n'.format(train_data.samples[i][1]))

    valid_data = torchvision.datasets.ImageFolder(path + '/test', test_transform)
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers = 8)
    valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers = 8)
    return train_loader, valid_loader

def get_aptos_noise_dataset(path, noise_rate = 0.2, batch_size = 32, seed = 0,
                            mean=None, std=None):
    train_transform, test_transform = get_transform(mean=mean, std=std)
    train_data = APTOS2019(path, train=True, transforms = train_transform)

    np.random.seed(seed)
    new_data = []
    for i in range(len(train_data.samples)):
        if np.random.rand() > noise_rate: # clean sample:
            new_data.append([train_data.samples[i][0], train_data.samples[i][1]])
        else:
            label_index = list(range(5))
            label_index.remove(train_data.samples[i][1])
            label_index = np.array(label_index)
            label_index = np.reshape(label_index, (-1))

            new_label = np.random.choice(label_index, 1)
            new_label = new_label[0]
            
            new_data.append([train_data.samples[i][0], new_label])
    train_data.samples = new_data

    # Testing
    with open('label.txt', 'w') as f:
        for i in range(len(train_data.samples)):
            f.write('{}\n'.format(train_data.samples[i][1]))

    valid_data = APTOS2019(path, train=False, transforms = test_transform)
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers = 16)
    valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers = 8)
    return train_loader, valid_loader


def get_mnist_noise_dataset(dataname, noise_rate = 0.2, batch_size = 32, seed = 0,
                            mean=None, std=None):
    # from medmnist import NoduleMNIST3D
    from medmnist import PathMNIST, BloodMNIST, OCTMNIST, TissueMNIST, OrganCMNIST
    train_transform, test_transform = get_transform(mean=mean, std=std)

    if dataname == 'pathmnist':
        train_data = PathMNIST(split="train", download=True, size=224, transform= train_transform, as_rgb=True)
        test_data = PathMNIST(split="test", download=True, size=224, transform= test_transform, as_rgb=True)
        num_classes = 9
    if dataname == 'bloodmnist':
        train_data = BloodMNIST(split="train", download=True, size=224, transform= train_transform, as_rgb=True)
        test_data = BloodMNIST(split="test", download=True, size=224, transform= test_transform, as_rgb=True)
        num_classes = 8
    if dataname == 'octmnist':
        train_data = OCTMNIST(split="train", download=True, size=224, transform= train_transform, as_rgb=True)
        test_data = OCTMNIST(split="test", download=True, size=224, transform= test_transform, as_rgb=True)
        num_classes = 4
    if dataname == 'tissuemnist':
        train_data = TissueMNIST(split="train", download=True, size=224, transform= train_transform, as_rgb=True)
        test_data = TissueMNIST(split="test", download=True, size=224, transform= test_transform, as_rgb=True)
        num_classes = 8
    if dataname == 'organcmnist':
        train_data = OrganCMNIST(split="train", download=True, size=224, transform= train_transform, as_rgb=True)
        test_data = OrganCMNIST(split="test", download=True, size=224, transform= test_transform, as_rgb=True)
        num_classes = 11

    np.random.seed(seed)
    # new_imgs = []
    new_labels =[]
    for i in range(len(train_data.imgs)):
        if np.random.rand() > noise_rate: # clean sample:
            # new_imgs.append(train_data.imgs[i])
            new_labels.append(train_data.labels[i][0])
        else:
            label_index = list(range(num_classes))
            label_index.remove(train_data.labels[i])
            label_index = np.array(label_index)
            label_index = np.reshape(label_index, (-1))

            new_label = np.random.choice(label_index, 1)
            new_label = new_label[0]
            
            # new_imgs.append(train_data.imgs[i])
            new_labels.append(new_label)
    # train_data.imgs = new_imgs
    train_data.labels = new_labels

    new_labels = []
    for i in range(len(test_data.labels)):
        new_labels.append(test_data.labels[i][0])
    test_data.labels = new_labels

    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers = 16)
    valid_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers = 8)
    return train_loader, valid_loader

def get_cle_noise_dataset(path, noise_rate=0.0, batch_size=32, seed=0,
                          mean=None, std=None):
    """
    CLE binary classification dataset loader with:
    - proper train/val split (uses val/ folder, not test/)
    - class imbalance handling via WeightedRandomSampler
    - optional symmetric noise injection for robustness experiments
    - CLE-specific augmentation (vertical flip, rotation)
    """
    if mean is None:
        mean = IMAGENET_DEFAULT_MEAN
    if std is None:
        std = IMAGENET_DEFAULT_STD
    print(f"  [Mean/Std] using: MEAN={[round(m,4) for m in mean]}, "
          f"STD={[round(s,4) for s in std]}")

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomCrop(size=(224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_data = torchvision.datasets.ImageFolder(path + '/train', train_transform)
    np.random.seed(seed)

    # Optional symmetric noise injection (num_classes=2)
    new_data = []
    for i in range(len(train_data.samples)):
        if np.random.rand() > noise_rate:
            new_data.append([train_data.samples[i][0], train_data.samples[i][1]])
        else:
            label_index = list(range(2))
            label_index.remove(train_data.samples[i][1])
            new_label = label_index[0]
            new_data.append([train_data.samples[i][0], new_label])
    train_data.samples = new_data

    # Write noisy labels log
    with open('cle_label.txt', 'w') as f:
        for i in range(len(train_data.samples)):
            f.write('{}\n'.format(train_data.samples[i][1]))

    # WeightedRandomSampler to handle class imbalance (neg:pos ≈ 3.54:1)
    labels = [s[1] for s in train_data.samples]
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts.astype(np.float32)
    sample_weights = torch.tensor([class_weights[l] for l in labels], dtype=torch.float32)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    valid_data = torchvision.datasets.ImageFolder(path + '/val', test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, sampler=sampler,
        pin_memory=True, num_workers=4
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_data, batch_size=batch_size, shuffle=False,
        pin_memory=True, num_workers=4
    )
    return train_loader, valid_loader


def get_cle_test_loader(path, batch_size=32, mean=None, std=None):
    """
    Returns DataLoader for the gold-standard test set (doctor re-annotated).
    """
    if mean is None:
        mean = IMAGENET_DEFAULT_MEAN
    if std is None:
        std = IMAGENET_DEFAULT_STD

    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    test_data = torchvision.datasets.ImageFolder(path + '/test', test_transform)
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=batch_size, shuffle=False,
        pin_memory=True, num_workers=4
    )
    # Print class-to-index mapping for reference
    print(f"[CLE Test] class_to_idx: {test_data.class_to_idx}")
    print(f"[CLE Test] total samples: {len(test_data)}")
    return test_loader

def extract_cle_features(model, inputs):
    """
    Extract enriched features for CLE images.
    Combines CLS token (global) with patch mean and std (local texture statistics).
    Args:
        model: ReinsDinoVisionTransformer
        inputs: [B, 3, H, W]
    Returns:
        f_combined: [B, embed_dim * 3]  e.g. [B, 1152] for DINOv2-small
    """
    f_all   = model.forward_features(inputs)      # [B, 1+num_patches, embed_dim]
    f_cls   = f_all[:, 0, :]                       # [B, embed_dim]
    f_patch = f_all[:, 1:, :]                      # [B, num_patches, embed_dim]
    f_mean  = f_patch.mean(dim=1)                  # [B, embed_dim]
    f_std   = f_patch.std(dim=1)                   # [B, embed_dim]
    f_combined = torch.cat([f_cls, f_mean, f_std], dim=-1)  # [B, embed_dim*3]
    return f_combined

def extract_cle_features_no_rein(model, inputs):
    """
    Same as extract_cle_features but uses forward_features_no_rein (frozen backbone).
    Used for the linear probe teacher in CUFIT.
    """
    f_all   = model.forward_features_no_rein(inputs)
    f_cls   = f_all[:, 0, :]
    f_patch = f_all[:, 1:, :]
    f_mean  = f_patch.mean(dim=1)
    f_std   = f_patch.std(dim=1)
    f_combined = torch.cat([f_cls, f_mean, f_std], dim=-1)
    return f_combined