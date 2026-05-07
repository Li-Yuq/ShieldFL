import argparse
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import torchvision.models as models
import numpy as np
import sys
import pdb
import csv
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
import aggregation
import attack
from blockchain import LightweightBlockchain, hash_model_state
from copy import deepcopy
from cnn import CNN

def get_class_distribution(labels, num_classes):
    class_count = np.zeros(num_classes)
    for label in labels:
        class_count[label] += 1

    total_count = len(labels)
    class_distribution = class_count / total_count
    return class_distribution


VENDOR_FALLBACKS = {
    'krum_lib': 'krum',
    'tm_lib': 'trim',
    'med_krum_lib': 'median',
    'bulyan_lib': 'trim',
    'rfa_lib': 'fedsgd',
    'sign_lib': 'fedsgd',
    'cc_lib': 'fedsgd',
    'cm_lib': 'fedsgd',
    'lasa_lib': 'fedsgd',
    'signguard_lib': 'fedsgd',
    'flame_lib': 'fedsgd',
    'dnc_lib': 'fedsgd',
    'fedseca_lib': 'fedsgd',
}


def apply_aggregation_fallback(args):
    fallback = VENDOR_FALLBACKS.get(args.aggregation)
    if fallback:
        print(
            f"Warning: aggregation '{args.aggregation}' requires vendor library; "
            f"using '{fallback}' instead."
        )
        args.aggregation = fallback
    return args



## Read the command line arguments
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", help="log directory", default='logs/cifar100', type=str)
    parser.add_argument("--dataset", help="dataset", default='cifar100', type=str,
                        choices=['mnist', 'cifar10', 'cifar100', 'tinyimagenet'])
    parser.add_argument("--bias", help="degree of non-IID to assign data to workers", type=float, default=0.5)
    parser.add_argument("--net", help="net", default='resnet18', type=str, choices=['mlr', 'dnn', 'resnet18',"cnn"])
    parser.add_argument("--batch_size", help="batch size", default=64, type=int)
    parser.add_argument("--lr", help="learning rate", default=0.1, type=float)
    parser.add_argument("--local_steps", help="local SGD steps per round", default=1, type=int)
    parser.add_argument("--local_epochs", help="local epochs per round (overrides local_steps when > 0)", default=0, type=int)
    parser.add_argument("--bn_calibrate_steps", help="batches to recalibrate BN after aggregation", default=0, type=int)
    parser.add_argument("--nworkers", help="# workers", default=10, type=int)
    parser.add_argument("--nepochs", help="# epochs", default=500, type=int)
    parser.add_argument("--gpu", help="index of gpu", default=-1, type=int)
    parser.add_argument("--seed", help="seed", default=42, type=int)
    parser.add_argument("--nbyz", help="# byzantines", default=0, type=int)
    parser.add_argument("--byz_type", help="type of attack", default='full_trim', type=str,
                        choices=['benign', 'full_trim', 'full_krum', 'adaptive_trim', 'adaptive_krum', 'shej_attack', 'shej_agnostic'])
    parser.add_argument("--aggregation", help="aggregation rule", default='fedseca_lib', type=str,
                        choices=['fedsgd', 'flair', 'krum', 'trim', 'faba', 'foolsgold', 'fltrust', 'median', 'shieldFL',
                                 'krum_lib', 'tm_lib', 'med_krum_lib', 'bulyan_lib', 'rfa_lib', 'sign_lib',
                                 'cc_lib', 'cm_lib', 'lasa_lib', 'signguard_lib', 'flame_lib', 'dnc_lib', 'fedseca_lib'])
    parser.add_argument("--cmax", help="FLAIR's notion of c_max", default=3, type=int)
    parser.add_argument("--decay", help="Decay rate", default=0.99, type=float)
    parser.add_argument("--exp", help="Experiment name", default='', type=str)
    parser.add_argument("--enable_blockchain", "--enable-blockchain", action="store_true",
                        help="enable lightweight blockchain audit ledger for model updates")
    parser.add_argument("--blockchain_log_dir", "--blockchain-log-dir", default="blockchain_logs", type=str,
                        help="directory for blockchain ledger JSON/JSONL outputs")
    parser.add_argument("--blockchain_reputation_weighting", "--blockchain-reputation-weighting", action="store_true",
                        help="use blockchain reputation scores to reweight FedSGD aggregation")
    args = parser.parse_args()
    return apply_aggregation_fallback(args)
## Defining class for ResNet-18 implementation
class PreActBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))

        shortcut = self.shortcut(x) if hasattr(self, 'shortcut') else x

        return out + shortcut


class ResNet18(nn.Module):
    def __init__(self, num_blocks=[2, 2, 2, 2], num_classes=10):
        super().__init__()

        self.in_channels = 64

        self.prep = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1,
                      bias=False),
            nn.ReLU()
        )

        self.layers = nn.Sequential(
            self._make_layer(64, 64, num_blocks[0], stride=1),
            self._make_layer(64, 128, num_blocks[1], stride=2),
            self._make_layer(128, 256, num_blocks[2], stride=2),
            self._make_layer(256, 256, num_blocks[3], stride=2),
        )

        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(PreActBlock(in_channels=in_channels, out_channels=out_channels, stride=stride))
            in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.prep(x)

        x = self.layers(x)

        x_avg = F.adaptive_avg_pool2d(x, (1, 1))
        x_avg = x_avg.view(x_avg.size(0), -1)

        x_max = F.adaptive_max_pool2d(x, (1, 1))
        x_max = x_max.view(x_max.size(0), -1)

        x = torch.cat([x_avg, x_max], dim=-1)

        x = self.classifier(x)

        return x

#Multi-class logistic regression
class MLR(nn.Module):
    def __init__(self, inp_dim, out_dim):
        super(MLR, self).__init__()
        self.linear = nn.Linear(inp_dim, out_dim)

    def forward(self, x):
        out = self.linear(x)
        return out

#DNN
class DNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 30, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(30, 50, 3, padding=1)
        self.fc1 = nn.Linear(50*7*7, 200)
        self.fc2 = nn.Linear(200, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 50*7*7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class TinyImageNet(torch.utils.data.Dataset):
    def __init__(self, root, split="train", transform=None):
        self.root = root
        self.split = split
        self.transform = transform

        wnids_path = os.path.join(root, "wnids.txt")
        with open(wnids_path, "r") as f:
            wnids = [line.strip() for line in f if line.strip()]

        self.class_to_idx = {wnid: idx for idx, wnid in enumerate(wnids)}
        self.samples = []

        if split == "train":
            for wnid in wnids:
                images_dir = os.path.join(root, "train", wnid, "images")
                if not os.path.isdir(images_dir):
                    continue
                for name in sorted(os.listdir(images_dir)):
                    if name.endswith(".JPEG"):
                        path = os.path.join(images_dir, name)
                        self.samples.append((path, self.class_to_idx[wnid]))
        elif split == "val":
            ann_path = os.path.join(root, "val", "val_annotations.txt")
            images_dir = os.path.join(root, "val", "images")
            if os.path.isfile(ann_path):
                with open(ann_path, "r") as f:
                    for line in f:
                        parts = line.strip().split("\t")
                        if len(parts) < 2:
                            continue
                        image_name, wnid = parts[0], parts[1]
                        if wnid not in self.class_to_idx:
                            continue
                        path = os.path.join(images_dir, image_name)
                        self.samples.append((path, self.class_to_idx[wnid]))
            else:
                # Fallback for val/ organized by class folders.
                folder_ds = torchvision.datasets.ImageFolder(root=os.path.join(root, "val"))
                self.samples = folder_ds.samples
        else:
            raise ValueError("Unsupported split for TinyImageNet")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

def get_lr(epoch, num_epochs, lr):
    return lr * 0.5 * (1 + np.cos(np.pi * epoch / num_epochs))


def calibrate_bn(net, each_worker_data, batch_size, steps):
    if steps <= 0:
        return
    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in net.modules())
    if not has_bn:
        return

    net.train()
    with torch.no_grad():
        worker_count = len(each_worker_data)
        if worker_count == 0:
            return
        local_idx = np.zeros(worker_count, dtype=np.int64)
        worker = 0
        for _ in range(steps):
            if each_worker_data[worker].shape[0] == 0:
                worker = (worker + 1) % worker_count
                continue
            start = local_idx[worker]
            if start >= each_worker_data[worker].shape[0]:
                start = 0
            end = min(start + batch_size, each_worker_data[worker].shape[0])
            batch = each_worker_data[worker][start:end]
            _ = net(batch)
            local_idx[worker] = 0 if end >= each_worker_data[worker].shape[0] else end
            worker = (worker + 1) % worker_count
    net.eval()


def main(args):

    num_workers = args.nworkers
    num_epochs = args.nepochs

    if args.gpu < 0 or not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.gpu}')

    batch_size = args.batch_size
    lr = args.lr
    filename = args.exp or os.path.join(args.log_dir, f'{args.dataset}_{args.net}_{args.aggregation}')

    os.makedirs(args.log_dir, exist_ok=True)
    csv_file = os.path.join(
        args.log_dir,
        f'{args.dataset}_{args.net}_{args.nworkers}_workers_{args.nbyz}_byz_'
        f'{args.byz_type}_{args.aggregation}_bias_{args.bias:g}.csv'
    )

    ###Load datasets
    if (args.dataset == 'mnist'):
        transform=transforms.Compose([
                       transforms.ToTensor(),
                       transforms.Normalize((0.1307,), (0.3081,))
                   ])
        trainset = torchvision.datasets.MNIST(root='./data', train=True, download='True', transform=transform)
        train_data = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
        testset = torchvision.datasets.MNIST(root='./data', train=False, download='True', transform=transform)
        test_data = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)
        del trainset, testset
        num_inputs = 28 * 28
        num_outputs = 10

    elif args.dataset == 'cifar10':
        num_inputs = 32*32*3
        num_outputs = 10
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download='True', transform=transform_train)
        train_data = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download='True', transform=transform_test)
        test_data = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)
        del trainset, testset

    elif args.dataset == 'cifar100':
        num_inputs = 32*32*3
        num_outputs = 100
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
        train_data = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
        testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)
        test_data = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)
        del trainset, testset

    elif args.dataset == 'tinyimagenet':
        use_resize32 = (args.net == 'cnn')
        num_inputs = 32*32*3 if use_resize32 else 64*64*3
        num_outputs = 200
        train_ops = []
        if use_resize32:
            train_ops.append(transforms.Resize(32))
        train_ops.extend([
            transforms.RandomCrop(32 if use_resize32 else 64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        test_ops = []
        if use_resize32:
            test_ops.append(transforms.Resize(32))
        test_ops.extend([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        transform_train = transforms.Compose(train_ops)
        transform_test = transforms.Compose(test_ops)
        tiny_root = os.path.join('data', 'tiny-imagenet-200')
        trainset = TinyImageNet(root=tiny_root, split="train", transform=transform_train)
        train_data = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
        testset = TinyImageNet(root=tiny_root, split="val", transform=transform_test)
        test_data = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)
        del trainset, testset

    else:
        sys.exit('Not Implemented Dataset!')

    ####Load models
    if (args.net == 'dnn' and args.dataset != 'mnist'):
        sys.exit('DNN only supports MNIST!')

    if (args.net == 'mlr'):
        net = MLR(num_inputs, num_outputs)
    elif (args.net == 'resnet18'):
        net = ResNet18(num_classes=num_outputs)
    elif(args.net == 'dnn'):
        net = DNN()
    elif(args.net == 'cnn'):
        net = CNN(num_classes=num_outputs)


    net.to(device) # -------

    if args.byz_type == 'benign':
        byz = attack.benign
    elif args.byz_type == 'full_trim':
        byz = attack.full_trim
    elif args.byz_type == 'full_krum':
        byz = attack.full_krum
    elif args.byz_type == 'adaptive_trim':
        byz = attack.adaptive_trim
    elif args.byz_type == 'adaptive_krum':
        byz = attack.adaptive_krum
    elif args.byz_type == 'shej_attack':
        byz = attack.shej_attack
    elif args.byz_type == 'shej_agnostic':
        byz = attack.shej_agnostic

    ####Distribute data samples according to a given non-IID bias
    if args.aggregation == 'fltrust': num_workers=num_workers+1 #one extra worker containing the root dataset
    each_worker_data = [[] for _ in range(num_workers)]
    each_worker_label = [[] for _ in range(num_workers)]
    bias_weight = args.bias
    other_group_size = (1-bias_weight) / (num_outputs-1)
    worker_per_group = num_workers / (num_outputs)
    for _, (data, label) in enumerate(train_data):
        if args.net == 'mlr':
            data = data.reshape((-1, num_inputs))
        for (x, y) in zip(data, label):
            upper_bound = (y.item()) * (1-bias_weight) / (num_outputs-1) + bias_weight
            lower_bound = (y.item()) * (1-bias_weight) / (num_outputs-1)
            rd = np.random.random_sample()
            if rd > upper_bound:
                worker_group = int(np.floor((rd - upper_bound) / other_group_size)+y.item()+1)
            elif rd < lower_bound:
                worker_group = int(np.floor(rd / other_group_size))
            else:
                worker_group = y.item()

            # assign a data point to a worker
            rd = np.random.random_sample()
            selected_worker = int(worker_group*worker_per_group + int(np.floor(rd*worker_per_group)))
            if (args.bias == 0): selected_worker = np.random.randint(num_workers)
            each_worker_data[selected_worker].append(x.to(device))
            each_worker_label[selected_worker].append(y.to(device))

    # concatenate the data for each worker
    each_worker_data = [(torch.stack(each_worker, dim=0)).squeeze(0) for each_worker in each_worker_data]
    each_worker_label = [(torch.stack(each_worker, dim=0)).squeeze(0) for each_worker in each_worker_label]

    # random shuffle the workers
    random_order = np.random.RandomState(seed=42).permutation(num_workers)
    each_worker_data = [each_worker_data[i] for i in random_order]
    each_worker_label = [each_worker_label[i] for i in random_order]

    #define weights proportional to data size of a client for FEDSGD
    wts = torch.zeros(len(each_worker_data)).to(device)
    for i in range(len(each_worker_data)):
        wts[i] = len(each_worker_data[i])
    wts = wts/torch.sum(wts)
    criterion = nn.CrossEntropyLoss()
    test_acc = np.empty(num_epochs)

    #Count the number of parameters
    P = 0
    for param in net.parameters():
        if param.requires_grad:
            P = P + param.nelement()

    direction = torch.zeros(P).to(device)
    susp = torch.zeros(num_workers).to(device)
    decay = args.decay

    batch_idx = np.zeros(num_workers)
    susp_score = []
    new_flips = []
    faba_client_list = []
    fg_client_list = []
    flt_client_list = []
    weight = torch.ones(num_workers, device=device)
    blockchain = None
    if args.enable_blockchain:
        blockchain = LightweightBlockchain(
            num_clients=num_workers,
            output_dir=args.blockchain_log_dir,
            experiment_name=f'{args.dataset}_{args.net}_{args.aggregation}_{args.byz_type}',
        )
        print(f'Blockchain audit layer enabled. Ledger directory: {args.blockchain_log_dir}')
    root_loader = None
    if args.aggregation == 'skymask':
        root_x, root_y = [], []
        for worker in range(len(each_worker_data)):
            if each_worker_data[worker].shape[0] == 0:
                continue
            take = min(16, each_worker_data[worker].shape[0])
            root_x.append(each_worker_data[worker][:take].detach().cpu())
            root_y.append(each_worker_label[worker][:take].detach().cpu())
            if len(root_x) >= 8:
                break
        if len(root_x) > 0:
            root_x = torch.cat(root_x, dim=0)
            root_y = torch.cat(root_y, dim=0)
            root_ds = TensorDataset(root_x, root_y)
            root_loader = DataLoader(root_ds, batch_size=min(batch_size, len(root_ds)), shuffle=True)

    for epoch in range(num_epochs):
        grad_list = []
        client_ids = []
        if (args.aggregation == 'flair'):
            susp = susp*decay #suspicion score only used by FLAIR
        if (args.dataset in ['cifar10', 'cifar100', 'tinyimagenet']):
            lr = get_lr(epoch, num_epochs, args.lr)
        for worker in range(num_workers):
            net_local = deepcopy(net) # --------------------------------------------------------------------------------------------------------------------------------------
            net_local.train()
            optimizer = optim.SGD(net_local.parameters(), lr=lr)

            if each_worker_data[worker].shape[0] == 0:
                continue

            if args.local_epochs > 0:
                steps_per_epoch = (each_worker_data[worker].shape[0] + batch_size - 1) // batch_size
                total_steps = max(1, steps_per_epoch * args.local_epochs)
            else:
                total_steps = max(1, args.local_steps)

            for _ in range(total_steps):
                optimizer.zero_grad()
                #sample local dataset in a round-robin manner
                if (batch_idx[worker]+batch_size < each_worker_data[worker].shape[0]):
                    minibatch = np.asarray(list(range(int(batch_idx[worker]),int(batch_idx[worker])+batch_size)))
                    batch_idx[worker] = batch_idx[worker] + batch_size
                else:
                    minibatch = np.asarray(list(range(int(batch_idx[worker]),each_worker_data[worker].shape[0])))
                    batch_idx[worker] = 0
                output = net_local(each_worker_data[worker][minibatch].to(device))
                loss = criterion(output, each_worker_label[worker][minibatch].to(device))
                loss.backward()
                optimizer.step()

            ##append all gradients in a list
            grad_list.append([(x - y).detach() for x, y in zip(net_local.parameters(), net.parameters()) if x.requires_grad])
            client_ids.append(worker)

            del net_local, output, loss
            torch.cuda.empty_cache()

        blockchain_records = []
        if blockchain is not None:
            blockchain_records = blockchain.audit_updates(
                round_id=epoch,
                updates=grad_list,
                client_ids=client_ids,
                expected_byzantine=args.nbyz,
            )

        ###Do the aggregation
        if (args.aggregation == 'fedsgd'):
            fedsgd_wts = wts[client_ids].clone() if len(client_ids) != len(wts) else wts.clone()
            fedsgd_wts = fedsgd_wts / torch.sum(fedsgd_wts).clamp_min(1e-12)
            if blockchain is not None and args.blockchain_reputation_weighting:
                fedsgd_wts = blockchain.reputation_weights(fedsgd_wts, client_ids=client_ids)
            net = aggregation.FEDSGD(device, byz, lr, grad_list, net, args.nbyz, fedsgd_wts)

        elif (args.aggregation == 'flair'):
            if (epoch == 0): flip_new = torch.ones(num_workers) ##initializing flip-score cutoff to 1
            else:
                fs_cut = torch.sort(flip_new)[0][args.nworkers-args.nbyz-1]
            net, direction, susp, flip_new, weight = aggregation.flair(device, byz, lr, grad_list, net, direction, susp, flip_new, args.cmax, weight)
            if byz=='benign': actual_c = 0
            else: actual_c = args.nbyz
            new_flips.append(flip_new.cpu().numpy())
            susp_score.append(susp.cpu().numpy())
        elif (args.aggregation == 'krum'):
            net = aggregation.krum(device, byz, lr, grad_list, net, args.nbyz)
        elif (args.aggregation == 'trim'):
            net = aggregation.trim(device, byz, lr, grad_list, net, args.cmax)
        elif (args.aggregation == 'faba'):
            net, faba_list = aggregation.faba(device, byz, lr, grad_list, net, args.cmax)
            faba_client_list.append(faba_list)
        elif (args.aggregation == 'foolsgold'):
            net, fg_list = aggregation.foolsgold(device, byz, lr, grad_list, net, args.cmax)
            fg_client_list.append(fg_list.cpu().numpy())
        elif (args.aggregation == 'fltrust'):
            net, flt_list = aggregation.fltrust(device, byz, lr, grad_list, net, args.nbyz)
            flt_client_list.append(flt_list.cpu().numpy())
        elif (args.aggregation == 'median'):
            net = aggregation.median(device, byz, lr, grad_list, net, args.nbyz)
        elif (args.aggregation == 'shieldFL'):
            class_distributions = [get_class_distribution(labels, num_outputs) for labels in each_worker_label]
            client_features= torch.tensor(class_distributions, dtype=torch.float32)
            if epoch  == 1000:
                net = aggregation.clustering_based(client_features, grad_list, net, visualize=True)
            else:
                net = aggregation.clustering_based(client_features, grad_list, net, visualize=False)



        del grad_list
        torch.cuda.empty_cache()

        if args.bn_calibrate_steps > 0:
            calibrate_bn(net, each_worker_data, batch_size, args.bn_calibrate_steps)

        if blockchain is not None:
            blockchain.add_block(
                round_id=epoch,
                records=blockchain_records,
                global_model_hash=hash_model_state(net),
                metadata={
                    "dataset": args.dataset,
                    "network": args.net,
                    "aggregation": args.aggregation,
                    "byzantine_type": args.byz_type,
                    "nworkers": args.nworkers,
                    "nbyz": args.nbyz,
                    "learning_rate": float(lr),
                    "reputation_weighting": bool(args.blockchain_reputation_weighting),
                },
            )

        ##Evaluate the learned model on test dataset
        total_loss = 0.0
        correct = 0
        total = 0
        net.eval()
        with torch.no_grad():
            for data in test_data:
                images, labels = data
                if args.net == 'mlr':
                    images = images.reshape((-1, num_inputs))
                images, labels = images.to(device), labels.to(device)
                outputs = net(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_acc = correct / total
        avg_loss = total_loss / total

        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{avg_acc:.4f}",
                f"{avg_loss:.4f}",
            ])

        print(f'Iteration: {epoch}, Acc: {avg_acc:.4f}, Loss: {avg_loss:.4f}')

    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    np.save(filename + '_test_acc.npy', test_acc)
    torch.save(net.state_dict(), filename + '_model.pth')
    if (args.aggregation == 'fltrust'):
        np.save(filename+'_FL_list.npy', np.asarray(flt_client_list))
    if (args.aggregation == 'flair'):
        np.save(filename+'_newFS.npy', np.asarray(new_flips))
        np.save(filename+'_susp.npy', np.asarray(susp_score))
    if (args.aggregation == 'faba'):
        np.save(filename+'_faba_list.npy', np.asarray(faba_client_list))
    if (args.aggregation == 'foolsgold'):
        np.save(filename+'_FG_list.npy', np.asarray(fg_client_list))
    if blockchain is not None:
        ledger_path = blockchain.save()
        print(f'Blockchain ledger saved to: {ledger_path}')
        print(f'Blockchain integrity check: {blockchain.verify_chain()}')

if __name__ == "__main__":
    args = parse_args()
    main(args)
