import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from cnn import CNN


def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 CNN training')
    parser.add_argument('--outf', default='./model/', help='folder to output model checkpoints')
    parser.add_argument('--epochs', default=135, type=int, help='number of training epochs')
    parser.add_argument('--batch-size', default=128, type=int, help='training batch size')
    parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
    parser.add_argument('--num-workers', default=2, type=int, help='DataLoader worker count')
    return parser.parse_args()


def build_dataloaders(batch_size, num_workers):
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

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=num_workers
    )
    return trainloader, testloader


def main():
    args = parse_args()
    os.makedirs(args.outf, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainloader, testloader = build_dataloaders(args.batch_size, args.num_workers)
    net = CNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    best_acc = 85.0

    print('Start Training, CNN!')
    with open('acc.txt', 'w') as f, open('log.txt', 'w') as f2:
        for epoch in range(args.epochs):
            print(f'\nEpoch: {epoch + 1}')
            net.train()
            sum_loss = 0.0
            correct = 0
            total = 0
            length = len(trainloader)

            for i, data in enumerate(trainloader, 0):
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                outputs = net(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                sum_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += predicted.eq(labels.data).sum().item()

                iter_num = i + 1 + epoch * length
                current_acc = 100.0 * correct / total
                msg = '[epoch:%d, iter:%d] Loss: %.03f | Acc: %.3f%% ' % (
                    epoch + 1, iter_num, sum_loss / (i + 1), current_acc
                )
                print(msg)
                f2.write(msg + '\n')
                f2.flush()

            print('Waiting Test!')
            net.eval()
            test_correct = 0
            test_total = 0
            with torch.no_grad():
                for data in testloader:
                    images, labels = data
                    images, labels = images.to(device), labels.to(device)
                    outputs = net(images)
                    _, predicted = torch.max(outputs.data, 1)
                    test_total += labels.size(0)
                    test_correct += (predicted == labels).sum().item()

            acc = 100.0 * test_correct / test_total
            print('Test accuracy: %.3f%%' % acc)

            checkpoint_path = os.path.join(args.outf, 'net_%03d.pth' % (epoch + 1))
            torch.save(net.state_dict(), checkpoint_path)
            f.write('EPOCH=%03d,Accuracy= %.3f%%\n' % (epoch + 1, acc))
            f.flush()

            if acc > best_acc:
                with open('best_acc.txt', 'w') as f3:
                    f3.write('EPOCH=%d,best_acc= %.3f%%' % (epoch + 1, acc))
                best_acc = acc

    print('Training Finished, TotalEPOCH=%d' % args.epochs)


if __name__ == '__main__':
    main()
