import torch
import numpy as np
import torch.nn as nn
import time
import pdb


def flair(device, byz, lr, grad_list, net, old_direction, susp, fs, cmax, weight):
    # reshaping the parameter list
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])

    # FS_min and FS_max are used by adaptive attacks.
    if cmax > 0:
        sorted_fs = torch.sort(fs)[0]
        fs_min = sorted_fs[cmax - 1]
        fs_max = sorted_fs[-cmax]
    else:
        fs_min = fs_max = torch.tensor(0.0, device=device)
    if 'adaptive_krum' in str(byz):  # if the attack is adaptive
        param_list = byz(device, lr, param_list, old_direction, cmax, fs_min, fs_max)
    elif 'adaptive_trim' in str(byz):
        param_list = byz(device, lr, param_list, old_direction, cmax, fs_min, fs_max, weight)
    else:
        param_list = byz(device, lr, param_list, cmax)  # non-adaptive attack
    flip_local = torch.zeros(len(param_list)).to(device)  # flip-score vector
    penalty = 1.0 - 2 * cmax / len(param_list)
    reward = 1.0 - penalty

    ##Computing flip-score
    for i in range(len(param_list)):
        direction = torch.sign(param_list[i])
        flip = torch.sign(direction * (direction - old_direction.reshape(-1)))
        flip_local[i] = torch.sum(flip * (param_list[i] ** 2))
        del direction, flip

    # updating suspicion-score
    argsorted = torch.argsort(flip_local).to(device)
    if (cmax > 0):
        susp[argsorted[cmax:-cmax]] = susp[argsorted[cmax:-cmax]] + reward
        susp[argsorted[:cmax]] = susp[argsorted[:cmax]] - penalty
        susp[argsorted[-cmax:]] = susp[argsorted[-cmax:]] - penalty
    argsorted = torch.argsort(susp)

    # updating weights
    weights = torch.exp(susp) / torch.sum(torch.exp(susp))
    global_params = torch.matmul(torch.transpose(param_list, 0, 1), weights.reshape(-1, 1))
    global_direction = torch.sign(global_params)

    # updating parameters
    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += global_params[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del param_list, global_params

    return net, global_direction, susp, flip_local, weights


##FEDSGD - weighted mean aggregation weighed by their data size
def FEDSGD(device, byz, lr, grad_list, net, nbyz, wts):
    start = time.time()
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, nbyz)  # , old_direction)

    global_params = torch.matmul(torch.transpose(param_list, 0, 1), wts.reshape(-1, 1))

    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += global_params[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del param_list, global_params
    # print (time.time()-start)
    return net


##FoolsGold
def foolsgold(device, byz, lr, grad_list, net, nbyz):
    start = time.time()
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, nbyz)
    num_workers = len(param_list)
    cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6).to(device)
    cs = torch.zeros((num_workers, num_workers)).to(device)
    for i in range(num_workers):
        for j in range(i):
            ## compute cosine similarity
            cs[i, j] = cos(param_list[i], param_list[j])
            cs[j, i] = cs[i, j]
    ###The foolsgold algorithm implemented below
    v = torch.zeros(num_workers).to(device)
    for i in range(num_workers):
        v[i] = torch.max(cs[i])

    alpha = torch.zeros(num_workers).to(device)
    for i in range(num_workers):
        for j in range(num_workers):
            if (v[j] > v[i]):
                cs[i, j] = cs[i, j] * v[i] / v[j]
        alpha[i] = 1 - torch.max(cs[i])

    alpha[alpha > 1] = 1
    alpha[alpha < 0] = 0
    alpha = alpha / (torch.max(alpha))
    alpha[alpha == 1] = 0.99
    alpha = torch.log(alpha / (1 - alpha)) + 0.5
    alpha[(torch.isinf(alpha) + (alpha > 1))] = 1
    alpha[alpha < 0] = 0
    alpha = alpha / torch.sum(alpha).item()
    global_params = torch.matmul(torch.transpose(param_list, 0, 1), alpha.reshape(-1, 1))
    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += global_params[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del param_list, global_params
    # print(time.time()-start)
    return net, alpha


# FABA
def faba(device, byz, lr, grad_list, net, cmax):
    start = time.time()
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, cmax)
    faba_client_list = np.ones(len(param_list))  # contains the current benign clients
    dist = np.zeros(len(param_list))
    G0 = torch.mean(param_list, dim=0)
    for i in range(cmax):
        for j in range(len(param_list)):
            if faba_client_list[j]:
                dist[j] = torch.norm(G0 - param_list[j]).item()
        outlier = int(np.argmax(dist))
        faba_client_list[outlier] = 0  # outlier removed as suspected
        dist[outlier] = 0
        G0 = (G0 * (len(param_list) - i) - param_list[outlier]) / (len(param_list) - i - 1)  # mean recomputed

    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += G0[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()

    del param_list
    # print(time.time()-start)
    return net, faba_client_list


# KRUM aggregation
def krum(device, byz, lr, grad_list, net, cmax):
    start = time.time()
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, cmax)
    k = len(param_list) - cmax - 2
    # Computing distance between every pair of clients
    dist = torch.zeros((len(param_list), len(param_list))).to(device)
    for i in range(len(param_list)):
        for j in range(i):
            dist[i][j] = torch.norm(param_list[i] - param_list[j])
            dist[j][i] = dist[i][j]
    sorted_dist = torch.sort(dist)
    sum_dist = torch.sum(sorted_dist[0][:, :k + 1], axis=1)
    model_selected = torch.argmin(sum_dist).item()
    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += param_list[model_selected][idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del param_list
    # print (time.time()-start)
    return net


###FLTRUST aggregation
def fltrust(device, byz, lr, grad_list, net, nbyz):
    start = time.time()
    cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    # Client 1 acts as the root dataset holder
    server_params = param_list[0]
    server_norm = torch.norm(server_params)
    param_list = (param_list[1:])  # [np.random.permutation(tau)]
    param_list = byz(device, lr, param_list, nbyz)

    # The FLTRUST algorithm
    ts = torch.zeros(len(param_list), device=device)
    for i in range(len(param_list)):
        ts[i] = torch.clamp(cos(server_params, param_list[i]), min=0.0)
        norm = torch.norm(param_list[i]).clamp_min(1e-12)
        param_list[i] = (server_norm / norm) * param_list[i] * ts[i]
    denom = torch.sum(ts).clamp_min(1e-12)
    global_params = torch.sum(param_list, dim=0) / denom
    del param_list
    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += global_params[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del global_params
    # print(time.time()-start)
    return net, ts


# TRIMMED MEAN
def trim(device, byz, lr, grad_list, net, cmax):
    start = time.time()
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, cmax)
    # Sorting every parameter
    sorted_array = torch.sort(param_list, axis=0)
    # Trimmin the ends
    trimmed = torch.mean(sorted_array[0][cmax:len(param_list) - cmax, :], axis=0)

    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += trimmed[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()

    del param_list, sorted_array, trimmed
    # print(time.time()-start)
    return net


# MEDIAN aggregation
def median(device, byz, lr, grad_list, net, cmax):
    param_list = torch.stack([(torch.cat([xx.reshape((-1)) for xx in x], dim=0)).squeeze(0) for x in grad_list])
    param_list = byz(device, lr, param_list, cmax)
    sorted_array = torch.sort(param_list, axis=0)
    if (len(param_list) % 2 == 1):
        med = sorted_array[0][int(len(param_list) / 2), :]
    else:
        med = (sorted_array[0][int(len(param_list) / 2) - 1, :] + sorted_array[0][int(len(param_list) / 2), :]) / 2

    with torch.no_grad():
        idx = 0
        for j, (param) in enumerate(net.named_parameters()):
            if param[1].requires_grad:
                param[1].data += med[idx:(idx + param[1].nelement())].reshape(param[1].shape)
                idx += param[1].nelement()
    del param_list, sorted_array
    return net


import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from torch.nn.utils import parameters_to_vector
import torch.nn.functional as F


def process_grad(grad):
    if grad is None:
        return None
    if isinstance(grad, list):
        return torch.cat([g.flatten() for g in grad]).cpu()
    elif isinstance(grad, torch.Tensor):
        return grad.flatten().cpu()
    else:
        raise TypeError(f"Unsupported gradient type: {type(grad)}")


def cosine_medoid(param_list):
    normalized_params = F.normalize(param_list, p=2, dim=1)
    cosine_similarity = torch.mm(normalized_params, normalized_params.t())
    similarity_sums = cosine_similarity.sum(dim=1)
    medoid_index = torch.argmax(similarity_sums)
    return param_list[medoid_index]


def clustering_based(client_features, grad_list, net, K=9, max_iters=20, eps=1e-6, visualize=False):
    num_clients = client_features.shape[0]
    assert len(grad_list) == num_clients, "Client count mismatch"
    device = next(net.parameters()).device

    indices = torch.randperm(num_clients)[:K]
    centroids = client_features[indices].to(device)

    for _ in range(max_iters):
        distances = torch.cdist(client_features.to(device), centroids)
        labels = torch.argmin(distances, dim=1)

        new_centroids = []
        for k in range(K):
            mask = (labels == k).to(client_features.device)
            if mask.any():
                new_centroids.append(client_features[mask].mean(dim=0).to(device))
            else:
                new_centroids.append(centroids[k])
        new_centroids = torch.stack(new_centroids).to(device)

        if torch.allclose(centroids, new_centroids, atol=eps):
            break
        centroids = new_centroids

    cluster_info = []
    for k in range(K):
        clients = torch.nonzero(labels == k).squeeze().tolist()
        clients = [clients] if isinstance(clients, int) else clients
        if clients:
            cluster_info.append({"indices": clients, "size": len(clients)})

    if not cluster_info:
        print("Warning: all clusters are empty; skipping update")
        return net

    if visualize:
        plt.figure(figsize=(18, 6))

        plt.subplot(1, 3, 1)
        features_np = client_features.cpu().numpy()
        pca = PCA(n_components=2)
        features_2d = pca.fit_transform(features_np)

        labels_np = labels.cpu().numpy()
        for k in range(K):
            mask = labels_np == k
            if np.any(mask):
                plt.scatter(features_2d[mask, 0], features_2d[mask, 1], alpha=0.6, label=f'Cluster {k}')

        centroids_np = centroids.cpu().numpy()
        centroids_2d = pca.transform(centroids_np)
        plt.scatter(centroids_2d[:, 0], centroids_2d[:, 1], marker='X', s=200, c='black', label='Centroids')
        plt.title('Feature Space Clustering')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.legend()

        plt.subplot(1, 3, 2)
        cluster_sizes = [info['size'] for info in cluster_info]
        plt.bar(range(len(cluster_sizes)), cluster_sizes)
        plt.title('Cluster Size Distribution')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Clients')

        plt.subplot(1, 3, 3)
        processed_grads = [process_grad(g) for g in grad_list]
        processed_grads = [g for g in processed_grads if g is not None]
        if len(processed_grads) >= 2:
            grad_matrix = torch.stack(processed_grads)
            similarity = F.cosine_similarity(grad_matrix.unsqueeze(1),
                                             grad_matrix.unsqueeze(0),
                                             dim=2)
            plt.imshow(similarity.cpu().numpy(), cmap='viridis', vmin=0, vmax=1)
            plt.colorbar()
            plt.title('Client Gradient Similarity')
            plt.xlabel('Client ID')
            plt.ylabel('Client ID')
        else:
            plt.text(0.3, 0.5, 'Not enough gradients', fontsize=12)

        plt.tight_layout()
        plt.show()

    processed_grads = []
    for grad in grad_list:
        pg = process_grad(grad)
        if pg is not None:
            processed_grads.append(pg.to(device))

    cluster_reps = []
    cluster_weights = []
    for info in cluster_info:
        cluster_grads = [processed_grads[i] for i in info["indices"] if i < len(processed_grads)]
        if not cluster_grads:
            continue

        param_stack = torch.stack(cluster_grads)
        rep = cosine_medoid(param_stack)
        cluster_reps.append(rep)
        cluster_weights.append(info["size"])

    if not cluster_reps:
        print("Warning: no valid representative params; skipping update")
        return net

    weights = torch.tensor(cluster_weights, dtype=torch.float32, device=device) + eps
    weights /= weights.sum()

    global_update = torch.sum(
        torch.stack(cluster_reps) * weights.view(-1, 1),
        dim=0
    )

    def vector_to_params(vector, parameters):
        offset = 0
        for param in parameters:
            param.data.copy_(vector[offset:offset + param.numel()].view(param.size()))
            offset += param.numel()
    current_params = parameters_to_vector(net.parameters()).to(device)
    updated_params = current_params + global_update
    vector_to_params(updated_params, net.parameters())

    return net
