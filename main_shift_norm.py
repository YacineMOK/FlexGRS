import torch

import random
import logging
import numpy as np
import pandas as pd
from time import time
import torch.nn as nn
from tqdm import tqdm
import torch.optim as optim
from FlexGRS.FlexGRS_Shift_norm import FlexGRS
from utils.metrics import *
from utils.parser import parse_args
from utils.kg_manip import ensureDir
from DataLoader.data_loader import DataLoaderFlexGRS
from torchkge.sampling import BernoulliNegativeSampler
from torchkge.utils import DataLoader
from torchkge.data_structures import KnowledgeGraph

import warnings
# Suppress all warnings
warnings.filterwarnings("ignore")


def save(path, args, epoch, model, optimizer_grp, optimizer_gat, optimizer_kge, loss_cf_ind, loss_cf_mem, loss_kge, metrics=None, Ks=None):
    saving_path = path + "epoch_" + str(epoch) + ".tar"
    to_save = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_grp_state_dict': optimizer_grp.state_dict(),
        'optimizer_gat_state_dict': optimizer_gat.state_dict(),
        'optimizer_kge_state_dict': optimizer_kge.state_dict(),
        'loss_cf_ind': loss_cf_ind,
        'loss_cf_mem': loss_cf_mem,
        'loss_kge': loss_kge,
        f'hit_{Ks[0]}': metrics[Ks[0]]['hit'],
        f'precision_{Ks[0]}': metrics[Ks[0]]['precision'],
        f'recall_{Ks[0]}': metrics[Ks[0]]['recall'],
        f'hit_{Ks[1]}': metrics[Ks[1]]['hit'],
        f'precision_{Ks[1]}': metrics[Ks[1]]['precision'],
        f'recall_{Ks[1]}': metrics[Ks[1]]['recall']

    }
    logger.debug(f"Saved at: {saving_path}")
    torch.save(to_save, saving_path)

def train():
    # GPU / CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using the device {device}.")

    # LoadData
    data = DataLoaderFlexGRS(args.dataset, setting=args.gikr_setting, inverse=args.inverse, n_items=args.n_items)
    data.print_data_information(logger=logger)

    # construct model & optimizer
    model = FlexGRS(
        data.data_information['n_users'], 
        data.data_information['n_entities'], 
        max(data.CKG[:,1])+1, 
        args.ent_emb_kge, args.rel_emb_kge, 
        args, args.pretrain, data.A_in, 
        transformation=args.transformation 
    )
    #TODO: Add pretrain if needed
    model.to(device)
    logger.debug("Model loaded successfully!")    

    gat_optimizer = optim.Adam(model.parameters(), lr=args.learning_rate_gat) 
    grp_optimizer = optim.Adam(model.parameters(), lr=args.learning_rate_grp) 
    kge_optimizer = optim.Adam(model.parameters(), lr=args.learning_rate_kge)

    # initialize metrics
    best_epoch = -1
    best_recall = 0

    Ks = eval(args.Ks)
    k_min,k_max =  min(Ks), max(Ks)

    epoch_list = []
    metrics_list = {k: {'hit': [], 'precision': [], 'recall': []} for k in Ks}

    # train model
    for epoch in range(1, args.n_epoch + 1):
        print(f"EPOCH {epoch}\n-----------")
        logger.info(f"=====Epoch[{epoch}]=====")
        time0 = time()
        model.train()

        
        ##### STEP 1: Train Graph Attention Network Parameters on Collaborative Signals (Interactions - individual and group_memeber)
        # train cf
        time1 = time()
        cf_total_loss_ind, cf_total_loss_mem = 0, 0
        n_cf_batch = len(data.CF) // args.batch_size_gat + 1

        if epoch == 1:
            logger.debug(f"n_batch CF={n_cf_batch}")

        
        logger.debug(f"---CF---")

        #################################
        #### INDIVIDUAL INTERACTIONS ####
        #################################
        logger.debug(f"  - individual interactions")
        for _ in range(1, n_cf_batch // 2):
            gat_optimizer.zero_grad()
            cf_batch_user, cf_batch_pos_item, cf_batch_neg_item = data.generate_cf_batch(args.batch_size_gat, individual=True)
            cf_batch_user = cf_batch_user.to(device)
            cf_batch_pos_item = cf_batch_pos_item.to(device)
            cf_batch_neg_item = cf_batch_neg_item.to(device)
            cf_batch_loss = model.recommendation_loss(cf_batch_user, cf_batch_pos_item, cf_batch_neg_item)
            
            if np.isnan(cf_batch_loss.cpu().detach().numpy()):
                logger.warning("/!\\ Gradient vanished on GNN /!\\ ")

            cf_batch_loss.backward()
            gat_optimizer.step()
            cf_total_loss_ind += cf_batch_loss.item()

            model.normalize_init_emb()

        if args.verbose:
            if (epoch==1) or (epoch%5 == 0):
                logger.info('\t\tCF[ind]: Total Time {:.1f}s | Epoch (Mean) Loss {:.3f}'.format(time() - time1, cf_total_loss_ind / (n_cf_batch//2)))
        
        ###################################
        #### GROUP MEMBER INTERACTIONS ####
        ###################################
        logger.debug(f"  - group-member interactions")
        for _ in range(1, n_cf_batch // 2):
            grp_optimizer.zero_grad()
            cf_batch_user, cf_batch_pos_item, cf_batch_neg_item = data.generate_cf_batch(args.batch_size_gat, individual=False)
            cf_batch_user = cf_batch_user.to(device)
            cf_batch_pos_item = cf_batch_pos_item.to(device)
            cf_batch_neg_item = cf_batch_neg_item.to(device)
            cf_batch_loss = model.recommendation_loss(cf_batch_user, cf_batch_pos_item, cf_batch_neg_item)
            
            if np.isnan(cf_batch_loss.cpu().detach().numpy()):
                logger.warning("/!\\ Gradient vanished on GNN /!\\ ")

            cf_batch_loss.backward()
            grp_optimizer.step()
            cf_total_loss_mem += cf_batch_loss.item()

            model.normalize_init_emb()


        if args.verbose:
            if (epoch==1) or (epoch%5 == 0):
                logger.info('\t\tCF[mem]: Total Time {:.1f}s | Epoch (Mean) Loss {:.3f}'.format(time() - time1, cf_total_loss_mem / (n_cf_batch//2)))

                logger.info('\t\t\tCF[ind+mem] | Epoch (Mean) Loss {:.3f}'.format(((cf_total_loss_ind / (n_cf_batch//2)) + (cf_total_loss_mem / (n_cf_batch//2))/2)))

        ##### STEP 2: Train Knowledge Graph Embedding (TransR) on Collaborative Knowledge Graph
        time2 = time()
        kg_total_loss = 0

        ckg = KnowledgeGraph(pd.DataFrame(data={'from': data.CKG[:, 0], 'to': data.CKG[:,2], 'rel': data.CKG[:,1]}))
        sampler = BernoulliNegativeSampler(ckg)
        dataloader = DataLoader(ckg, batch_size=args.batch_size_kge, use_cuda='all')

        logger.debug(f"---KG---")
        if epoch == 1:
            logger.debug(f"n_batch KGE={len(dataloader)}")
        
        logger.debug(f"  - transR learning")
        for batch in dataloader:
            h, t, r = batch[0], batch[1], batch[2] 
            n_h, n_t = sampler.corrupt_batch(h, t, r)
            h, n_h, t, n_t, r = h.to(device), n_h.to(device), t.to(device), n_t.to(device), r.to(device)
            kg_batch_loss = model.kge_loss(h,n_h, r, t, n_t)

            if np.isnan(kg_batch_loss.cpu().detach().numpy()):
                logger.warning("/!\\ Gradient vanished on KGE /!\\ ")
            
            kg_batch_loss.backward()
            kge_optimizer.step()
            kge_optimizer.zero_grad()
            kg_total_loss += kg_batch_loss.item()

            model.normalize_init_emb()

        
        if args.verbose:
            if (epoch==1) or (epoch%5 == 0):
                logger.info('\t\tKGE: Total Time {:.1f}s | Epoch (Mean) Loss {:.3f}'.format(time() - time2, kg_total_loss/len(dataloader)))

        ##### STEP 3: Update Attention Mechanism
        logger.debug(f"  - update attention matrix")
        logger.debug(f"---Attention---")
        time3 = time()
        h_list = torch.tensor(data.CKG[:,0], dtype=torch.long).to(device)
        t_list = torch.tensor(data.CKG[:,2], dtype=torch.long).to(device)
        r_list = torch.tensor(data.CKG[:,1], dtype=torch.long).to(device)
        relations = list(data.laplacian_dict.keys())
        model.update_attention(h_list, t_list, r_list, relations)
        if args.verbose:
            if (epoch==1) or (epoch%5 == 0):
                logger.info('\t\tUpdate Attention: Total Time {:.1f}s'.format(time() - time3))
                logger.info('\t\tCF + KG Training + A_in Update: Total Time {:.1f}s'.format(time() - time0))


        #### STEP 4: Evaluate FlexGRS on CF task
        logger.debug(f"---Evaluation---")
        if (epoch==1) or (epoch % args.evaluate_step) == 0 or epoch == args.n_epoch:
            time4 = time()
            _, metrics_dict = evaluate(model, data, Ks, device)
            logger.info('\t\tCF Evaluation (ind+mem) | Total Time {:.1f}s | Precision [{:.4f}, {:.4f}], Recall [{:.4f}, {:.4f}], HIT [{:.4f}, {:.4f}]'.format(
                time() - time4, metrics_dict[k_min]['precision'], metrics_dict[k_max]['precision'], metrics_dict[k_min]['recall'], metrics_dict[k_max]['recall'], metrics_dict[k_min]['hit'], metrics_dict[k_max]['hit']))

            epoch_list.append(epoch)
            for k in Ks:
                for m in ['precision', 'recall', 'hit']:
                    metrics_list[k][m].append(metrics_dict[k][m])
        
        if (epoch==1) or (epoch % 1 == 0):
            saving_path = f"./checkpoints/FlexGRS_{args.dataset}/"
            if args.gikr_setting != None:
                saving_path += "Settings_"+args.gikr_setting+"/Entity_emb_"+str(args.ent_emb_kge)+"_Relation_emb_"+str(args.rel_emb_kge)+"/Layers_"+args.layers+"/mess_dropout_"+str(args.mess_dropout)+"/lrkge_"+str(args.learning_rate_kge)+"/lrgat_"+str(args.learning_rate_gat)+"/modulation_"+args.transformation+"/lrgrp_"+str(args.learning_rate_grp)+"/"
            ensureDir(saving_path)
            save(saving_path, args, epoch, model, grp_optimizer, gat_optimizer, kge_optimizer, cf_total_loss_ind/ (n_cf_batch//2), cf_total_loss_mem/ (n_cf_batch//2), kg_total_loss/len(dataloader), metrics_dict, [k_min,k_max])

def evaluate(model, data, Ks, device):
    ...
    # Load test sets
    train_user_dict, test_user_dict = data.user_train_dict.copy(), data.user_test_dict.copy()

    # rescale items
    for key, value_list in train_user_dict.items():
        train_user_dict[key] = [x - 2*data.data_information['n_users'] for x in value_list]
    
    for key, value_list in test_user_dict.items():
        test_user_dict[key] = [x - 2*data.data_information['n_users'] for x in value_list]

    # Load user tests (users that appear in the text)
    user_ids = list(test_user_dict.keys())
    user_ids_batches = [user_ids[i: i + args.batch_size_gat_eval] for i in range(0, len(user_ids), args.batch_size_gat_eval)]
    user_ids_batches = [torch.LongTensor(d) for d in user_ids_batches]

    # Load all items as well
    n_items = data.n_items
    # shifted item_ids
    all_item_ids = torch.arange(2*data.data_information['n_users'], 2*data.data_information['n_users']+n_items, dtype=torch.long).to(device)

    model.eval() # désactiver le dropout

    cf_scores, cf_used_scores = [], [] # cf_used_scores was used when some items are not observed by all users (train and test) 
    metric_names = ['precision', 'recall', 'hit']
    metrics_dict_all = {k: {m: [] for m in metric_names} for k in Ks}
    metrics_dict_used = {k: {m: [] for m in metric_names} for k in Ks}

    with tqdm(total=len(user_ids_batches), desc='Evaluating Iteration') as pbar:
        for batch_user_ids in user_ids_batches:
            batch_user_ids = batch_user_ids.to(device)
            

            ### For all items
            with torch.no_grad():
                batch_scores = model(batch_user_ids, all_item_ids, mode='score')       # (n_batch_users, n_items(that appear in both sets))
            
            batch_scores = batch_scores.cpu()
            batch_metrics = calc_metrics_at_k(batch_scores, train_user_dict, test_user_dict, batch_user_ids.cpu().numpy(), all_item_ids.cpu().numpy(), Ks)

            cf_scores.append(batch_scores.numpy())
            for k in Ks:
                for m in metric_names:
                    metrics_dict_all[k][m].append(batch_metrics[k][m])
            pbar.update(1)

    cf_scores = np.concatenate(cf_scores, axis=0)
    for k in Ks:
        for m in metric_names:
            metrics_dict_all[k][m] = np.concatenate(metrics_dict_all[k][m]).mean()

    # for batch_member_ids in member_ids_batches:
    #     batch_member_ids = batch_member_ids.to(device)
        
    #     ### For used items (only)
    #     with torch.no_grad():
    #         batch_scores = model(batch_member_ids, used_item_ids, mode='predict')       # (n_batch_users, n_items(that appear in both sets))
        
    #     batch_scores = batch_scores.cpu()
    #     batch_metrics = calc_metrics_at_k(batch_scores, train_user_dict, test_user_dict, batch_user_ids.cpu().numpy(), used_item_ids.cpu().numpy(), Ks)

    #     cf_used_scores.append(batch_scores.numpy())
    #     for k in Ks:
    #         for m in metric_names:
    #             metrics_dict_used[k][m].append(batch_metrics[k][m])

    return cf_scores, metrics_dict_all


if __name__ == '__main__':
    args = parse_args()

    saving_path = f"./checkpoints/FlexGRS_{args.dataset}/"
    if args.gikr_setting != None:
        saving_path += "Settings_"+args.gikr_setting+"/Entity_emb_"+str(args.ent_emb_kge)+"_Relation_emb_"+str(args.rel_emb_kge)+"/Layers_"+args.layers+"/mess_dropout_"+str(args.mess_dropout)+"/lrkge_"+str(args.learning_rate_kge)+"/lrgat_"+str(args.learning_rate_gat)+"/modulation_"+args.transformation+"/lrgrp_"+str(args.learning_rate_grp)+"/"
    ensureDir(saving_path)


    # Logger
    logger = logging.getLogger("Dual Recommendation")
    level = "logging." + args.debug
    logger.setLevel(eval(level))
    handler = logging.FileHandler(f"{saving_path}Main_FlexGRS.log", mode="w")
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)



    # seed # To assure reproductibility
    # random.seed(args.seed)
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    # torch.cuda.manual_seed_all(args.seed) 

    ##### TRAININNG PHASE
    train()

    