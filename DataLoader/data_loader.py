import os
import sys
import time
import random
import collections

import torch
import scipy.sparse as sp
import numpy as np
import pandas as pd
from torchkge.data_structures import KnowledgeGraph


parent_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_folder)
from utils.kg_manip import load_interactions_from_txt, load_kg

class DataLoaderFlexGRS(object):
    def __init__(self, dataset_name:str, path:str = "./Data/", setting = None, inverse: bool = False, batch_cf=10, n_items=None):
    
        # --- loading attributes
        self.inverse = inverse # If for each (h,r,t) triplet create a symmetric/inverse (t,r,h) triplet
        self.dataset_name = dataset_name
        self.n_items = int(n_items)
        self.DATA_PATH = path
        self.SETTING = setting
        self.laplacian_type = 'symmetric'
        self.all_data, self.data_information = {}, {}
        # Load data + statistics (without concatenation/stack)
        self._load_interactions()
        self._load_kg()
        self._load_statistics()

        # Build CKG
        self.CF, self.CF_test, self.CKG = self._construct_CF_CKG()
        self.user_train_dict, self.user_test_dict = self._from_triplets_to_dict()
        assert self.CKG.shape[1] == 3
        assert max(self.CKG[:,1]) + 1 == self.data_information['n_relations'] + 2
        if self.inverse:
            self.CKG = self._inverse_CKG()
        # Build train_relation_dict
        self.train_relation_dict = collections.defaultdict(list)
        for i in range(len(self.CKG)):
            self.train_relation_dict[self.CKG[:, 1][i]].append((self.CKG[:, 0][i], self.CKG[:, 2][i]))
        # # TorchKGE Structure -- so we can batch and sample negative items efficiently
        # self.CKG = self._CKG_TorchKGE_Datastructure() 
        # self.batch_CF_pos, self.batch_CF_neg = self.generate_cf_batch(batch_cf) 

        ### BUILD ATTENTION MATRIX
        self.create_adjacency_dict()
        self.create_laplacian_dict()

    def _load_interactions(self):
        TRAIN_IND = "/train_individual.txt"
        TRAIN_GRP = "/train_group_member.txt"
        TEST_IND = "/test_individual.txt"
        TEST_GRP = "/test_group_member.txt"
        
        path = ...
        if self.SETTING != None:
            path = self.DATA_PATH + self.dataset_name + "/Settings_" + self.SETTING 
        else:
            path = self.DATA_PATH + self.dataset_name 
        # Individual interactions - relation 0
        self.all_data['train_set_individual'] = load_interactions_from_txt(path + TRAIN_IND)
        self.all_data['train_set_individual'] = np.insert(self.all_data['train_set_individual'], 1, 0, axis=1) # add relation 0 which describe "has_interact_alone"  
        self.all_data['test_set_individual'] = load_interactions_from_txt(path + TEST_IND)
        self.all_data['test_set_individual'] = np.insert(self.all_data['test_set_individual'], 1, 0, axis=1) # add relation 0 which describe "has_interact_alone"  

        # Group member interactions - relation 1
        self.all_data['train_set_group_member'] = load_interactions_from_txt(path + TRAIN_GRP)
        self.all_data['train_set_group_member'] = np.insert(self.all_data['train_set_group_member'], 1, 1, axis=1) # add relation 1 which describe "has_interact_in_a_group"  
        
        self.all_data['test_set_group_member'] = load_interactions_from_txt(path + TEST_GRP)
        self.all_data['test_set_group_member'] = np.insert(self.all_data['test_set_group_member'], 1, 1, axis=1) # add relation 1 which describe "has_interact_in_a_group"  

    def _load_kg(self):
        ### KG shared across all settings
        KG = "/kg_final.txt"
        self.all_data['kg_data'] = load_kg(self.DATA_PATH + self.dataset_name + KG)

    def _construct_CF_CKG(self): 
        """Method that builds essential data parts for KGAT. 
        CF, CKG, CF_test

        Returns:
            np.array: a set of triples representing the stack of training interactions and the KG triplets with appropriate remappings
        """
        # user solo interactions - remap item ids
        CKG_1 = self.all_data['train_set_individual'].copy()
        CKG_1[:, 2] += 2 * self.data_information['n_users'] # shift two times the number of users
        
        # user group member interactions - remap user ids and item ids
        CKG_2 = self.all_data['train_set_group_member'].copy()
        CKG_2[:, 0] += self.data_information['n_users'] # shift ONE times the number of users
        CKG_2[:, 2] += 2 * self.data_information['n_users'] # shift two times the number of users

        # KG - remap relation ids + entity ids
        CKG_3  = self.all_data['kg_data'].copy()
        CKG_3[:,1] += 2 # interact_solo & interact_as_a_group_member:
        CKG_3[:, 0] += 2 * self.data_information['n_users'] # shift two times the number of users
        CKG_3[:, 2] += 2 * self.data_information['n_users'] # shift two times the number of users
        
        # Stack
        ### TEST CF
        # user solo interactions - remap item ids
        CKG_1_test = self.all_data['test_set_individual'].copy()
        CKG_1_test[:, 2] += 2 * self.data_information['n_users'] # shift two times the number of users
        
        # user group member interactions - remap user ids and item ids
        CKG_2_test = self.all_data['test_set_group_member'].copy()
        CKG_2_test[:, 0] += self.data_information['n_users'] # shift ONE times the number of users
        CKG_2_test[:, 2] += 2 * self.data_information['n_users'] # shift two times the number of users


        return np.vstack([CKG_1, CKG_2]), np.vstack([CKG_1_test, CKG_2_test]), np.vstack([CKG_1, CKG_2, CKG_3])

    def _inverse_CKG(self):
        """Method that creates symmetrical triplets.

        Returns:
            np.array: Inverse CKG stacked with the loaded CKG
        """
        n_rel = max(self.CKG[:, 1]) + 1
        ckg_copy = self.CKG.copy()
        ckg_copy[:,1] += n_rel
        ckg_copy = ckg_copy[:, [2, 1, 0]]
        return np.vstack([self.CKG, ckg_copy])         

    def _CKG_TorchKGE_Datastructure(self):
        data = {
            'from': self.CKG[:, 0],
            'to': self.CKG[:, 2], 
            'rel':self.CKG[:, 1]
        }

        return KnowledgeGraph(df=pd.DataFrame(data=data))

    def _load_statistics(self):
        """_summary_
        """
        self.data_information['n_users'] = max(max(max(self.all_data['train_set_individual'][:, 0]), max(self.all_data['test_set_individual'][:, 0])), max(max(self.all_data['train_set_group_member'][:, 0]), max(self.all_data['test_set_group_member'][:, 0]))) + 1
        if self.n_items != None:
            self.data_information['n_items'] = self.n_items
        else:
            self.data_information['n_items'] = max(max(max(self.all_data['train_set_individual'][:, 2]), max(self.all_data['test_set_individual'][:, 2])), max(max(self.all_data['train_set_group_member'][:, 2]), max(self.all_data['test_set_group_member'][:, 2]))) + 1
            self.n_items = self.data_information['n_items']
        self.data_information['n_train_individual'], self.data_information['n_train_group_member'] = len(self.all_data['train_set_individual']), len(self.all_data['train_set_group_member']) 
        self.data_information['n_test_individual'], self.data_information['n_test_group_member'] = len(self.all_data['test_set_individual']), len(self.all_data['test_set_group_member']) 
        self.data_information['n_triplets'], self.data_information['n_relations'] = len(self.all_data['kg_data']), max(self.all_data['kg_data'][:,1]) + 1
        self.data_information['n_entities'] = max(max(self.all_data['kg_data'][:, 0]), max(self.all_data['kg_data'][:, 2])) + 1

    def print_data_information(self, logger=None):
        if logger != None:
            logger.info(f"\n--------------------\nDataset information:\n--------------------")
            logger.info(f"\t                 [n_users, n_items] = [{self.data_information['n_users']}, {self.data_information['n_items']}]")
            logger.info(f"\tIndividual-view: [n_train, n_test] = [{self.data_information['n_train_individual']}, {self.data_information['n_test_individual']}]")
            logger.info(f"\tGroup-view:      [n_train, n_test] = [{self.data_information['n_train_group_member']}, {self.data_information['n_test_group_member']}]")
            logger.info(f"\tKnowledge Graph: [n_triplets, n_relations, n_entities] = [{self.data_information['n_triplets']}, {self.data_information['n_relations']}, {self.data_information['n_entities']}]")
        else:
            print(f"--------------------\nDataset information:\n--------------------")
            print(f"\t                 [n_users, n_items] = [{self.data_information['n_users']}, {self.data_information['n_items']}]")
            print(f"\tIndividual-view: [n_train, n_test] = [{self.data_information['n_train_individual']}, {self.data_information['n_test_individual']}]")
            print(f"\tGroup-view:      [n_train, n_test] = [{self.data_information['n_train_group_member']}, {self.data_information['n_test_group_member']}]")
            print(f"\tKnowledge Graph: [n_triplets, n_relations, n_entities] = [{self.data_information['n_triplets']}, {self.data_information['n_relations']}, {self.data_information['n_entities']}]")

    def _from_triplets_to_dict(self):
        res, res_test = collections.defaultdict(list), collections.defaultdict(list)
        for u, _, i in self.CF:
            res[u].append(i)
        for u, _, i in self.CF_test:
            res_test[u].append(i)    
        return res, res_test
    
    def sample_pos_items_for_u(self, user_id, n_sample_pos_items):
        pos_items = self.user_train_dict[user_id]
        n_pos_items = len(pos_items)

        sample_pos_items = []
        while True:
            if len(sample_pos_items) == n_sample_pos_items:
                break

            pos_item_idx = np.random.randint(low=0, high=n_pos_items, size=1)[0]
            pos_item_id = pos_items[pos_item_idx]
            if pos_item_id not in sample_pos_items:
                sample_pos_items.append(pos_item_id)
        return sample_pos_items
   
    def sample_neg_items_for_u(self, user_id, n_sample_neg_items):
        pos_items = self.user_train_dict[user_id]

        sample_neg_items = []

        trial = 100 # in case the user does not have many negative items to sample from 
        while True:
            if len(sample_neg_items) == n_sample_neg_items:
                break

            neg_item_id = np.random.randint(low=2*self.data_information['n_users'], high=2*self.data_information['n_users']+self.n_items, size=1)[0]
            if neg_item_id not in pos_items and (neg_item_id not in sample_neg_items or trial<=0):
                sample_neg_items.append(neg_item_id)
            else:
                trial-=1
        return sample_neg_items

    def generate_cf_batch(self, batch_size, train=True, individual=True):
        exist_users = ...
        if train:
            exist_users = np.array([x for x in self.user_train_dict.keys()])
        else:
            exist_users = np.array([x for x in self.user_test_dict.keys()])
        if individual:
            exist_users = exist_users[exist_users<self.data_information['n_users']]
        else:
            exist_users = exist_users[exist_users>=self.data_information['n_users']]
        
        if batch_size <= len(exist_users):
            batch_user = random.sample(list(exist_users), batch_size)
        else:
            batch_user = [random.choice(list(exist_users)) for _ in range(batch_size)]

        batch_pos_item, batch_neg_item = [], []
        for u in batch_user:
            batch_pos_item += self.sample_pos_items_for_u(u, 1)
            if train:
                batch_neg_item += self.sample_neg_items_for_u(u, 1)

        batch_user = torch.LongTensor(batch_user)
        batch_pos_item = torch.LongTensor(batch_pos_item)
        batch_neg_item = torch.LongTensor(batch_neg_item)
        return batch_user, batch_pos_item, batch_neg_item
        
    def create_adjacency_dict(self):
        """Create an dict of adjacency (sparse/COOrdinate) matrices.
        
        """
        self.n_users_users_entities = 2*self.data_information['n_users'] + self.data_information['n_entities']
        self.adjacency_dict = {}
        for r, ht_list in self.train_relation_dict.items():
            rows = [e[0] for e in ht_list]
            cols = [e[1] for e in ht_list]
            vals = [1] * len(rows)
            adj = sp.coo_matrix((vals, (rows, cols)), shape=(self.n_users_users_entities, self.n_users_users_entities))
            self.adjacency_dict[r] = adj

    def create_laplacian_dict(self):
        def si_norm_laplacian(adj):
            rowsum = np.array(adj.sum(1))
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0
            d_mat_inv = sp.diags(d_inv)
            norm_adj = d_mat_inv.dot(adj)
            return norm_adj.tocoo()
 
        if self.laplacian_type == 'symmetric':
            norm_lap_func = si_norm_laplacian 
        else:
            raise NotImplementedError

        self.laplacian_dict = {}
        for r, adj in self.adjacency_dict.items():
            self.laplacian_dict[r] = norm_lap_func(adj)

        A_in = sum(self.laplacian_dict.values())
        self.A_in = self.convert_coo2tensor(A_in.tocoo())

    def convert_coo2tensor(self, coo):
        values = coo.data
        indices = np.vstack((coo.row, coo.col))

        i = torch.LongTensor(indices)
        v = torch.FloatTensor(values)
        shape = coo.shape
        return torch.sparse.FloatTensor(i, v, torch.Size(shape))
    
    def load_pretrained_data(self):
        """It often happens where you have already pretrained a model to learn an initial embedding for your data. This enables your (bigger) model to converge faster.
        But in this class, implementing this method is not mandatory.
        """
        raise NotImplementedError
    


if __name__ == '__main__':
    data = DataLoaderFlexGRS("ToySet", path="../Data/",inverse=True)
    data.print_data_information()
    a,b = data.generate_cf_batch(10)
    print(f"normal:{a}")
    print(f"broken:{b}")