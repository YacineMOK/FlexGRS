import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

class Aggregator(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float, aggregator_type: str ="bi-interaction"):
        super(Aggregator, self).__init__()
        # attributes
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.aggregator_type = aggregator_type

        # regularization + activation
        self.message_dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU()
        self.linear1, self.linear2 = nn.Linear(self.in_dim, self.out_dim), nn.Linear(self.in_dim, self.out_dim)
        nn.init.xavier_uniform_(self.linear1.weight) # Xavier is a good initializer
        nn.init.xavier_uniform_(self.linear1.weight)

    def forward(self, ego_embeddings: Tensor, A_in: Tensor):
        """_summary_

        Args:
            ego_embeddigs (Tensor): (U/G+I, in_dim)
            A_in (torch.sparse.FloatTensor): (2*U+I, 2*U+I)
        """

        # OneHop AGG Embedding
        side_embeddings = torch.matmul(A_in, ego_embeddings)
        # W1
        sum_embeddings = self.activation(self.linear1(ego_embeddings + side_embeddings))
        # W2
        bi_embeddings = self.activation(self.linear2(ego_embeddings * side_embeddings))
        # MESSAGE
        embeddings = bi_embeddings + sum_embeddings

        # Dropout to prevent overfitting
        embeddings = self.message_dropout(embeddings)

        # normalize final prop. embedding
        embeddings = F.normalize(embeddings, p=2, dim=-1)

        return embeddings


    
class ShiftAwareEmbedding(nn.Module):
    def __init__(self, n_users, n_entities, dim, transformation='vector', lambda_reg=1e-4):
        super().__init__()
        self.n_users = n_users
        self.n_entities = n_entities
        self.dim = dim
        self.size = 2 * self.n_users + self.n_entities
        self.lambda_reg = lambda_reg
        self.transformation = transformation

        # embeddings layers
        self.user_embeddings = nn.Embedding(self.n_users, dim)
        self.entity_embeddings = nn.Embedding(self.n_entities, dim) #
        nn.init.xavier_uniform_(self.user_embeddings.weight)
        nn.init.xavier_uniform_(self.entity_embeddings.weight)

        # transformation layer
        self.user_transformation_layer = nn.Embedding(self.n_users, dim)
        if self.transformation == 'matrix':
            self.user_transformation_layer = nn.Embedding(self.n_users, dim * dim)
            self._initialize_transformation_matrices()
        else:
            self.user_transformation_layer.weight.data = torch.full_like(self.user_transformation_layer.weight, 1)

        assert self.user_transformation_layer.weight.requires_grad == True
        
    def _initialize_transformation_matrices(self):
        for i in range(self.n_users):
            identity_matrix = torch.eye(self.user_embeddings.embedding_dim)
            self.user_transformation_layer.weight.data[i] = identity_matrix.view(-1)

    def forward(self, indices, context='full'):
        if context=='individual':
            mask_transformed_user = (indices >= self.n_users) & (indices < 2 * self.n_users)
            assert sum(mask_transformed_user) == 0

            # Create a tensor of zeros for embeddings
            embeddings = torch.zeros(indices.shape[0], self.user_embeddings.embedding_dim).to(indices.device)

            # Mask for user embeddings, user_group_embeddings, item+entity embeddins
            mask_user = (indices >= 0) & (indices < self.n_users)
            mask_entity = (indices >= 2 * self.n_users) & (indices < 2 * self.n_users + self.n_entities)
            # For user embeddings
            embeddings[mask_user] = self.user_embeddings(indices[mask_user])
            entity_indices = indices[mask_entity] - 2 * self.n_users
            embeddings[mask_entity] = self.entity_embeddings(entity_indices)
        
        if context=='group':
            mask_user = (indices >= 0) & (indices < self.n_users)
            assert sum(mask_user) == 0

            # Create a tensor of zeros for embeddings
            embeddings = torch.zeros(indices.shape[0], self.user_embeddings.embedding_dim).to(indices.device)

            # Mask for user embeddings, user_group_embeddings, item+entity embeddins
            mask_transformed_user = (indices >= self.n_users) & (indices < 2 * self.n_users)
            mask_entity = (indices >= 2 * self.n_users) & (indices < 2 * self.n_users + self.n_entities)
            entity_indices = indices[mask_entity] - 2 * self.n_users

            # For transformed user embeddings
            user_indices = indices[mask_transformed_user] - self.n_users  
            embeddings[mask_entity] = self.entity_embeddings(entity_indices)

            # Disable gradient computation for user embeddings in this context
            user_embeddings_no_grad = ...
            with torch.no_grad():
                user_embeddings_no_grad = self.user_embeddings(user_indices)
            if self.transformation == 'vector':
                embeddings[mask_transformed_user] = F.normalize(self.user_transformation_layer(user_indices) * user_embeddings_no_grad, p=2, dim=-1)
            else: 
                embeddings[mask_transformed_user] = torch.bmm(user_embeddings_no_grad.unsqueeze(1), self.user_transformation_layer(user_indices).view(-1, self.dim, self.dim)).squeeze(1)
        if context=='full':
            # Create a tensor of zeros for embeddings
            embeddings = torch.zeros(indices.shape[0], self.user_embeddings.embedding_dim).to(indices.device)

            # Mask for user embeddings, user_group_embeddings, item+entity embeddins
            mask_user = (indices >= 0) & (indices < self.n_users)
            mask_transformed_user = (indices >= self.n_users) & (indices < 2 * self.n_users)
            mask_entity = (indices >= 2 * self.n_users) & (indices < 2 * self.n_users + self.n_entities)

            embeddings[mask_user] = self.user_embeddings(indices[mask_user])

            user_indices = indices[mask_transformed_user] - self.n_users
            user_embeddings_no_grad = ...
            with torch.no_grad():
                user_embeddings_no_grad = self.user_embeddings(user_indices)
            if self.transformation == 'vector':
                embeddings[mask_transformed_user] = F.normalize(self.user_transformation_layer(user_indices) * user_embeddings_no_grad, p=2, dim=-1)
            else: 
                embeddings[mask_transformed_user] = torch.bmm(user_embeddings_no_grad.unsqueeze(1), self.user_transformation_layer(user_indices).view(-1, self.dim, self.dim)).squeeze(1)
            entity_indices = indices[mask_entity] - 2 * self.n_users
            embeddings[mask_entity] = self.entity_embeddings(entity_indices)
        return embeddings
    
    def frobenius_norm(self):
        identity_matrix = torch.eye(self.user_embeddings.embedding_dim, device=self.user_transformation_layer.weight.device)
        
        # Initialize a tensor to accumulate the Frobenius norms for each user
        frobenius_norms = 0
        
        # Iterate through all users and compute the Frobenius norm for each transformation matrix
        for i in range(self.n_users):
            transformation_matrix = self.user_transformation_layer.weight[i].view(self.user_embeddings.embedding_dim, self.user_embeddings.embedding_dim)
            diff = transformation_matrix - identity_matrix
            frobenius_norms += torch.norm(diff, p='fro')  # Accumulate the Frobenius norms

        return frobenius_norms
    
    def normalize_init_emb(self):
        """do not normalize modulation vectors
        """
        self.user_embeddings.weight.data = F.normalize(self.user_embeddings.weight, p=2, dim=-1)
        self.entity_embeddings.weight.data = F.normalize(self.entity_embeddings.weight, p=2, dim=-1)
        # self.user_transformation_layer.weight.data = F.normalize(self.user_transformation_layer.weight, p=2, dim=-1)


    def regs(self):
        """
        L2 regularization to encourage sparsity of deviation from ones.
        """
        if self.transformation == 'vector':
            return self.lambda_reg * F.mse_loss(self.user_transformation_layer.weight, torch.ones_like(self.user_transformation_layer.weight)) # L2
            # return self.lambda_reg * torch.abs(context_vectors - 1.0).sum() # L1 regs
        if self.transformation == 'matrix':
            return self.lambda_reg * self.frobenius_norm()


class FlexGRS(nn.Module):
    def __init__(self, n_users: int, n_entities:int , n_relations: int, entity_emb_dim: int, relation_emb_dim: int, GNN_args, pretrain: bool =False, A_in: Tensor =None, loss='logsigmoid', margin=1.5, group_aware_regs=1e-1, transformation='vector'):
        """Constructor for FlexGRS 

        Args:
            n_users (int): number of users
            n_entities (int): number of entities (= number of items + number of other entities in the KG)
            n_relations (int): number of relation types that appear in the CKG (KG + 2 for individual_interaction and group_member_interaction relations)
            entity_emb_dim (int): entity embedding dimension
            relation_emb_dim (int): relation embedding dimension
            GNN_args (?): GNN arguments
            pretrain (bool, optional): If set on True, load pretrained embeddings. Defaults to False.
            A_in (Tensor, optional): Attention matrix. If passed, it loads the (init) tensor. Defaults to None - to be created from scratch.
        """
        super(FlexGRS, self).__init__()
        # Attributes
        self.n_users = n_users
        self.n_entities, self.entity_emb_dim = n_entities, entity_emb_dim
        self.n_relations, self.relation_emb_dim = n_relations, relation_emb_dim
         
        self.kg_l2loss_lambda = eval(GNN_args.regs)[0]
        self.rec_l2loss_lambda = eval(GNN_args.regs)[1]
        self.group_aware_regs = eval(GNN_args.regs)[2]

        # Embedding vectors (to learn)
        # self.entity_user_user_embeddings = nn.Embedding(self.n_users + self.n_users + self.n_entities, self.entity_emb_dim)
        self.entity_user_user_embeddings = ShiftAwareEmbedding(self.n_users, self.n_entities, self.entity_emb_dim, lambda_reg=self.group_aware_regs, transformation=transformation)
        self.relation_embeddings = nn.Embedding(self.n_relations, self.relation_emb_dim)

        # TransR projection matrices (to learn)
        self.transR_Matrices = nn.Parameter(torch.Tensor(self.n_relations, self.entity_emb_dim, self.relation_emb_dim))

        # GAT architecture
        self.layers_dim_list = [self.entity_emb_dim] + eval(GNN_args.layers)
        self.mess_dropout = eval(GNN_args.mess_dropout)
        self.n_layers = len(eval(GNN_args.layers))

        # GAT Aggregator/Layers (to learn)
        self.aggregator_layers = nn.ModuleList()
        for k in range(self.n_layers):
            self.aggregator_layers.append(Aggregator(self.layers_dim_list[k], self.layers_dim_list[k + 1], self.mess_dropout[k], 'bi-interaction'))
        # Attention matrix (to update)
        self.A_in = nn.Parameter(torch.sparse.FloatTensor(self.n_users + self.n_entities, self.n_users + self.n_entities))
        if A_in is not None:
            self.A_in.data = A_in
        self.A_in.requires_grad = False # we do not learn this matrix, we update it manually while learning entity embeddings

        ###### INITIALISE PARAMETERS ######
        ### TODO pretrain
        # if pretrain:
        #     ...
        # ### TODO not_pretrain
        # else:
        #     print('no pretrain embs')
            
        nn.init.xavier_uniform_(self.relation_embeddings.weight)
        nn.init.xavier_uniform_(self.transR_Matrices)
    
    def normalize_init_emb(self):
        self.entity_user_user_embeddings.normalize_init_emb()

    def L2_regs(self, x: Tensor):
        """_summary_

        Args:
            x (torch.Tensor): A tensor (embedding, parameter, ...)

        Returns:
            Tensor: L2 Regularization result with ``margin=self.rec_l2loss_lambda``
        """
        return torch.mean(torch.sum(torch.pow(x, 2), dim=1, keepdim=False) / 2.)
    
    ##### RECOMMENDATION (GNN) METHODS 
    def get_ego_embs(self) -> Tensor:
        
        return self.entity_user_user_embeddings(torch.arange(self.entity_user_user_embeddings.size).to('cuda'))

    def gnn_emb_propagation(self) -> Tensor:
        """Method that performs GNN embedding propagation

        Returns:
            torch.Tensor: All embeddings after performing ``self.n_layers`` propagations
        """
        ego_embed = self.get_ego_embs()
        # assert ego_embed.shape == self.entity_user_user_embeddings.weight.shape

        all_embed = [ego_embed]

        for _ , layer in enumerate(self.aggregator_layers):
            ego_embed = layer(ego_embed, self.A_in)
            norm_embed = F.normalize(ego_embed, p=2, dim=1)
            all_embed.append(norm_embed)

        all_embed = torch.cat(all_embed, dim=1)         # (n_users + n_users + n_entities, concat_dim)
        all_embed = F.normalize(all_embed, p=2, dim=-1) 
        return all_embed
    
    def recommendation_loss(self, user_ids: Tensor, item_pos_ids: Tensor, item_neg_ids: Tensor) -> Tensor:
        """Method that computes the recommendation (collaborative filtering) contrastive BPR loss.

        Args:
            user_ids (Tensor): Tensor of user indices.
            item_pos_ids (Tensor): [SHIFTED with 2*n_users] Tensors of positive items (observed interactions).
            item_neg_ids (Tensor): [SHIFTED with 2*n_users] Tensors of negative items (unobserved interactions).

        Returns:
            Tensor (float value): The BPR + Regularization loss 
        """

        # Embedding propagation 
        all_embed = self.gnn_emb_propagation()
        # print(f'All_emb after propa::::size={all_embed.shape}')
        user_embed = all_embed[user_ids]
        item_pos_embed = all_embed[item_pos_ids]
        item_neg_embed = all_embed[item_neg_ids] 

        # Compute positive and negative scores
        pos_score = torch.sum(user_embed * item_pos_embed, dim=1)
        neg_score  = torch.sum(user_embed * item_neg_embed, dim=1)

        # print(f"pos_score={pos_score}")
        # print(f"neg_score={neg_score}")

        # Contrastive loss function -- BPR loss
        rec_loss = -1. * F.logsigmoid(pos_score - neg_score)
        # print(f"rec_loss={rec_loss}")

        rec_loss = torch.mean(rec_loss)
        # print(f"mean_rec_loss={rec_loss}")

        # Regularization
        l2_loss = self.L2_regs(user_embed) + self.L2_regs(item_pos_embed) + self.L2_regs(item_neg_embed)
        group_awara_loss = self.entity_user_user_embeddings.regs()

        # print(f"RecLoss={rec_loss}\nL2_loss={l2_loss}\nL2Margin={self.rec_l2loss_lambda}")
        loss = rec_loss + self.rec_l2loss_lambda * l2_loss + group_awara_loss
        return loss

    ##### STRUCTURAL (KGE) METHOD
    def kge_loss(self, pos_h: Tensor, neg_h: Tensor, r: Tensor, pos_t: Tensor, neg_t: Tensor) -> Tensor:
        """Method that computes the structural (KGE: TransR) contrastive logistic loss

        Args:
            pos_h (Tensor): Tensors of positive items that appear at head position in the CKG
            neg_h (Tensor): Tensors of negative items that does not appear at head position in the CKG
            r (Tensor): Tensors of relation items
            pos_t (Tensor): Tensors of positive items that appear at tail position in the CKG
            neg_t (Tensor): Tensors of negative items that does not appear at tail position in the CKG

        Returns:
            Tensor (float value): The + Regularization loss 
        """
        r_embed = self.relation_embeddings(r)                                                # (kg_batch_size, relation_dim)
        W_r = self.transR_Matrices[r]
        pos_h_embed = self.entity_user_user_embeddings(pos_h)                                     # (kg_batch_size, embed_dim)
        neg_h_embed = self.entity_user_user_embeddings(neg_h)                                     # (kg_batch_size, embed_dim)
        
        pos_t_embed = self.entity_user_user_embeddings(pos_t)                                     # (kg_batch_size, embed_dim)
        neg_t_embed = self.entity_user_user_embeddings(neg_t)                                     # (kg_batch_size, embed_dim)
        r_mul_pos_h = torch.bmm(pos_h_embed.unsqueeze(1), W_r).squeeze(1)               # (kg_batch_size, relation_dim)
        r_mul_neg_h = torch.bmm(neg_h_embed.unsqueeze(1), W_r).squeeze(1)               # (kg_batch_size, relation_dim)
        r_mul_pos_t = torch.bmm(pos_t_embed.unsqueeze(1), W_r).squeeze(1)               # (kg_batch_size, relation_dim)
        r_mul_neg_t = torch.bmm(neg_t_embed.unsqueeze(1), W_r).squeeze(1)               # (kg_batch_size, relation_dim)

        # Compute positive and negative scores
        pos_score = torch.sum(torch.pow(r_mul_pos_h + r_embed - r_mul_pos_t, 2), dim=1)     # (kg_batch_size)
        neg_score = torch.sum(torch.pow(r_mul_neg_h + r_embed - r_mul_neg_t, 2), dim=1)     # (kg_batch_size)

        # Equation (2)
        # kg_loss = F.softplus(pos_score - neg_score)
        kg_loss = -1. * F.logsigmoid(pos_score - neg_score)
        kg_loss = torch.mean(kg_loss)
        group_awara_loss = self.entity_user_user_embeddings.regs()

        l2_loss = self.L2_regs(r_mul_pos_h) + self.L2_regs(r_mul_neg_h) + self.L2_regs(r_embed) + self.L2_regs(r_mul_pos_t) + self.L2_regs(r_mul_neg_t)
        loss = kg_loss + self.kg_l2loss_lambda * l2_loss + group_awara_loss
        return loss

    ##### Attention matrix updates
    def update_attention_batch(self, h_list: Tensor, t_list: Tensor, r_idx: Tensor) -> Tensor:
        """Method that computes the Knowledge-aware Attention

        Args:
            h_list (Tensor): Tensor of indices of head entities in the CKG.
            t_list (Tensor): Tensor of indices of relation types in the CKG.
            r_idx (Tensor): Tensor of indices of tail entities in the CKG.

        Returns:
            Tensor: Equation 4 in KGAT paper - Knowledge-aware Attention score for a set of triplets 
        """
        r_embed = self.relation_embeddings.weight[r_idx]
        W_r = self.transR_Matrices[r_idx]

        # h_embed = self.entity_user_user_embeddings.weight[h_list]
        # t_embed = self.entity_user_user_embeddings.weight[t_list]
        h_embed = self.entity_user_user_embeddings(h_list)
        t_embed = self.entity_user_user_embeddings(t_list)

        # Knowledge-aware Attention
        r_mul_h = torch.matmul(h_embed, W_r)
        r_mul_t = torch.matmul(t_embed, W_r)
        v_list = torch.sum(r_mul_t * torch.tanh(r_mul_h + r_embed), dim=1)
        return v_list

    def update_attention(self, h_list, t_list, r_list, relations):
        device = self.A_in.device

        rows = []
        cols = []
        values = []

        for r_idx in relations:
            index_list = torch.where(r_list == r_idx)
            batch_h_list = h_list[index_list]
            batch_t_list = t_list[index_list]

            batch_v_list = self.update_attention_batch(batch_h_list, batch_t_list, r_idx)
            rows.append(batch_h_list)
            cols.append(batch_t_list)
            values.append(batch_v_list)

        rows = torch.cat(rows)
        cols = torch.cat(cols)
        values = torch.cat(values)

        indices = torch.stack([rows, cols])
        shape = self.A_in.shape
        A_in = torch.sparse.FloatTensor(indices, values, torch.Size(shape))
        A_in = torch.sparse.softmax(A_in.cpu(), dim=1)
        self.A_in.data = A_in.to(device)

    ##### FlexGRS predictive/scoring methods 
    def score(self, user_ids: Tensor, item_ids: Tensor) -> Tensor:
        """Predicts the matching score for a list of user x item IDs.

        Args:
            user_ids (Tensor): Tensor of user indices.
            item_ids (Tensor): [SHIFTED by 2*n_users] Tensor of item indices.

        Returns:
            Tensor: Tensor of scores
        """
        # Perform GNN propagation and then looks up the 
        all_embed = self.gnn_emb_propagation()           # (n_users + n_users + n_entities, concat_dim)
        user_embed = all_embed[user_ids]                # (n_users, concat_dim)
        item_embed = all_embed[item_ids]                # (n_items, concat_dim)

        # Computes score for both views        
        score_res = torch.matmul(user_embed, item_embed.transpose(0, 1))    # (n_users, n_items)

        return score_res
        
    def predict(self, user_ids: Tensor, item_ids: Tensor) -> Tensor:
        """Method that computes the matching score between both user views (individual and group member) and items

        Args:
            user_ids (Tensor): Tensor of user indices.
            item_ids (Tensor): Tensor of item indices.

        Returns:
            Tensor: Individual and Groupmember scores
        """
        # Perform GNN propagation and then looks up the 
        all_embed = self.gnn_emb_propagation()           # (n_users + n_users + n_entities, concat_dim)
        user_individual_embed = all_embed[user_ids]                # (n_users, concat_dim)
        user_group_member_embed = all_embed[user_ids+self.n_users]                # (n_users, concat_dim)
        item_embed = all_embed[item_ids]                # (n_items, concat_dim)

        # Computes score for both views        
        individual_score_res = torch.matmul(user_individual_embed, item_embed.transpose(0, 1))    # (n_users, n_items)
        group_member_score_res = torch.matmul(user_group_member_embed, item_embed.transpose(0, 1))    # (n_users, n_items)

        return individual_score_res, group_member_score_res
    
    ##### FlexGRS FORWARD 
    def forward(self, *input, mode):
        """Method implementing the forward pass

        Args:
            mode (str): From ['train_gnn', 'train_kge', 'score', 'predict']

        Returns:
            _type_: _description_
        """
        if mode == 'train_gnn':
            return self.recommendation_loss(*input)
        if mode == 'train_kge':
            return self.kge_loss(*input)
        if mode == 'update_att':
            return self.update_attention(*input)
        if mode == 'score':
            return self.score(*input)
        if mode == 'predict':
            return self.predict(*input)