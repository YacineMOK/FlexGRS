# Import torch library
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_mean_pool, softmax
from torch_geometric.nn import GCNConv
import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Tuple

class KGATDataLoader:
    """DataLoader for KGAG model that handles user interactions, group interactions, 
    group members, and knowledge graph triplets."""
    
    def __init__(self, user_interactions: str, group_interactions: str, 
                 group_members: str, kg_triplets: str, n_items: int, inverse_relations: bool = True):
        """
        Initialize the dataloader by loading all necessary files.
        
        Args:
            user_interactions: Path to user-item interaction file (user_id item_id)
            group_interactions: Path to group-item interaction file (group_id item_id)
            group_members: Path to group members file (group_id user_id user_id ...)
            kg_triplets: Path to KG triplets file (head_id relation_id tail_id)
            n_items: Number of items in the dataset
            inverse_relations: Whether to add inverse relations in KG triplets (default: True) - Usually set to True for GNN models to enable bidirectional message passing.
        """
        self.n_items = n_items
        self.inverse_relations = inverse_relations

        # Load user interactions into sparse matrix
        self.user_interactions, self.n_users = self._load_interactions(user_interactions) # possible values of user ids from 0 to n_users-1, and item ids from 0 to n_items-1
        
        # Load group interactions into sparse matrix
        self.group_interactions, self.n_groups = self._load_interactions(group_interactions) # possible values of group ids from 0 to n_groups-1, and item ids from 0 to n_items-1
        
        # Load group members into dictionary
        self.group_members = self._load_group_members(group_members) # group_id -> list of user_ids
        
        # Load KG triplets into tensor
        self.kg_triplets, self.n_entities, self.n_relations = self._load_kg_triplets(kg_triplets, inverse_relations=inverse_relations) # tensor of shape (3, n_triplets), where each column is (head_id, relation_id, tail_id), and ids are from 0 to n_entities-1 with items included (i.e., item ids are a subset of entity ids going from 0 to n_entities-1) and relation ids from 0 to n_relations-1

        # Create Collaborative Knowledge Graph (CKG)
        self.ckg_triplets, self.n_relations_ckg = self._create_ckg()
        
    def _load_interactions(self, filepath: str):
        """
        Load interaction file and convert to sparse matrix.
        
        Args:
            filepath: Path to interaction file with format "entity_id item_id"
            
        Returns:
            sparse_matrix: Sparse matrix of interactions (n_entities x n_items)
            n_entities: Number of entities (users or groups)
        """
        interactions = []
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    entity_id, item_id = int(parts[0]), int(parts[1])
                    interactions.append((entity_id, item_id))
        
        # Infer number of entities
        n_entities = max([e for e, i in interactions]) + 1
        
        # Create sparse matrix
        rows = [e for e, i in interactions]
        cols = [i for e, i in interactions]
        data = [1] * len(interactions)
        
        sparse_matrix = csr_matrix((data, (rows, cols)), 
                                   shape=(n_entities, self.n_items))
        
        return sparse_matrix, n_entities
    
    def _load_group_members(self, filepath: str):
        """
        Load group members file into dictionary.
        
        Args:
            filepath: Path to group members file with format "group_id user_id user_id ..."
            
        Returns:
            group_members_dict: Dictionary mapping group_id to list of user_ids
        """
        group_members_dict = {}
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    group_id = int(parts[0])
                    user_ids = [int(uid) for uid in parts[1:]]
                    group_members_dict[group_id] = user_ids
        
        return group_members_dict
    
    def _load_kg_triplets(self, filepath: str, inverse_relations: bool = True):
        """
        Load KG triplets file into tensor.
        
        Args:
            filepath: Path to KG triplets file with format "head_id relation_id tail_id"
            inverse_relations: Whether to add inverse relations
            
        Returns:
            kg_tensor: Tensor of shape (3, n_triplets)
            n_entities: Number of entities in the KG
            n_relations: Number of relations (including inverse if applicable)
        """
        triplets = []
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    head_id, relation_id, tail_id = int(parts[0]), int(parts[1]), int(parts[2])
                    triplets.append([head_id, relation_id, tail_id])
        
        # Convert to tensor of shape (3, n_triplets)
        kg_tensor = torch.tensor(triplets, dtype=torch.long).T
        
        # Infer number of entities and relations
        n_entities = max(kg_tensor[0].max().item(), kg_tensor[2].max().item()) + 1
        n_relations = kg_tensor[1].max().item() + 1
        
        if inverse_relations:
            # Add inverse relations
            inverse_triplets = torch.stack([kg_tensor[2], 
                                            kg_tensor[1] + n_relations, 
                                            kg_tensor[0]], dim=0)
            kg_tensor = torch.cat([kg_tensor, inverse_triplets], dim=1)
            n_relations = n_relations * 2  # Double the number of relations
        
        return kg_tensor, n_entities, n_relations
    
    def _create_ckg(self):
        """
        Create Collaborative Knowledge Graph (CKG) by combining KG triplets with user-item interactions.
        
        The CKG shifts entity IDs by n_users to avoid overlap:
        - User IDs: 0 to n_users-1 (unchanged)
        - Entity IDs (including items): n_users to n_users+n_entities-1 (shifted)
        
        Returns:
            ckg_tensor: Tensor of shape (3, n_triplets_ckg) with combined KG and user-item edges
            n_relations_ckg: Total number of relations including user_interact_with relation(s)
        """
        # Shift KG triplet IDs by n_users
        shifted_kg = self.kg_triplets.clone()
        shifted_kg[0] += self.n_users  # Shift head entities
        shifted_kg[2] += self.n_users  # Shift tail entities
        
        # Create user-item interaction triplets
        user_item_triplets = []
        rows, cols = self.user_interactions.nonzero()
        for user_id, item_id in zip(rows, cols):
            # User ID stays the same, item ID is shifted by n_users
            user_item_triplets.append([user_id, self.n_relations, item_id + self.n_users])
        
        user_item_tensor = torch.tensor(user_item_triplets, dtype=torch.long).T
        
        # Combine KG triplets with user-item interactions
        ckg_tensor = torch.cat([shifted_kg, user_item_tensor], dim=1)
        n_relations_ckg = self.n_relations + 1  # Add one relation for user_interact_with
        
        # Add inverse user-item relations if enabled
        if self.inverse_relations:
            # Inverse: item -> user with relation (n_relations + 1)
            inverse_user_item = torch.stack([user_item_tensor[2], 
                                            torch.full((user_item_tensor.shape[1],), n_relations_ckg, dtype=torch.long),
                                            user_item_tensor[0]], dim=0)
            ckg_tensor = torch.cat([ckg_tensor, inverse_user_item], dim=1)
            n_relations_ckg += 1  # Add one more relation for inverse
        
        return ckg_tensor, n_relations_ckg
    def _pad_sets(self, batch_sets: List[torch.Tensor], M: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        batch_sets: list of tensors, each of shape (n_b, d), where n_b can vary
        Returns:
        E: (B, M, d) padded with zeros
        mask: (B, M) 1 for real elements, 0 for padding
        """
        B = len(batch_sets)
        d = batch_sets[0].shape[-1]
        device = batch_sets[0].device
        dtype = batch_sets[0].dtype

        E = torch.zeros((B, M, d), device=device, dtype=dtype)
        mask = torch.zeros((B, M), device=device, dtype=dtype)

        for b, X in enumerate(batch_sets):
            n = min(X.shape[0], M)
            E[b, :n] = X[:n]
            mask[b, :n] = 1.0

        return E, mask
    

class KGAGPropagation(MessagePassing):
    """
    Knowledge Graph Attention Propagation layer.
    
    Implements the propagation rule:
    e_h^{l+1} = sigmoid(W^l · CONCAT(e_h^l, e_{N_h}^l) + b)
    
    where e_{N_h}^l = sum_{(h,r,t)} π(h,r,t) * e_t^l
    and π(h,r,t) = exp(e_h^l * e_r * e_t^l) / sum_{(h,r',t')} exp(e_h^l * e_r' * e_t'^l)
    """
    
    def __init__(self, embedding_dim: int, output_dim: int = None):
        """
        Initialize KG attention propagation layer.
        
        Args:
            embedding_dim: Dimension of entity and relation embeddings
            output_dim: Output dimension (defaults to embedding_dim if None)
        """
        super().__init__(aggr='add')
        
        self.embedding_dim = embedding_dim
        
        # Linear transformation for concatenated embeddings
        if output_dim is None:
            output_dim = embedding_dim
        
        self.lin = nn.Linear(2 * embedding_dim, output_dim, bias=True)
        
        # Initialize parameters
        nn.init.xavier_uniform_(self.lin.weight)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, relation_embeddings: torch.Tensor):
        """
        Forward pass for KG propagation.
        
        Args:
            x: Entity embeddings of shape [num_entities, embedding_dim]
            edge_index: Edge index of shape [3, num_edges] where:
                        - edge_index[0] = head entities (source)
                        - edge_index[1] = relation types
                        - edge_index[2] = tail entities (destination)
            relation_embeddings: Relation embeddings [num_relations, embedding_dim]
                        
        Returns:
            Updated entity embeddings of shape [num_entities, embedding_dim]
        """
        heads, relations, tails = edge_index[0], edge_index[1], edge_index[2]
        
        # Get relation embeddings for each edge
        rel_emb = relation_embeddings[relations]  # [num_edges, embedding_dim]
        
        # Propagate messages from tails to heads
        # Note: PyG MessagePassing uses edge_index[0] as source and edge_index[1] as target
        # So we pass (tails, heads) to make messages flow from tail to head
        edge_index_2d = torch.stack([tails, heads], dim=0)
        
        # Propagate with relation embeddings
        out = self.propagate(edge_index_2d, x=x, rel_emb=rel_emb, size=(x.size(0), x.size(0)))
        
        return out
    
    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, rel_emb: torch.Tensor, 
                index: torch.Tensor, ptr=None, size_i=None):
        """
        Compute messages from neighbors (tails) to central nodes (heads).
        
        Args:
            x_i: Head entity embeddings [num_edges, embedding_dim]
            x_j: Tail entity embeddings [num_edges, embedding_dim]
            rel_emb: Relation embeddings [num_edges, embedding_dim]
            index: Target node indices (heads) for each edge
            
        Returns:
            Weighted tail embeddings [num_edges, embedding_dim]
        """
        # Compute attention scores: π(h,r,t) = exp(e_h * e_r * e_t)
        # Element-wise product of head, relation, and tail embeddings
        scores = (x_i * rel_emb * x_j).sum(dim=-1)  # [num_edges]
        
        # Normalize attention scores per head node using softmax
        attention = softmax(scores, index, ptr, size_i)  # [num_edges]
        
        # Weight tail embeddings by attention scores
        return attention.unsqueeze(-1) * x_j  # [num_edges, embedding_dim]
    
    def update(self, aggr_out: torch.Tensor, x: torch.Tensor):
        """
        Update node embeddings after aggregation.
        
        Args:
            aggr_out: Aggregated neighbor embeddings (e_{N_h}) [num_entities, embedding_dim]
            x: Original entity embeddings (e_h) [num_entities, embedding_dim]
            
        Returns:
            Updated entity embeddings [num_entities, embedding_dim]
        """
        # Concatenate original embedding with aggregated neighbor embedding
        concat = torch.cat([x, aggr_out], dim=-1)  # [num_entities, 2*embedding_dim]
        
        # Apply linear transformation and sigmoid activation
        out = torch.sigmoid(self.lin(concat))  # [num_entities, embedding_dim]
        
        return out

class LeaveOneOutConcatScorer(nn.Module):
    """
    Scores each element in each set:
      out_vec[b,i,:] = W1 e[b,i,:] + W2 concat(others_of_i)

    Shapes:
      E: (B, M, d) - user embeddings
      W1: (d, d)
      W2: (d, d*(M-1))
      item_emb: (B, d) - item embeddings

    Computes scores via matrix multiplication of out_vec with item embeddings.
    """
    def __init__(self, d: int, max_set_size: int):
        super().__init__()
        self.d = d
        self.M = max_set_size
        assert self.M >= 1

        self.W1 = nn.Linear(d, d, bias=True)                 # equivalent to Wc1
        self.W2 = nn.Linear(d * (self.M - 1), d, bias=True)  # equivalent to Wc2

        # Precompute "exclude-self" indices: (M, M-1)
        if self.M > 1:
            idx = []
            for i in range(self.M):
                idx.append([j for j in range(self.M) if j != i])
            self.register_buffer("other_idx", torch.tensor(idx, dtype=torch.long))
        else:
            raise ValueError("max_set_size must be at least 2 for LeaveOneOutConcatScorer.")
    
    def forward(self, E: torch.Tensor, mask: torch.Tensor, item_emb: torch.Tensor):
        """
        E: (B, M, d) padded user embeddings (padding should be zeros)
        mask: (B, M) 1 for real, 0 for padded
        item_emb: (B, d) item embeddings
        Returns:
          out_vec: (B, M, d) - transformed user embeddings
          scores: (B, M) - scores computed via dot product with item embeddings
        """
        B, M, d = E.shape
        assert M == self.M and d == self.d

        # Self term: (B, M, d)
        self_term = self.W1(E)

        # Others concat term
        if self.M == 1:
            context_term = torch.zeros_like(self_term)
        else:
            # Gather others for each i:
            # E[:, other_idx] => (B, M, M-1, d)
            others = E[:, self.other_idx]  # advanced indexing on dim=1
            # Flatten to (B, M, (M-1)*d)
            others_flat = others.reshape(B, M, (M - 1) * d)
            # Apply W2: (B, M, d)
            context_term = self.W2(others_flat)

        out_vec = self_term + context_term

        # Zero-out outputs for padded "self" slots (optional but usually desired)
        out_vec = out_vec * mask.unsqueeze(-1)

        # Compute scores via matrix multiplication with item embeddings
        # item_emb: (B, d) -> (B, 1, d) for broadcasting
        # out_vec: (B, M, d)
        # scores: (B, M)
        scores = (nn.ReLU(out_vec) * item_emb.unsqueeze(1)).sum(dim=-1)

        # Make padded positions ignorable in softmax/ranking
        scores = scores.masked_fill(mask == 0, 0)

        return out_vec, scores

class KGAGModel(nn.Module):
    """KGAG model for group recommendation using knowledge graph attention."""
    
    def __init__(self, n_users: int, n_groups: int, n_items: int, n_entities: int, 
                 n_relations: int, embedding_dim: int, layers, max_group_size : int, dropout: float = 0.1):
        """
        Initialize the KGAG model.
        
        Args:
            n_users: Number of users
            n_groups: Number of groups
            n_items: Number of items
            n_entities: Number of entities in the KG
            n_relations: Number of relations in the KG
            embedding_dim: Dimension of embeddings
            layers: Either an int (number of layers with output_dim=embedding_dim) 
                   or a list of ints (output dimensions for each layer)
            dropout: Dropout rate
        """
        super(KGAGModel, self).__init__()
        
        self.n_users = n_users
        self.n_items = n_items
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.max_group_size = max_group_size
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        
        # Initialize embeddings (only users, entities, and relations)
        self.user_embeddings = nn.Embedding(n_users, embedding_dim)
        self.entity_embeddings = nn.Embedding(n_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(n_relations, embedding_dim)
        
        # Initialize KG propagation layers
        self.kg_layers = nn.ModuleList()
        
        if isinstance(layers, int):
            # Simple case: n layers with output_dim = None (defaults to embedding_dim)
            self.n_layers = layers
            self.final_dim = embedding_dim
            for _ in range(layers):
                self.kg_layers.append(KGAGPropagation(embedding_dim, output_dim=None))
        else:
            # List case: each element specifies the output dimension
            self.n_layers = len(layers)
            self.final_dim = layers[-1]
            input_dim = embedding_dim
            for output_dim in layers:
                self.kg_layers.append(KGAGPropagation(input_dim, output_dim=output_dim))
                input_dim = output_dim  # Next layer's input is this layer's output
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)

        #Instanciate a LeaveOneOutConcatScorer for peer influence computation
        self.peer_influence_scorer = LeaveOneOutConcatScorer(d=self.final_dim, max_set_size=self.max_group_size)

    #### 1. Propagation Layer
    def get_embeddings_after_propagation(self, edge_index: torch.Tensor):
        """
        Perform knowledge graph propagation on the CKG (Collaborative Knowledge Graph).
        
        The CKG follows the structure from KGATDataLoader:
        - User IDs: 0 to n_users-1
        - Entity IDs: n_users to n_users+n_entities-1 (shifted)
        
        Args:
            edge_index: CKG triplets of shape [3, num_edges] with:
                       - edge_index[0] = head IDs (users or shifted entities)
                       - edge_index[1] = relation IDs
                       - edge_index[2] = tail IDs (users or shifted entities)
        
        Returns:
            all_embeddings: Combined embeddings after propagation [n_users + n_entities, embedding_dim]
                           where [:n_users] are user embeddings and [n_users:] are entity embeddings
        """
        # Get initial embeddings for all users and entities
        user_emb = self.user_embeddings.weight  # [n_users, embedding_dim]
        entity_emb = self.entity_embeddings.weight  # [n_entities, embedding_dim]
        
        # Combine user and entity embeddings into a single tensor
        # Users: indices 0 to n_users-1
        # Entities: indices n_users to n_users+n_entities-1
        all_embeddings = torch.cat([user_emb, entity_emb], dim=0)  # [n_users + n_entities, embedding_dim]
        
        # Get relation embeddings
        rel_emb = self.relation_embeddings.weight  # [n_relations, embedding_dim]
        
        # Propagate through all KG layers
        for layer in self.kg_layers:
            all_embeddings = layer(all_embeddings, edge_index, rel_emb)
            all_embeddings = self.dropout_layer(all_embeddings)
        
        return all_embeddings
    
    def forward(self, edge_index: torch.Tensor):
        """
        Forward pass: propagate embeddings through the CKG.
        
        Args:
            edge_index: CKG triplets of shape [3, num_edges]
        
        Returns:
            all_embeddings: Propagated embeddings [n_users + n_entities, embedding_dim]
        """
        return self.get_embeddings_after_propagation(edge_index)

    #### 2. Preference Aggregation Block
    def compute_self_persistence(self, user_embeddings: torch.Tensor, item_embeddings: torch.Tensor):
        """
        Compute self-persistence scores for multiple users against items.
        
        Args:
            user_embeddings: Tensor of shape [batch_size, max_group_size, embedding_dim]
            item_embeddings: Tensor of shape [batch_size, embedding_dim]
        
        Returns:
            scores: Matrix of shape [batch_size, max_group_size] where each element [i, j]
                   is the score between user_embeddings[i, j] and item_embeddings[i]
        """
        # Expand item embeddings to match user embeddings shape
        item_embeddings_expanded = item_embeddings.unsqueeze(1)  # [batch_size, 1, embedding_dim]
        
        # Compute scores using inner product
        scores = (user_embeddings * item_embeddings_expanded).sum(dim=-1)  # [batch_size, max_group_size]
        
        return scores
    
    def compute_peer_influence(self, user_embeddings: torch.Tensor, item_embeddings: torch.Tensor, mask: torch.Tensor):
        """
        Compute peer-influence scores for multiple users against items.
        
        Args:
            user_embeddings: Tensor of shape [batch_size, max_group_size, embedding_dim]
            item_embeddings: Tensor of shape [batch_size, embedding_dim]
            mask: Tensor of shape [batch_size, max_group_size] where 1 = valid user, 0 = padding
        
        Returns:
            scores: Matrix of shape [batch_size, max_group_size] where each element [i, j]
                   is the peer-influence score for user_embeddings[i, j]
        """
        # Compute peer-influence scores using LeaveOneOutConcatScorer
        _, scores = self.peer_influence_scorer(user_embeddings, mask, item_embeddings)
        
        return scores

    #### 3. Prediction Layer (for user-item and group-item scores) -- (Reffered to as "Optimization Block" in the paper)



    def predict_to_user(self, all_embeddings: torch.Tensor, user_ids: torch.Tensor, item_ids: torch.Tensor):
        """
        Predict user-item scores using pre-propagated embeddings.
        
        Args:
            all_embeddings: Pre-propagated embeddings [n_users + n_entities, embedding_dim] from forward()
            user_ids: User IDs tensor of shape [batch_size] with values in range [0, n_users-1]
            item_ids: Item IDs tensor of shape [batch_size] with values in range [0, n_items-1]
                     NOTE: These will be shifted by n_users internally to match CKG indexing
        
        Returns:
            scores: Predicted scores of shape [batch_size] computed as inner product of user and item embeddings
        """
        # Retrieve user and item embeddings
        
        user_embeddings = all_embeddings[user_ids]  # [batch_size, embedding_dim]
        
        # Shift item IDs by n_users to match CKG indexing
        # Items in CKG are located at indices [n_users, n_users+n_entities-1]
        shifted_item_ids = item_ids + self.n_users
        item_embeddings = all_embeddings[shifted_item_ids]  # [batch_size, embedding_dim]
        
        # Compute scores using inner product
        scores = (user_embeddings * item_embeddings).sum(dim=-1)  # [batch_size]

        return scores
    
    def predict_to_group(self, all_embeddings: torch.Tensor, user_ids: torch.Tensor, item_ids: torch.Tensor):
        """
        Predict group-item scores using attention-based aggregation of member preferences.
        
        This combines self-persistence and peer-influence scores to compute importance weights,
        then aggregates user embeddings into group embeddings for final prediction.
        
        Args:
            all_embeddings: Pre-propagated embeddings [n_users + n_entities, embedding_dim] from forward()
            user_ids: Tensor of shape [batch_size, max_group_size] containing user IDs
                     Values should be in range [0, n_users-1] or -1 for padding
            item_ids: Tensor of shape [batch_size] with values in range [0, n_items-1]
                     NOTE: These will be shifted by n_users internally to match CKG indexing
        
        Returns:
            scores: Predicted scores of shape [batch_size] for each group-item pair
        """
        batch_size = user_ids.shape[0]
        
        # Common operations: Add padding, mask user_ids, and retrieve embeddings once
        # Add a zero vector at the end for masking padding users (-1)
        all_embeddings_padded = torch.cat([all_embeddings, 
                                          torch.zeros(1, all_embeddings.size(1), device=all_embeddings.device)], dim=0)
        
        # Replace -1 (padding) with the index of the zero vector (last position)
        mask_index = all_embeddings_padded.size(0) - 1
        user_ids_masked = user_ids.clone()
        user_ids_masked[user_ids == -1] = mask_index
        
        # Retrieve user embeddings for all users in all groups
        user_embeddings = all_embeddings_padded[user_ids_masked]  # [batch_size, max_group_size, embedding_dim]
        
        # Shift item IDs by n_users to match CKG indexing
        shifted_item_ids = item_ids + self.n_users
        item_embeddings = all_embeddings[shifted_item_ids]  # [batch_size, embedding_dim]
        
        # Create mask: 1 for valid users, 0 for padding
        mask = (user_ids != -1).float()  # [batch_size, max_group_size]
        
        # Step 1: Compute self-persistence scores [batch_size, max_group_size]
        self_persistence_scores = self.compute_self_persistence(user_embeddings, item_embeddings)
        
        # Step 2: Compute peer-influence scores [batch_size, max_group_size]
        peer_influence_scores = self.compute_peer_influence(user_embeddings, item_embeddings, mask)
        
        # Step 3: Compute importance by adding the two scores
        importance_scores = self_persistence_scores + peer_influence_scores  # [batch_size, max_group_size]
        
        # Step 4: Apply masked softmax (user_id = -1 should result in probability 0)
        # Mask importance scores before softmax
        importance_scores = importance_scores.masked_fill(mask == 0, float("-inf"))
        
        # Apply softmax
        attention_weights = torch.softmax(importance_scores, dim=-1)  # [batch_size, max_group_size]
        
        # Replace NaN values (from all -inf rows) with uniform distribution over valid users
        attention_weights = torch.where(torch.isnan(attention_weights), 
                                       mask / mask.sum(dim=-1, keepdim=True).clamp(min=1), 
                                       attention_weights)
        
        # Step 5: Weighted aggregation to get group embeddings
        group_embeddings = (attention_weights.unsqueeze(-1) * user_embeddings).sum(dim=1)  # [batch_size, embedding_dim]
        
        # Step 6: Compute group-item scores via inner product
        scores = (group_embeddings * item_embeddings).sum(dim=-1)  # [batch_size]
        
        return scores
    
    