import argparse

def parse_args():
    """Function that parses the arguments passed before the execution.

    Returns:
        args: arguments
    """
    parser  = argparse.ArgumentParser()
    parser.add_argument('dataset', type=str, help="dataset name")
    parser.add_argument('--n_items', type=str, help="number of items that are in the KG")
    parser.add_argument('--gikr_setting', type=str, default=None, help="Settings when generating U/G-I interactions and group compositions")
    parser.add_argument('-v' , '--verbose', default=False, action='store_true')
    parser.add_argument('--n_epoch', type=int, default=100, help='Number of epochs')
    parser.add_argument('--debug',  choices=['DEBUG', 'INFO', 'WARNING'], default='WARNING', help="The threshold (level) of the logger")
    parser.add_argument('--seed', type=int, default=2024, help="Seed. To assure reproductibility")
    parser.add_argument('--evaluate_step', type=int, default=1, help='Evaluates the recommendation each `evaluate_step` epochs')

    # Knowledge Graph Embedding (TransR) args
    parser.add_argument('--batch_size_kge', type=int, default=6000, help='TransR: batch size')
    parser.add_argument('--inverse', default=True, type=bool, help="TransR: Create symmetric triplets")
    parser.add_argument('--ent_emb_kge', type=int, default=32, help='TransR: Entity embedding space')
    parser.add_argument('--rel_emb_kge', type=int, default=8, help='TransR: Relation embedding space')
    parser.add_argument('-lrkge', '--learning_rate_kge', type=float, default=0.0001, help='TransR: Learning rate')

    # Graph NN - KGAT args
    parser.add_argument('--batch_size_gat', type=int, default=256, help='GAT: batch size')
    parser.add_argument('--batch_size_gat_eval', type=int, default=512, help='GAT: User predict btach size')
    parser.add_argument('-lrgat', '--learning_rate_gat', type=float, default=0.0001, help='GAT: Learning rate')
    parser.add_argument('--layers', nargs='?', default='[32, 16]', help='GAT: Output sizes of every layer')
    parser.add_argument('--mess_dropout', nargs='?', default='[0.1, 0.1]', help='GAT: Message dropout')
    
    # Regularization terms
    parser.add_argument('--regs', nargs='?', default='[1e-6, 1e-6, 1e-6]', help='Regularization. Postion 0: KGE, Position 1: GAT, Position 2: Modulation Vector')
    parser.add_argument('-lrgrp', '--learning_rate_grp', type=float, default=0.0001, help='Group-aware: Learning rate')
    
    # Pre-train embeddings
    parser.add_argument('--pretrain', type=bool, default=False,  help='Use  pretrained embeddings (if yes, please provide a path)')
    parser.add_argument('--pretrain_path', type=str, default="./",  help='Path to pretrained embeddings')
    parser.add_argument('--transformation', choices=['vector', 'matrix'], default='vector', help='Type of linear transformation to use on users when they are in groups.')
    parser.add_argument('--Ks', nargs='?', default='[10, 25, 50, 100]', help='Top-K recommendation analysis')
    args = parser.parse_args()
    return args