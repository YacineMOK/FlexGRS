import pandas as pd
import numpy as np
import os

def load_interactions_from_txt(file_name):
    inter_mat = list()

    lines = open(file_name, 'r').readlines()
    for l in lines:
        tmps = l.strip()
        inters = ...
        try:
            inters = [int(i) for i in tmps.split('\t')]
        except:
            inters = [int(i) for i in tmps.split(' ')]


        u_id, pos_ids = inters[0], inters[1:]
        pos_ids = list(set(pos_ids))

        for i_id in pos_ids:
            inter_mat.append([u_id, i_id])

    return inter_mat 


def open_kg_from_txt(path):
    h_list = []
    r_list = []
    t_list = []

    # Open and read the file
    with open(path, 'r') as file:
        # Iterate through each line
        for line in file:
            # Strip newline characters and split the line into columns (adjust delimiter if needed)
            columns = line.strip().split()  # Default split is by whitespace
            
            # Assuming the file has exactly three columns, store each column's value
            if len(columns) == 3:
                h_list.append(int(columns[0]))  # First column to 'h'
                r_list.append(int(columns[1]))  # Second column to 'r'
                t_list.append(int(columns[2]))  # Third column to 't'
    return h_list, r_list, t_list

def load_kg(path):
    h_list = []
    r_list = []
    t_list = []

    # Open and read the file
    with open(path, 'r') as file:
        # Iterate through each line
        for line in file:
            # Strip newline characters and split the line into columns (adjust delimiter if needed)
            columns = line.strip().split()  # Default split is by whitespace
            
            # Assuming the file has exactly three columns, store each column's value
            if len(columns) == 3:
                h_list.append(int(columns[0]))  # First column to 'h'
                r_list.append(int(columns[1]))  # Second column to 'r'
                t_list.append(int(columns[2]))  # Third column to 't'
    return np.array(list(zip(h_list, r_list, t_list)))

def open_kg_as_dict(path):
    """_summary_

    Args:
        path (str): path to a knowledge graph / triplets stored in a txt file

    Returns:
        dict: corresponding ['h', 'r', 't'] dict describing the knowledge graph/triplets 
    """
    h_list, r_list, t_list = open_kg_from_txt(path)

    # Create the dictionary
    kg_dict = {
        "heads": h_list,
        "tails": r_list,
        "relations": t_list
    }

    return kg_dict

def open_kg_as_df(path):
    h_list, r_list, t_list = open_kg_from_txt(path)
    # Create the dictionary
    data = {
        "from": h_list,
        "to": t_list,
        "rel": r_list
    }
    return pd.DataFrame(data=data)

def ensureDir(dir_path):
    d = os.path.dirname(dir_path)
    if not os.path.exists(d):
        os.makedirs(d)