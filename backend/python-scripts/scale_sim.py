import argparse
import numpy as np
import os
import csv
import pandas as pd
import matplotlib.pyplot as plt

# import parse_lifetimes
import scale_sim_parser as parse_lifetimes
# import create_graphs
import scale_sim_graphs as create_graphs

# Global parameters
trace_list = [  ['ifmap', 'IFMAP_SRAM_TRACE.csv', 'IFMAP_DRAM_TRACE.csv'],
                ['filter', 'FILTER_SRAM_TRACE.csv', 'FILTER_DRAM_TRACE.csv'],
                ['ofmap', 'OFMAP_DRAM_TRACE.csv', 'OFMAP_SRAM_TRACE.csv']]
skip_already_done = False
skip_graph = True

def main():
    ## set up
    args = parse_args()
    src_dir = args.source
    
    if (args.output_dir):
        output_dir = args.output_dir
    else:
        output_dir = 'output/'

    project_name = os.path.basename(src_dir)

    ## parse all layers and write to lifetime csv files, then produce graphs
    for root, dirs, files in os.walk(src_dir):
        if (root == src_dir or 'layer' not in root):
            continue

        layer_name = os.path.basename(root)
        output_subdir = output_dir + project_name + '/' + layer_name + '/'
        lifetime_csv_file = output_subdir + layer_name + '_lifetime_data.csv' # default from parse_lifetimes.py
        aggregate_csv_file = output_subdir + layer_name + '_aggregate_data.csv'
        output_graph = output_subdir + layer_name + '_graph.png'

        if os.path.exists(output_graph): # already generated
            if skip_already_done:
                print("skipping")
                continue

        print('=' * 50)
        print('Working on', layer_name)

        if not os.path.exists(output_subdir):
            os.makedirs(output_subdir)

        ## PARSE
        freq_data = parse_lifetimes.parse_lifetimes(root, output_dir) # writes to csv

        ## AGGREGATE
        get_aggregate(lifetime_csv_file, freq_data, aggregate_csv_file) # writes to csv
        
        ## GRAPH
        if not skip_graph:
            fig = create_graphs.graph(lifetime_csv_file, layer_name, project_name)
            fig.savefig(output_graph)
            plt.close()

        print('# DONE ALL')

    return


#######
# Purpose: parses lifetimes in csv file and returns aggregate data, per data type (ifmap, ofmap, filter)
# input: path to csv file; frequencies from parse_lifetimes
# output: dictionary
#######
def get_aggregate(lifetime_csv_file, freq_data, aggregate_csv_file):
    df = pd.read_csv(lifetime_csv_file, header=None, names=["data_type", "addr", "lifetime"])
    stats = df.groupby("data_type")["lifetime"].agg(
        mean="mean",
        median="median",
        percentile_90=lambda x: x.quantile(0.9),
        max="max"
    )
    unique_addresses = df.groupby("data_type")["addr"].nunique()
    num_lifetimes = df['data_type'].value_counts()
    aggregate_data = {
        'ifmap': [],
        'filter': [],
        'ofmap': []
    }

    for key in aggregate_data:
        aggregate_data[key].append(stats['mean'][key])
        aggregate_data[key].append(stats['median'][key])
        aggregate_data[key].append(stats['percentile_90'][key])
        aggregate_data[key].append(stats['max'][key])
        aggregate_data[key].append(freq_data[key][0])
        aggregate_data[key].append(freq_data[key][1])
        aggregate_data[key].append(freq_data[key][2])
        aggregate_data[key].append(freq_data[key][3])
        aggregate_data[key].append(unique_addresses[key])
        aggregate_data[key].append(num_lifetimes[key])

    headers = ['subdivision','lifetime avg','lifetime median','lifetime 90th%','lifetime max','read freq','write freq','num reads','num writes','unique addresses','num_lifetimes']

    with open(aggregate_csv_file, 'w') as f:
        writer = csv.writer(f, delimiter=',')
        writer.writerow(headers)
        for key in aggregate_data:
            new_row = [key]
            new_row += aggregate_data[key]
            writer.writerow(new_row)
            
    return

#######
# Purpose: parses command line arguments
# input:
# output: argparse object with parsed variables
#######
def parse_args():
    parser = argparse.ArgumentParser(prog='run.py')
    parser.add_argument('-s', '--source',  required=True,
                    help="Path to folder with layer subdirs.",
                    type=os.path.abspath)
    parser.add_argument('-o', '--output_dir')

    args = parser.parse_args()

    return args

if __name__ == '__main__':
    main()
