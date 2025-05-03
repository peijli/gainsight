import argparse
import numpy as np
import os
import csv
import json
import re

## global parameters
ifmap_offset = 10000000
filter_offset = 20000000
ofmap_offset = 30000000
# expected files in src directory - change if you are missing any of these
trace_list = [  ['ifmap', 'IFMAP_SRAM_TRACE.csv', 'IFMAP_DRAM_TRACE.csv'],
                ['filter', 'FILTER_SRAM_TRACE.csv', 'FILTER_DRAM_TRACE.csv'],
                ['ofmap', 'OFMAP_DRAM_TRACE.csv', 'OFMAP_SRAM_TRACE.csv']]
skip_already_generated = False

def main():
    ## set up
    args = parse_args()
    src_dir = args.source

    if (args.output_dir):
        output_dir = args.output_dir
    else:
        output_dir = 'output/'

    parse_lifetimes(src_dir, output_dir)

    return

#######
# Purpose: essentially main() function, used directly in subcall from run.py
# input: src_dir; output_dir
# output: dictionary with (data_type, [read_freq, write_freq]) pairs
#######
def parse_lifetimes(src_dir, output_dir):
    compute_report = os.path.dirname(src_dir) + '/COMPUTE_REPORT.csv'
    access_report = os.path.dirname(src_dir) + '/DETAILED_ACCESS_REPORT.csv'
    layer_name = os.path.basename(src_dir)
    project_name = os.path.basename(os.path.dirname(src_dir))
    output_folder = output_dir + project_name + '/' + layer_name + '/'
    output_file = output_folder + layer_name + '_lifetime_data.csv'

    lifetime_lists = {}
    aggregate_data = {}

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if os.path.exists(output_file): # already generated
        if skip_already_generated:
            print("# !! Found existing file, skipping generation...")
            return
        else:
            print("# !! Overwriting existing file...")

    for root, dirs, files in os.walk(src_dir):
        if (root != src_dir): # ignore any subfolders in this directory, only care about files in trace_list
            continue

        layer_num = int(re.search(r'layer(\d+)', layer_name).group(1))
        reads = {"ifmap": 0, "filter": 0, "ofmap": 0}
        writes = {"ifmap": 0, "filter": 0, "ofmap": 0}

        with open(access_report, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(row["LayerID"]) == layer_num:
                    reads["ifmap"], writes["ifmap"] = int(row[" SRAM IFMAP Reads"]), int(row[" DRAM IFMAP Reads"])
                    reads["filter"], writes["filter"] = int(row[" SRAM Filter Reads"]), int(row[" DRAM Filter Reads"])
                    reads["ofmap"], writes["ofmap"] = int(row[" SRAM OFMAP Writes"]), int(row[" DRAM OFMAP Writes"])
                    break

        for pair in trace_list: # here is where we parse each pair of CSVs
            read_file = os.path.join(root, pair[1])
            write_file = os.path.join(root, pair[2])

            if ('FILTER' in read_file):
                data_type = 'filter'
                print('# Parsing filter traces...')
            elif ('IFMAP' in read_file):
                data_type = 'ifmap'
                print('# Parsing ifmap traces...')
            elif ('OFMAP' in read_file):
                data_type = 'ofmap'
                print('# Parsing ofmap traces...')

            ## parse
            sram_read_accesses,sram_read_cycles = create_access_list(read_file, data_type)
            sram_write_accesses,sram_write_cycles = create_access_list(write_file, data_type)
            print('# Done extracting access lists')

            ## get aggregate data
            freq_data = get_freq(compute_report, layer_num, sram_read_cycles, sram_write_cycles)
            aggregate_data[data_type] = freq_data
            aggregate_data[data_type] += [reads[data_type], writes[data_type]]

            ## calculate lifetimes
            lifetimes = find_lifetimes(sram_read_accesses, sram_write_accesses)
            lifetime_lists[data_type] = lifetimes
            print('# Done finding lifetimes')

    ## format into csv
    export_lifetimes(lifetime_lists, output_file)
    print('# Exported csv to ' + output_file)

    return aggregate_data

#######
# Purpose: finds all accesses to all addresses contained in those two files
# input: filename of DRAM or SRAM trace
# output: dictionary containing (address, [accesses]) pairs; total cycles; read/write cycles
#######
def create_access_list(filename, data_type: str):
    active_cycles = 0 # for computing r/w frequency later
    accesses = {} # key=address, values=cycle numbers

    with open(filename, 'r') as f:
        reader = csv.reader(f, delimiter=',')
        for row in reader:
            rw_found = False

            cycle = int(float(row[0]))
            for addr in row[1:len(row)]:
                addr_key = int(float(addr)) # gets rid of the unnecessary *.0

                # filter out false addresses (outside the range of the corresponding buffer)
                if (addr_key < 0):
                    continue
                if (data_type == 'ifmap' and (addr_key >= filter_offset or addr_key < ifmap_offset)):
                    continue
                if (data_type == 'filter' and (addr_key >= ofmap_offset or addr_key < filter_offset)):
                    continue
                if (data_type == 'ofmap' and (addr_key < ofmap_offset)):
                    continue

                rw_found = True
                if (addr_key in accesses):
                    accesses[addr_key].append(cycle)
                else:
                    accesses[addr_key] = [cycle]

            if rw_found:
                active_cycles += 1
    return accesses, active_cycles

#######
# Purpose: parses read access and write access list simultaneously to find local lifetimes
# input: dictionaries containing reads and writes, after calling create_access_list
# output: dictionary containing (address, [lifetimes]) pairs
#######
def find_lifetimes(reads, writes):
    lifetimes = {}
    for addr in writes:
        if (addr not in reads):
            # written but never read; should not be common
            lifetimes[addr] = [-1]
            continue

        lifetimes[addr] = []
        write_list,read_list = writes[addr],reads[addr]
        w,r = 0,0
        last_write,last_read = write_list[w],read_list[r]
        active_lifetime = False

        while (w < len(write_list)):
            if (int(write_list[w]) < int(read_list[r])): # current write is before nearest-future read
                if (active_lifetime):
                    lifetimes[addr].append(last_read - last_write)
                    active_lifetime = False
                last_write = write_list[w]
                w = w+1
            elif (int(write_list[w]) >= int(read_list[r])): # current write is after or equal to nearest-future read
                active_lifetime = True
                last_read = read_list[r]
                # if there are no more reads, no more lifetimes to consider
                if (r == len(read_list) - 1):
                    lifetimes[addr].append(last_read - last_write)
                    break
                else:
                    r = r+1
        
        # if there are further reads after the last write
        if (r < len(read_list)):
            lifetimes[addr].append(read_list[len(read_list)-1] - last_write)
    
    return lifetimes

#######
# Purpose: converts dictionary of lifetimes dictionaries to csv
# input: dictionary of (data_type, dict) pairs, with dictionaries containing (address, [lifetimes]) pairs; csv file to write
# output: none
#######
def export_lifetimes(lifetimes, csvfile):
    with open(csvfile, 'w') as f:
        writer = csv.writer(f, delimiter=',')
        for key in lifetimes:
            dictionary = lifetimes[key]
            for addr in dictionary:
                row = np.array([key, str(addr)])
                for lifetime in dictionary[addr]:
                    writer.writerow(np.append(row, str(lifetime)))

#######
# Purpose: get read/write frequencies using COMPUTE_REPORT (scale_sim) and active cycles (this script)
# input: COMPUTE_REPORT; layer num; read active cycles; write active cycles
# output: list[read_freq, write_freq]
#######                
def get_freq(compute_report, layer, read_active_cycles, write_active_cycles):
    freq_data = [0.0, 0.0] # placeholder values
    total_cycles = 0

    with open(compute_report, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["LayerID"]) == layer:
                total_cycles = int(row[" Total Cycles"])
                break
    
    freq_data[0] = 100.0 * (read_active_cycles / (total_cycles * 1.0))
    freq_data[1] = 100.0 * (write_active_cycles / (total_cycles * 1.0))

    return freq_data

#######
# Purpose: parses command line arguments
# input:
# output: argparse object with parsed variables
#######
def parse_args():
    parser = argparse.ArgumentParser(prog='parse_lifetimes.py')
    parser.add_argument('-s', '--source')
    parser.add_argument('-o', '--output_dir')

    args = parser.parse_args()

    return args

if __name__ == '__main__':
    main()