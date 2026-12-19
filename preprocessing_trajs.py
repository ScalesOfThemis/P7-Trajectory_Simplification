
# Implementation based on the MARL4TS (EB-OTS) project.
#
# Original repository:
# https://github.com/zhengwang125/EB-OTS
#
# Original paper:
# Zheng Wang, Cheng Long, Gao Cong, and Qianru Zhang.
# "Error-Bounded Online Trajectory Simplification with
# Multi-Agent Reinforcement Learning."
# Proceedings of the 27th ACM SIGKDD Conference on Knowledge
# Discovery and Data Mining (KDD '21), 2021.
# DOI: https://doi.org/10.1145/3447548.3467351
#
# The original MARL4TS implementation is used in this project.


import os
import random
import time
import pandas as pd

# For Geolife
root_path = r'./data/Geolife Trajectories 1.3/Data/'
out_path = r'./data/Geolife_out/'
file_list = []
dir_list = []

def get_file_path(root_path,file_list,dir_list):
    dir_or_files = os.listdir(root_path)
    for dir_file in dir_or_files:
        dir_file_path = os.path.join(root_path,dir_file)
        if os.path.isdir(dir_file_path):
            dir_list.append(dir_file_path)
            get_file_path(dir_file_path,file_list,dir_list)
        else:
            file_list.append(dir_file_path)
 

get_file_path(root_path, file_list, dir_list)

random.shuffle(file_list)

write_name = 0

for fl in file_list:
    if write_name % 100 == 0:
        print('preprocessing ', write_name)
    f = open(fl)
    fw = open(out_path + str(write_name), 'w')
    c = 0
    line_count = 0
    for line in f:
        if c < 6:
            c = c + 1
            continue
        temp = line.strip().split(',')
        if len(temp) < 7:
            continue
        fw.write(temp[0]+' '+temp[1]+' '+str(int(time.mktime(time.strptime(temp[5]+' '+temp[6],'%Y-%m-%d %H:%M:%S'))))+'\n')
        line_count = line_count + 1
    f.close()
    fw.close()
    if line_count <= 30:
        os.remove(out_path + str(write_name))
        write_name = write_name - 1
    write_name = write_name + 1
