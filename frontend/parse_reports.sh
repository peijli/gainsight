#!/bin/bash

# 查找当前目录及其子目录中的所有 .cache.log 文件
find $1 -type f -name "*.cache.log" | while read -r file; do
    # 对每个找到的文件运行 ./parse_report.py
    ./parse_report.py "$file"
done

