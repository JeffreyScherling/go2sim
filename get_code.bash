#!/bin/bash

project_file="go2sim_sum.txt"

path="src/go2sim/"

files=(
    __init__.py
    robot_model.py
    controller.py
    design.py
    gait.py
    renderer.py
    ui.py
)

for file in ${files[@]}
do
    echo -e "$file\n"
    cat "$path/$file"
done > "$project_file"

xclip -selection clipboard < $project_file

