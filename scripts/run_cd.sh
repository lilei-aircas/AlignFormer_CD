#!/usr/bin/env bash

gpus=0
checkpoint_root=checkpoints

#data_name=WHU
data_name=LEVIR

img_size=256

batch_size=24

#lr=0.000005
lr=0.0002
max_epochs=200

net_G=alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611
#alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611


lr_policy=linear

split=train
split_val=test
project_name=CD_${net_G}_${data_name}_b${batch_size}_lr${lr}_${split}_${split_val}_${max_epochs}_${lr_policy}
python main_cd.py --img_size ${img_size} --checkpoint_root ${checkpoint_root} --lr_policy ${lr_policy} --split ${split} --split_val ${split_val} --net_G ${net_G} --gpu_ids ${gpus} --max_epochs ${max_epochs} --project_name ${project_name} --batch_size ${batch_size} --data_name ${data_name}  --lr ${lr}