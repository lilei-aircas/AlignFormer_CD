#!/usr/bin/env bash

gpus=0


data_name=LEVIR
net_G=alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611
# alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611
# alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611


split=test

project_name=CD_alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611_LEVIR_b26_lr0.0002_train_test_200_linear
#CD_alignformer_2222_96_48_G1_d2_w13_Multilayer_align_gridflow_V0.611_LEVIR_b26_lr0.0002_train_test_200_linear
# CD_alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611_WHU_b21_lr0.0001_train_test_200_linear

checkpoint_name=best_ckpt.pt


python eval_cd.py --split ${split} --net_G ${net_G} --checkpoint_name ${checkpoint_name} --gpu_ids ${gpus} --project_name ${project_name} --data_name ${data_name}


