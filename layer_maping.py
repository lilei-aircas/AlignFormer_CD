import torch




pretrained_dict = torch.load("D:\Pycharmproject/alignFormer_release/checkpoints/CD_alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611_WHU_b21_lr0.0001_train_test_200_linear/new_model.pt")

# new_dict = {}
# new_value_dict = {}
# new_value_dict_2 = {}
#
# for key, value in pretrained_dict.items():
#
#     if key == "model_G_state_dict":
#         for key1, value1 in value.items():
#             new_key = key1.replace("STDA", "AFAM")
#             new_value_dict[new_key] = value1
#             # print(key1)
#             # print(new_key)
#             # print("\n")
#         new_dict[key] = new_value_dict
#
#
#     elif key == "epoch_id":
#         new_dict[key] = 195
#
#     elif key == "best_epoch_id":
#         new_dict[key] = 195
#
#     elif key == "exp_lr_scheduler_G_state_dict":
#         for key2, value2 in value.items():
#             if key2 == "last_epoch":
#                 new_value_dict_2[key2] = 195
#             elif key2 == "_step_count":
#                 new_value_dict_2[key2] = 195
#             else:
#                 new_value_dict_2[key2] = value2
#         new_dict[key] = new_value_dict_2
#     else:
#         new_dict[key] = value




    # new_key = key.replace("STDA", "AFAM")
    # new_dict[new_key] = value
    # print(key)
    # print(new_key)
    # print("\n")


for key, value in pretrained_dict.items():
    if key == "model_G_state_dict":
        for key1, value1 in value.items():
            print(key1)
            # print(value)
#
#     print(value)
            print("\n")




# epoch_id
# best_val_acc
# best_epoch_id
# model_G_state_dict
# optimizer_G_state_dict
# exp_lr_scheduler_G_state_dict

#torch.save(new_dict, "D:\Pycharmproject/alignFormer_release//checkpoints/CD_alignformer_2222_96_48_G1_d2_w31_Multilayer_align_gridflow_V0.611_WHU_b21_lr0.0001_train_test_200_linear/new_model.pt")