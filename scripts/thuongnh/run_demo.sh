DIR=/mnt/hdd10tb/Downloads/annotation-detection-reid-satudora/20190909093454
checkpoint=epoch_12.pth
config=co_dino_5scale_swin_large_1x_o365tococo_ceot.py

python3 create_data.py "$DIR" "$config" "$checkpoint" --device cuda:5


