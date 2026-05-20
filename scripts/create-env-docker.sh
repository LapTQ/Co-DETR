# docker build -t laptq-codetr -f docker/Dockerfile .

docker run \
    -it \
    -d \
    --gpus all \
    --runtime nvidia \
    --network=host \
    --privileged \
    -v /mnt:/mnt \
    -v /home:/home \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e NVIDIA_VISIBLE_DEVICES=all \
    --shm-size=4G \
    --workdir $(dirname $(pwd)) \
    --name laptq-codetr-fs26 \
    laptq-codetr

docker exec laptq-codetr-fs26 pip install -r requirements.txt