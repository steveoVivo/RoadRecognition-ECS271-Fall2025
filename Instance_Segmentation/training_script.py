import torch
from ultralytics import YOLO

# = = = = = = = = > STAGE 0: GLOBAL VARIABLES TO TEST WITH
NUM_EPOCHS = 500
IMAGE_SIZE = 640
IS_RECTANGLE = False

# = = = = = = = = > STAGE 1: SET UP LEARNING PARAMETERS & MODEL
untrained_model = YOLO("yolo11n.pt")

# Use 4 GPUs if available, otherwise use cpu
# This is prone to error (2 GPUs required) and probably handled automatically anyways
trainingDevice = 0 if torch.cuda.is_available() else "cpu"

# = = = = = = = = > STAGE 2: TRAIN THE MODEL
untrained_model.train(
  data="./dataset.yaml",
  imgsz=IMAGE_SIZE,
  epochs=NUM_EPOCHS,
  rect=False,
  device=trainingDevice)