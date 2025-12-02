import torch
from ultralytics import YOLO

# TODO: Remove the images/labels caches
# = = = = = = = = > STAGE 0: GLOBAL VARIABLES TO TEST WITH
NUM_EPOCHS = 100

# = = = = = = = = > STAGE 1: SET UP LEARNING PARAMETERS & MODEL
untrained_model = YOLO("yolo11n.pt")

# Use 2 GPUs if available, otherwise use cpu
# This is prone to error (2 GPUs required) and probably handled automatically anyways
trainingDevice = [0, 1] if torch.cuda.is_available() else "cpu"

# = = = = = = = = > STAGE 2: TRAIN THE MODEL
untrained_model.train(data="exampleDataset/dataset.yaml", imgsz=640, 
            epochs=NUM_EPOCHS, device=0)