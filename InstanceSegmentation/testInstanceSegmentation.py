# External Library Imports
import torch
from ultralytics import YOLO
# Native Python Imports
import random
from pathlib import Path

# = = = = = = = = > STAGE 0: GLOBAL VARIABLES TO TEST WITH
SAMPLE_SIZE = 2

# = = = = = = = = > STAGE 1: SET UP MODEL
trained_model = YOLO('./runs/detect/train/weights/best.pt')

# = = = = = = = = > STAGE 2: RUN MODEL ON SAMPLE_SIZE RANDOM PIECES OF TEST DATA
testImageNames = []
p = Path('./exampleDataset/test/images')
for file in p.iterdir():
    if file.is_file():
        testImageNames.append(file.name)

random_files = random.sample(testImageNames, SAMPLE_SIZE)
for file in random_files:
    result = trained_model("./exampleDataset/test/images/" + file, save=True)
    print(result)
    print(result[0].boxes)
    result[0].show()