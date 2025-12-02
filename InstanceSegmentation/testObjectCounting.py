# External Library Imports
import torch
from ultralytics import YOLO, solutions
import cv2
# Native Python Imports
import random
from pathlib import Path

# = = = = = = = = > STAGE 0: GLOBAL VARIABLES TO TEST WITH
SAMPLE_SIZE = 2

# = = = = = = = = > STAGE 1: SET UP MODEL
# trained_model = YOLO('./runs/detect/train/weights/best.pt')
counter_model = solutions.ObjectCounter(
    show = False, #TODO: Set this up, python fails if run locally
    model='./runs/detect/train/weights/best.pt',
    classes=[0], # In this case, 0 === 'no_tumor'
)

# = = = = = = = = > STAGE 2: RUN MODEL ON SAMPLE_SIZE RANDOM PIECES OF TEST DATA
testImageNames = []
p = Path('./exampleDataset/test/images')
for file in p.iterdir():
  if file.is_file():
    testImageNames.append(file.name)

random_files = random.sample(testImageNames, SAMPLE_SIZE)
for file in random_files:
  frame = cv2.imread("./exampleDataset/test/images" + file)
  result = counter_model(frame)
  print(result.total_tracks)