
import numpy as np
from cv2 import *
from fastai.vision.learner import MNIST   
from fastai.vision.data_utils import ImageDataLoader   
from fastai.vision.classifier import MNISTClassifier   
from fastai.vision.model import MNISTModel   
from fastai.vision.datasets.mnist import *   
from fastai.vision.datasets.mnist import mnist   
from fastai.vision.utils import *   

classifier = MNISTClassifier(dataset='mnist.all')   
train_data = mnist()   
# train_data will be a dictionary with one key-value pair for each MNIST image   
# and a tuple of (real class, predicted class)   
classifier.fit(train_data)   
val_data = mnist(load=False)   
val_data.train(classifier.model, epochs=100)   
# now val_data contains data for only the test images   
# val_data contains images with the real class label only   
val_data.test()   

from skimage.filters import threshold_local   

def process_image(image, real_class_label, predicted_class_label):   
    image = threshold_local(image, 0.5)   
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) 
