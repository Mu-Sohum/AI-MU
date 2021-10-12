#!/usr/bin/env python

import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten
from keras.layers import Conv2D
from keras import optimizers
from keras import backend as K
from utils import Sample

# Global variable
OUT_SHAPE = 5
INPUT_SHAPE = (Sample.IMG_H, Sample.IMG_W, Sample.IMG_D)

class Game:
    def load_samples(self):
        df = pd.read_csv(self.GAME_DIR/'data.csv')
        image_files=np.array(df['Image File'])
        joystick_values = df.iloc[: , 2:]
        # trace()
        return image_files, joystick_values
    def __init__(self, game):
        self.game=game
        print("Preparing data")
        self.GAME_DIR=game
        
        print(f'Getting images from {self.GAME_DIR}...')
        # As Pandas
        self.imageFiles, self.joystickValues = self.load_samples()
        # As Numpy Arrays
        self.image_files = np.array(self.imageFiles)
        self.joystick_values = np.array(self.joystickValues)

        # Get shapes and length
        self.image_shape=None
        self.joy_shape=self.joystickValues.shape
        self.num_samples=len(self.imageFiles)

        # Output variables
        self.images = []
        self.actions = self.joystick_values

    # prepare training data
    def convert(self):
        # # Get all GAMEs in data directory
        print("Preparing data")
        # Define root directory
        APP_DIR=Path(__file__).parents[1]
        # Define data directory
        DATA_DIR=APP_DIR / "memory"
        # Get all game directories
        _game='GAME_?'
        
        GAMES=[Path(game) for game in glob.glob((DATA_DIR/_game).as_posix())]
        GAMES = natsorted(GAMES)
        # # Load data for each game
        IMAGES=[]
        ACTIONS=[]
        for game in GAMES:
            GAME=NewGame(game)
            # Add GAME data to images and actions .npy files
            print(f"Number of Images in {GAME}:{GAME.num_samples}")
            for imageFile in (GAME.image_files):
                print(f'Current image file is:{imageFile}')
                # Load sample image as numpy array, then append to images
                image = cv2.imread(imageFile)
                GAME.images.append(image)
            IMAGES.append(GAME.images)
            ACTIONS.append(GAME.actions)

        image_fname = DATA_DIR/"images.npy"
        action_fname = DATA_DIR/"actions.npy"
        print(f'Saving image data to {image_fname}')
        np.save(image_fname, np.array(IMAGES))
        print(f'Saving actions data to {action_fname}')
        np.save(action_fname, np.array(ACTIONS))

        print("Done!")
        return

class Data(object):
    def __init__(self):
        self._X = np.load("images.npy")
        self._y = np.load("actions.npy")
        self._epochs_completed = 0
        self._index_in_epoch = 0
        self._num_examples = self._X.shape[0]

    @property
    def num_examples(self):
        return self._num_examples

    def next_batch(self, batch_size):
        start = self._index_in_epoch
        self._index_in_epoch += batch_size
        if self._index_in_epoch > self._num_examples:
            # Finished epoch
            self._epochs_completed += 1
            # Start next epoch
            start = 0
            self._index_in_epoch = batch_size
            assert batch_size <= self._num_examples
        end = self._index_in_epoch
        return self._X[start:end], self._y[start:end]


def customized_loss(y_true, y_pred, loss='euclidean'):
    # Simply a mean squared error that penalizes large joystick summed values
    if loss == 'L2':
        L2_norm_cost = 0.001
        val = K.mean(K.square((y_pred - y_true)), axis=-1) \
                    + K.sum(K.square(y_pred), axis=-1)/2 * L2_norm_cost
    # euclidean distance loss
    elif loss == 'euclidean':
        val = K.sqrt(K.sum(K.square(y_pred-y_true), axis=-1))
    return val


def create_model(keep_prob = 0.8):
    model = Sequential()

    # NVIDIA's model
    model.add(Conv2D(24, kernel_size=(5, 5), strides=(2, 2), activation='relu', input_shape= INPUT_SHAPE))
    model.add(Conv2D(36, kernel_size=(5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(48, kernel_size=(5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(Flatten())
    model.add(Dense(1164, activation='relu'))
    drop_out = 1 - keep_prob
    model.add(Dropout(drop_out))
    model.add(Dense(100, activation='relu'))
    model.add(Dropout(drop_out))
    model.add(Dense(50, activation='relu'))
    model.add(Dropout(drop_out))
    model.add(Dense(10, activation='relu'))
    model.add(Dropout(drop_out))
    model.add(Dense(OUT_SHAPE, activation='softsign'))

    return model


if __name__ == '__main__':
    # Load Training Data
    x_train = np.load("images.npy")
    y_train = np.load("actions.npy")

    print(x_train.shape[0], 'train samples')

    # Training loop variables
    epochs = 100
    batch_size = 50

    model = create_model()
    model.compile(loss=customized_loss, optimizer=optimizers.adam())
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, shuffle=True, validation_split=0.1)

    model.save_weights('model_weights.h5')
    if sys.argv[1] == 'convert':
        convert()
