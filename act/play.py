#!/usr/bin/env python

from base.utils import resize_image, XboxController
from termcolor import cprint
import gym
# from base.train import create_model
import numpy as np

# Play
class Actor(object):

    def __init__(self):
        # Load in model from train.py and load in the trained weights
        
        self.model = create_model(keep_prob=1) # no dropout
        self.model.load_weights('model_weights.h5')

        # Init contoller for manual override
        self.real_controller = XboxController()

    def get_action(self, obs):

        ### determine manual override
        manual_override = self.real_controller.LeftThumb == 1

        if not manual_override:
            ## Look
            vec = resize_image(obs)
            vec = np.expand_dims(vec, axis=0) # expand dimensions for predict, it wants (1,66,200,3) not (66, 200, 3)
            # grab_screen

            ## Think
            # mu.py
            joystick = self.model.predict(vec, batch_size=1)[0]

        else:
            joystick = self.real_controller.read()
            joystick[1] *= -1 # flip y (this is in the config when it runs normally)


        ## Act

        ### calibration
        #%%TODO: Update this so it takes all inputs
        output = [
            int(joystick[0] * 80),
            int(joystick[1] * 80),
            int(round(joystick[2])),
            int(round(joystick[3])),
            int(round(joystick[4])),
        ]

        ### print to console
        if manual_override:
            cprint("Manual: " + str(output), 'yellow')
        else:
            cprint("AI: " + str(output), 'green')

        return output


if __name__ == '__main__':
    env = gym.make('DS3')

    obs = env.reset()
    env.render()
    print('env ready!')

    actor = Actor()
    print('actor ready!')

    print('beginning episode loop')
    total_reward = 0
    end_episode = False
    while not end_episode:
        action = actor.get_action(obs)
        obs, reward, end_episode, info = env.step(action)
        env.render()
        total_reward += reward

    print('end episode... total reward: ' + str(total_reward))

    obs = env.reset()
    print('env ready!')

    input('press <ENTER> to quit')

    env.close()

    #TODO Update above to reflect fastai syntax
    # INITIALISE DIRECTORY STRUCTURE
    # APP_DIR=Path(__file__).parents[0]

    # DATA_DIR=APP_DIR/"memory"
    # file=input('?.pkl: ')
    # mu0 = DATA_DIR/'trained'/f'{file}.pkl'
    # print(f"Loading {file}...")
    # learn_inf = load_learner(mu0)
    # print(f"{file} is ready.")
    # print('Starting decision loop...')
    # while True:

#     image = grab_screen(region=region)
#     image=auto_canny(image)
#     cv2.imshow("mu0 sees: ", image)
#     cv2.waitKey(1)
#     start_time = time.time()
#     result = learn_inf.predict(image)
#     action = result[0]
#     print(result[2][0].item(), result[2][1].item(), result[2][2].item(), result[2][3].item())