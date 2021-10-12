#  8. Run the test environment in the background, while testing the controller

#  9. Check for gamepad inputs
# 10. If an input is detected, play a game in the controller
# 11. Test the ability of the controller to move in the game, based on the new input
# 12. Check for gamepad inputs again
# 13. Continue until all of the inputs are detected

## Running the Test

# Now that we have finished setting up, we can run the test. There are two parts to this. First, we create the environment, run the test there, and collect the results. Second, we run our own version of the test and compare the results.

# We first create the environment:

    env = gym.make('CartPole-v0')

# Next we get the inputs:

    from inputs import get_gamepad

# We import the threading module for use in the ControllerHTTPServer class.

# We create a `get_gamepad` function which is intended to be run inside the ControllerHTTPServer:

    def get_gamepad():

# Now we create our ControllerHTTPServer and its thread:

    controller_http = ControllerHTTPServer()

# We create a new thread and the thread has no priority, as it will be used for running tests:

    test_controller_thread = threading.Thread(target=controller_http.run_tests, args=(0,))

# We send the thread to run when the server is started.

# Next we run the environment and capture the results:

        print("Starting test...")
        env.close()
        result = controller_http.run_tests()
        env.close()

# Finally, we run the test in our ControllerHTTPServer:

    def run_tests(self):
       ...  # run tests here
        print("Exiting run_tests function")
        return self.result

# Our next step is to verify the inputs of the controller and make sure they match the input that caused the state to change. To do this, we first need to write a function which will accept user inputs, and then
